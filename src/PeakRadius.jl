module PeakRadius

using FFTW: set_num_threads
using Statistics: mean, std
using ..Cosmology: CosmologyParams, rho_bar_m
using ..PowerSpectrum: normalize_amplitude, sigma_R
using ..GrowthFactor: delta_c, growth_factor
using ..GridField: make_k_grid, generate_field, smooth_field_into!, _make_irfft_plan
using ..MassFunction: mass_from_R
using ..PeakPatch: _is_max_fast, _claim_or_discard!, bin_halo_catalog
using ..Barrier: AbstractBarrier, ConstantBarrier, setup!, reset!, compute_step!,
                  compute_threshold!, barrier_name

export compute_pr

# Record, for every cell, the LARGEST smoothing radius at which it exceeded the barrier,
# together with the smoothed density it had there. Called once per R step with R
# decreasing, so the `Rmax[i] < R32` guard fires only the first time a cell passes --
# which is exactly the largest R, since the sequence is descending. Written as an explicit
# guard rather than relying on the descent so the pass is order-independent.
function _update_rmax!(Rmax::Array{Float32,3}, DeltaAtRmax::Array{Float32,3},
                        delta_R::Array{Float32,3}, thr::Array{Float32,3}, R32::Float32)
    @inbounds Threads.@threads :static for i in eachindex(Rmax)
        if Rmax[i] < R32 && delta_R[i] > thr[i]
            Rmax[i] = R32
            DeltaAtRmax[i] = delta_R[i]
        end
    end
end
function _update_rmax!(Rmax::Array{Float32,3}, DeltaAtRmax::Array{Float32,3},
                        delta_R::Array{Float32,3}, thr::Float32, R32::Float32)
    @inbounds Threads.@threads :static for i in eachindex(Rmax)
        if Rmax[i] < R32 && delta_R[i] > thr
            Rmax[i] = R32
            DeltaAtRmax[i] = delta_R[i]
        end
    end
end

# Peak candidates at the current scale: 26-neighbour maxima of delta_R among cells that are
# unclaimed AND have passed the barrier at some radius >= the current one (Rmax > 0).
# Unlike compute_pp's collectors the barrier test is NOT applied to delta_R here -- passing
# is recorded in Rmax by _update_rmax!, which is the whole point of the method. Sorted by
# descending density at the cell's own Rmax (FRMF_PR.md step 4e), not at the current scale.
function _collect_candidates_pr(delta_R::Array{Float32,3}, claimed::Array{Bool,3},
                                 Rmax::Array{Float32,3}, DeltaAtRmax::Array{Float32,3},
                                 N::Int, prev::Vector{Int}, next::Vector{Int})
    nbuf = isdefined(Threads, :maxthreadid) ? Threads.maxthreadid() : Threads.nthreads()
    per_thread = [Tuple{Int,Int,Int,Float32,Float32}[] for _ in 1:nbuf]
    Threads.@threads :static for iz in 1:N
        buf = per_thread[Threads.threadid()]
        izp, izn = prev[iz], next[iz]
        @inbounds for iy in 1:N
            iyp, iyn = prev[iy], next[iy]
            for ix in 1:N
                claimed[ix, iy, iz] && continue
                Rmax[ix, iy, iz] > 0.0f0 || continue
                v = delta_R[ix, iy, iz]
                ixp, ixn = prev[ix], next[ix]
                if _is_max_fast(delta_R, v, ix, iy, iz, ixp, ixn, iyp, iyn, izp, izn)
                    push!(buf, (ix, iy, iz, DeltaAtRmax[ix, iy, iz], Rmax[ix, iy, iz]))
                end
            end
        end
    end
    candidates = reduce(vcat, per_thread)
    sort!(candidates, by = c -> -c[4])
    return candidates
end

"""
    compute_pr(N, L, z, cosmo; n_R=30, seed=42, Nreal=1, generator=generate_field,
               paired=false, barrier=ConstantBarrier(), f_min=0.2, radius_mode=:rmax,
               fftw_threads=1, to_device=identity, show_progress=false, verbose=false)
        -> NamedTuple

Method PR (peak-radius), the modification of Method P specified in `FRMF_PR.md`. Method P
accepts a peak only where it exceeds the barrier at the *smoothing* radius it was found at;
Method PR instead records for every cell the largest radius `Rmax` at which it ever exceeded
the barrier, and accepts a peak candidate if `Rmax > 0`. This follows Bond & Myers (1996) in
letting the peak's size be set by where it actually clears the barrier rather than by the
filter scale that happened to resolve it as a local maximum.

Signature, barrier handling, `paired`, `to_device` and return fields all match `compute_pp`;
only the acceptance rule and the claim radius differ. Barriers are pluggable exactly as
there, so PR1/PR2/PR3/PR4 are `ConstantBarrier`/`ESPTauBarrier`/`DeformationBarrier`/
`ODETableBarrier`.

**`radius_mode`** selects the claim radius. `:rmax` (default) is the method as specified:
claim a sphere of radius `Rmax[x]` and normalise `f_min` by `(4/3)pi Rmax[x]^3`
(`FRMF_PR.md` steps 4e/4f). `:current` claims radius `R_i` and normalises by
`(4/3)pi R_i^3` instead, so `Rmax` acts purely as a relaxed acceptance test and masses stay
bounded by the filter scale as in `compute_pp`; it is kept only as a diagnostic control that
isolates how much of PR's effect comes from the enlarged radius rather than from the
enlarged candidate set.

Note that in `:rmax` mode a peak found at a small scale can claim a much larger patch, so
candidates are processed in descending `delta` at their own `Rmax` (step 4e) rather than at
the current scale -- the ordering that approximates "largest predicted mass first".

Returns the same NamedTuple as `compute_pp` plus `radius_mode`.
"""
function compute_pr(N::Int, L::Float64, z::Float64, cosmo::CosmologyParams;
                     n_R::Int=30, seed::Int=42, Nreal::Int=1,
                     generator=generate_field,
                     paired::Bool=false,
                     barrier::AbstractBarrier=ConstantBarrier(),
                     f_min::Float64=0.2,
                     radius_mode::Symbol=:rmax,
                     fftw_threads::Int=1,
                     to_device=identity,
                     show_progress::Bool=false,
                     verbose::Bool=false)

    radius_mode in (:rmax, :current) ||
        throw(ArgumentError("radius_mode must be :rmax or :current, got $radius_mode"))

    cell_size = L / N
    R_min = 3.0 * cell_size
    R_max = L / 4.0
    @assert R_min < R_max "Box too small or grid too coarse for any valid smoothing scale"
    R_arr = exp.(range(log(R_min), log(R_max), length=n_R))
    M_arr = mass_from_R.(R_arr, Ref(cosmo))

    A  = normalize_amplitude(cosmo)
    dc = delta_c(z, cosmo)
    Dz     = growth_factor(z, cosmo)
    Dz_inv = Float32(1.0 / Dz)
    cell_volume = cell_size^3
    rho_m = rho_bar_m(cosmo)
    sigma_arr = [sigma_R(R, A, cosmo) for R in R_arr]

    set_num_threads(fftw_threads)

    k_cpu, _ = make_k_grid(N, L)
    k_dev    = to_device(k_cpu)
    work_hat   = similar(k_dev, ComplexF32, N÷2+1, N, N)
    delta_R    = similar(k_dev, Float32, N, N, N)
    irfft_plan = _make_irfft_plan(work_hat, N)

    claimed     = Array{Bool}(undef, N, N, N)
    Rmax        = Array{Float32}(undef, N, N, N)
    DeltaAtRmax = Array{Float32}(undef, N, N, N)
    prev = [i == 1 ? N : i - 1 for i in 1:N]
    next = [i == N ? 1 : i + 1 for i in 1:N]
    newly_buf = Int[]

    setup!(barrier, N, L, sigma_arr; to_device=to_device)

    n_per     = zeros(Float64, Nreal, n_R)
    nhalo_per = zeros(Float64, Nreal)

    gpu_str  = to_device === identity ? "cpu" : "gpu"
    mode_str = paired ? "paired" : "unpaired"
    println("  Running Method PR (peak-radius/$(barrier_name(barrier))): N=$N, L=$L h-1 Mpc, " *
            "Nreal=$Nreal ($mode_str), z=$z, f_min=$f_min, radius_mode=$radius_mode, " *
            "jl_threads=$(Threads.nthreads()), fftw=$fftw_threads, device=$gpu_str")

    function _pr_pass(dh_dev, norm, r)
        fill!(claimed, false)
        fill!(Rmax, 0.0f0)
        fill!(DeltaAtRmax, 0.0f0)
        reset!(barrier, r, seed)
        masses = Float64[]

        for i in n_R:-1:1
            R = R_arr[i]
            R32 = Float32(R)
            smooth_field_into!(delta_R, work_hat, dh_dev, k_dev, R, N, norm, irfft_plan)
            thr = compute_step!(barrier, dh_dev, k_dev, norm, i, sigma_arr, R)
            delta_R_cpu = delta_R isa Array{Float32,3} ? delta_R : Array(delta_R)

            # Step 4c: barrier test over ALL cells, recording the largest passing radius.
            if thr === nothing
                thr_z = compute_threshold!(barrier, i, sigma_arr, R, Dz)
                thr_cpu = thr_z isa Array{Float32,3} ? thr_z : Array(thr_z)
                _update_rmax!(Rmax, DeltaAtRmax, delta_R_cpu, thr_cpu, R32)
            elseif thr isa Float32
                _update_rmax!(Rmax, DeltaAtRmax, delta_R_cpu, thr * Dz_inv, R32)
            else
                thr_cpu = thr isa Array{Float32,3} ? thr : Array(thr)
                thr_cpu .*= Dz_inv
                _update_rmax!(Rmax, DeltaAtRmax, delta_R_cpu, thr_cpu, R32)
            end

            # Steps 4b/4d: peaks at this scale, among unclaimed cells with Rmax > 0.
            candidates = _collect_candidates_pr(delta_R_cpu, claimed, Rmax, DeltaAtRmax,
                                                 N, prev, next)
            n_accept = 0
            for (cx, cy, cz, _, rmx) in candidates
                claimed[cx, cy, cz] && continue
                R_claim = radius_mode === :rmax ? Float64(rmx) : R
                V_nominal = (4π/3) * R_claim^3 / cell_volume
                accepted, n_new = _claim_or_discard!(claimed, cx, cy, cz, R_claim, cell_size,
                                                       N, V_nominal, f_min, newly_buf)
                if accepted
                    push!(masses, rho_m * n_new * cell_volume)
                    n_accept += 1
                end
            end
            if verbose
                println("    R[$i]=$(round(R, digits=3)): $(length(candidates)) candidates, " *
                         "$n_accept accepted")
            end
        end

        return bin_halo_catalog(masses, L^3, M_arr), length(masses)
    end

    for r in 1:Nreal
        dh_cpu, norm, _ = generator(N, L, A, cosmo; seed = seed + r - 1)
        n_plus, nhalo_plus = _pr_pass(to_device(dh_cpu), norm, r)

        if paired
            dh_cpu2, norm2, _ = generator(N, L, A, cosmo; seed = seed + r - 1, anti = true)
            n_minus, nhalo_minus = _pr_pass(to_device(dh_cpu2), norm2, r)
            n_per[r, :]  .= (n_plus .+ n_minus) ./ 2
            nhalo_per[r]  = (nhalo_plus + nhalo_minus) / 2
        else
            n_per[r, :]  .= n_plus
            nhalo_per[r]  = nhalo_plus
        end
    end

    n_arr     = vec(mean(n_per, dims=1))
    n_std_arr = Nreal > 1 ? vec(std(n_per; dims=1, corrected=true)) : zeros(Float64, n_R)

    return (R=R_arr, M=M_arr, n=n_arr, n_std=n_std_arr,
            n_halos_mean=mean(nhalo_per),
            A=A, dc=dc, f_min=f_min, barrier_name=barrier_name(barrier),
            radius_mode=radius_mode, k_min=2π/L, k_nyq=π*N/L)
end

end # module
