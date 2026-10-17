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

# Record, for every cell, the radius at which it crosses the barrier, and carry the previous
# step's margin so that crossing can be located BETWEEN grid points.
#
# The margin is g_i(y) = delta_{R_i}(y) - B_{R_i}(y); the cell clears the barrier when g > 0.
# delta_R at a peak rises monotonically as R falls, so each cell crosses g=0 exactly once.
# Taking Rmax = R_i at the first grid radius with g_i > 0 FLOORS that crossing to the grid and
# makes every patch systematically too small: one grid step is exactly one mass bin (dlnM =
# 3 dlnR), a mass factor 1.47 at n_R=30, which at the z=5 slope is a factor ~2 in n(M).
#
# So interpolate g linearly in ln R between the bracketing samples and solve g = 0:
#     t = g_prev/(g_prev - g),   ln Rmax = ln R_prev + t (ln R - ln R_prev)
# With g_prev <= 0 < g this gives t in [0,1], hence R <= Rmax <= R_prev: never smaller than the
# floored value, never more than one grid step above it.
#
# `first_step` handles the largest radius, where there is no previous sample: a cell already
# above the barrier there has its true crossing outside the grid, so it stays floored at R_1.
# `interp=false` restores the plain flooring, kept as the control for measuring the bias.
#
# DeltaAtRmax deliberately stores delta at the grid radius where the crossing was DETECTED, not
# the interpolated delta at Rmax -- the latter equals the barrier by construction and so carries
# no ordering information (for a constant barrier it would be identical for every peak).
@inline function _assign_rmax(g::Float32, gp::Float32, R32::Float32, lnR::Float32,
                               lnR_prev::Float32, first_step::Bool, interp::Bool)
    (!interp || first_step) && return R32
    t = gp / (gp - g)            # gp <= 0 < g, so the denominator is strictly negative
    return exp(lnR_prev + t * (lnR - lnR_prev))
end

function _update_rmax!(Rmax::Array{Float32,3}, DeltaAtRmax::Array{Float32,3},
                        crit_prev::Array{Float32,3}, delta_R::Array{Float32,3},
                        thr::Array{Float32,3}, R32::Float32, lnR::Float32, lnR_prev::Float32,
                        first_step::Bool, interp::Bool)
    @inbounds Threads.@threads :static for i in eachindex(Rmax)
        g = delta_R[i] - thr[i]
        if Rmax[i] <= 0.0f0 && g > 0.0f0
            Rmax[i] = _assign_rmax(g, crit_prev[i], R32, lnR, lnR_prev, first_step, interp)
            DeltaAtRmax[i] = delta_R[i]
        end
        crit_prev[i] = g
    end
end
function _update_rmax!(Rmax::Array{Float32,3}, DeltaAtRmax::Array{Float32,3},
                        crit_prev::Array{Float32,3}, delta_R::Array{Float32,3},
                        thr::Float32, R32::Float32, lnR::Float32, lnR_prev::Float32,
                        first_step::Bool, interp::Bool)
    @inbounds Threads.@threads :static for i in eachindex(Rmax)
        g = delta_R[i] - thr
        if Rmax[i] <= 0.0f0 && g > 0.0f0
            Rmax[i] = _assign_rmax(g, crit_prev[i], R32, lnR, lnR_prev, first_step, interp)
            DeltaAtRmax[i] = delta_R[i]
        end
        crit_prev[i] = g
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
               interpolate=true, fftw_threads=1, to_device=identity, show_progress=false,
               verbose=false) -> NamedTuple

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

**`interpolate`** (default `true`) locates each cell's barrier crossing BETWEEN filter-grid
points, by linear interpolation in `ln R` of the margin `delta_R - B_R` against the previous
step's value. Without it `Rmax` is floored to the grid, which biases every patch small by up to
one full grid step -- and since `dlnM = 3 dlnR` exactly, one step is one whole mass bin (a mass
factor 1.47 at `n_R=30`, i.e. a factor ~2 in `n(M)` at the z=5 slope). Set `interpolate=false`
to recover the floored behaviour; it is the control for measuring that bias, not a recommended
mode. The largest radius stays floored either way, since a cell already above the barrier there
has its crossing outside the grid.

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
                     interpolate::Bool=true,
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
    crit_prev   = Array{Float32}(undef, N, N, N)

    # Host staging buffers for the two per-step GPU downloads. Allocating these fresh each R
    # step (`Array(delta_R)`) costs 2*N^3 Float32 of garbage per step -- 8 GiB per step at
    # N=1024, 240 GiB over a 30-step scan. On 2026-10-15 that outran the GC and triggered a
    # global OOM that killed the run, the login session and the network with it. Allocated once
    # here and reused; nothing extra on the CPU path, where the arrays are already host-side.
    on_device    = to_device !== identity
    delta_R_host = on_device ? Array{Float32}(undef, N, N, N) : nothing
    thr_host     = on_device ? Array{Float32}(undef, N, N, N) : nothing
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
            "interpolate=$interpolate, " *
            "jl_threads=$(Threads.nthreads()), fftw=$fftw_threads, device=$gpu_str")

    function _pr_pass(dh_dev, norm, r)
        fill!(claimed, false)
        fill!(Rmax, 0.0f0)
        fill!(DeltaAtRmax, 0.0f0)
        fill!(crit_prev, 0.0f0)
        reset!(barrier, r, seed)
        masses = Float64[]

        for i in n_R:-1:1
            R = R_arr[i]
            R32 = Float32(R)
            # R_arr is ascending, so the loop runs from the largest radius down; the "previous,
            # larger" sample is index i+1.
            first_step = (i == n_R)
            lnR      = Float32(log(R))
            lnR_prev = first_step ? lnR : Float32(log(R_arr[i+1]))
            smooth_field_into!(delta_R, work_hat, dh_dev, k_dev, R, N, norm, irfft_plan)
            thr = compute_step!(barrier, dh_dev, k_dev, norm, i, sigma_arr, R)
            delta_R_cpu = delta_R isa Array{Float32,3} ? delta_R :
                          copyto!(delta_R_host::Array{Float32,3}, delta_R)

            # Step 4c: barrier test over ALL cells, recording the largest passing radius.
            if thr === nothing
                thr_z = compute_threshold!(barrier, i, sigma_arr, R, Dz)
                if thr_z isa Real
                    # uniform but z-dependent (STBarrier): Dz already folded in
                    _update_rmax!(Rmax, DeltaAtRmax, crit_prev, delta_R_cpu, Float32(thr_z),
                                  R32, lnR, lnR_prev, first_step, interpolate)
                else
                    thr_cpu = thr_z isa Array{Float32,3} ? thr_z :
                              copyto!(thr_host::Array{Float32,3}, thr_z)
                    _update_rmax!(Rmax, DeltaAtRmax, crit_prev, delta_R_cpu, thr_cpu, R32,
                                  lnR, lnR_prev, first_step, interpolate)
                end
            elseif thr isa Float32
                _update_rmax!(Rmax, DeltaAtRmax, crit_prev, delta_R_cpu, thr * Dz_inv, R32,
                              lnR, lnR_prev, first_step, interpolate)
            else
                thr_cpu = thr isa Array{Float32,3} ? thr :
                          copyto!(thr_host::Array{Float32,3}, thr)
                thr_cpu .*= Dz_inv
                _update_rmax!(Rmax, DeltaAtRmax, crit_prev, delta_R_cpu, thr_cpu, R32,
                              lnR, lnR_prev, first_step, interpolate)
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
            radius_mode=radius_mode, interpolate=interpolate, k_min=2π/L, k_nyq=π*N/L)
end

end # module
