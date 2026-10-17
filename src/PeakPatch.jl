module PeakPatch

using FFTW: set_num_threads
using Statistics: mean, std
using ProgressMeter: Progress, next!
using ..Cosmology: CosmologyParams, rho_bar_m
using ..PowerSpectrum: normalize_amplitude, sigma_R
using ..GrowthFactor: delta_c, growth_factor
using ..GridField: make_k_grid, generate_field, smooth_field_into!, _make_irfft_plan
using ..MassFunction: mass_from_R
using ..Barrier: AbstractBarrier, ConstantBarrier, setup!, reset!, compute_step!,
                  compute_threshold!, barrier_name

export compute_pp, is_local_max26, bin_halo_catalog

"""
    is_local_max26(delta_R, ix, iy, iz, N) -> Bool

True if cell (ix,iy,iz) strictly exceeds all 26 nearest neighbors, with periodic
wraparound (mod1). This is the grid-neighbor peak test of FRMF_project.md Section 3.5:
IsPeak(x) = AND over the 3x3x3 stencil (minus center) of delta_R(x) > delta_R(x+d).
Neighbors are compared using the raw field values regardless of any cell's claimed
status. Reference implementation for testing; `compute_pp`'s inner loop uses an
equivalent but faster form with precomputed periodic neighbor tables.
"""
function is_local_max26(delta_R::Array{Float32,3}, ix::Int, iy::Int, iz::Int, N::Int)
    v = @inbounds delta_R[ix, iy, iz]
    @inbounds for dz in -1:1, dy in -1:1, dx in -1:1
        (dx == 0 && dy == 0 && dz == 0) && continue
        jx = mod1(ix + dx, N); jy = mod1(iy + dy, N); jz = mod1(iz + dz, N)
        delta_R[jx, jy, jz] >= v && return false
    end
    return true
end

# Same 26-neighbor test as is_local_max26, but takes precomputed periodic neighbor
# indices (ixp,ixn,iyp,iyn,izp,izn) instead of calling mod1 per cell -- avoids ~3.5e9
# mod1 calls per R step at N=512. Written as 26 explicit comparisons (rather than a
# nested loop with early break) since Julia's multi-clause `for` loop break semantics
# are easy to get wrong; this form is unambiguous and inlines well.
@inline function _is_max_fast(delta_R::Array{Float32,3}, v::Float32,
                               ix::Int, iy::Int, iz::Int,
                               ixp::Int, ixn::Int, iyp::Int, iyn::Int, izp::Int, izn::Int)
    @inbounds begin
        delta_R[ixp, iyp, izp] >= v && return false
        delta_R[ix,  iyp, izp] >= v && return false
        delta_R[ixn, iyp, izp] >= v && return false
        delta_R[ixp, iy,  izp] >= v && return false
        delta_R[ix,  iy,  izp] >= v && return false
        delta_R[ixn, iy,  izp] >= v && return false
        delta_R[ixp, iyn, izp] >= v && return false
        delta_R[ix,  iyn, izp] >= v && return false
        delta_R[ixn, iyn, izp] >= v && return false
        delta_R[ixp, iyp, iz ] >= v && return false
        delta_R[ix,  iyp, iz ] >= v && return false
        delta_R[ixn, iyp, iz ] >= v && return false
        delta_R[ixp, iy,  iz ] >= v && return false
        delta_R[ixn, iy,  iz ] >= v && return false
        delta_R[ixp, iyn, iz ] >= v && return false
        delta_R[ix,  iyn, iz ] >= v && return false
        delta_R[ixn, iyn, iz ] >= v && return false
        delta_R[ixp, iyp, izn] >= v && return false
        delta_R[ix,  iyp, izn] >= v && return false
        delta_R[ixn, iyp, izn] >= v && return false
        delta_R[ixp, iy,  izn] >= v && return false
        delta_R[ix,  iy,  izn] >= v && return false
        delta_R[ixn, iy,  izn] >= v && return false
        delta_R[ixp, iyn, izn] >= v && return false
        delta_R[ix,  iyn, izn] >= v && return false
        delta_R[ixn, iyn, izn] >= v && return false
    end
    return true
end

# Threaded candidate scan: unclaimed local maxima with delta_R > threshold.
# Returns a Vector of (ix,iy,iz,value) sorted by value descending (step 3d ordering).
function _collect_candidates(delta_R::Array{Float32,3}, claimed::Array{Bool,3},
                              threshold::Float32, N::Int,
                              prev::Vector{Int}, next::Vector{Int})
    # threadid() ranges over all thread pools (default + interactive), not just
    # nthreads(); size the per-thread buffer by maxthreadid() to avoid a BoundsError.
    nbuf = isdefined(Threads, :maxthreadid) ? Threads.maxthreadid() : Threads.nthreads()
    per_thread = [Tuple{Int,Int,Int,Float32}[] for _ in 1:nbuf]
    Threads.@threads :static for iz in 1:N
        buf = per_thread[Threads.threadid()]
        izp, izn = prev[iz], next[iz]
        @inbounds for iy in 1:N
            iyp, iyn = prev[iy], next[iy]
            for ix in 1:N
                claimed[ix, iy, iz] && continue
                v = delta_R[ix, iy, iz]
                v <= threshold && continue
                ixp, ixn = prev[ix], next[ix]
                if _is_max_fast(delta_R, v, ix, iy, iz, ixp, ixn, iyp, iyn, izp, izn)
                    push!(buf, (ix, iy, iz, v))
                end
            end
        end
    end
    candidates = reduce(vcat, per_thread)
    sort!(candidates, by = c -> -c[4])
    return candidates
end

# Same as _collect_candidates, but with a per-cell threshold array instead of a scalar
# (mirrors the shore_update!/shore_update_barrier! split in GridField.jl) -- used for
# P2/P3, where the barrier (ESPTauBarrier/DeformationBarrier) returns Array{Float32,3}.
function _collect_candidates_barrier(delta_R::Array{Float32,3}, claimed::Array{Bool,3},
                                      threshold::Array{Float32,3}, N::Int,
                                      prev::Vector{Int}, next::Vector{Int})
    nbuf = isdefined(Threads, :maxthreadid) ? Threads.maxthreadid() : Threads.nthreads()
    per_thread = [Tuple{Int,Int,Int,Float32}[] for _ in 1:nbuf]
    Threads.@threads :static for iz in 1:N
        buf = per_thread[Threads.threadid()]
        izp, izn = prev[iz], next[iz]
        @inbounds for iy in 1:N
            iyp, iyn = prev[iy], next[iy]
            for ix in 1:N
                claimed[ix, iy, iz] && continue
                v = delta_R[ix, iy, iz]
                v <= threshold[ix, iy, iz] && continue
                ixp, ixn = prev[ix], next[ix]
                if _is_max_fast(delta_R, v, ix, iy, iz, ixp, ixn, iyp, iyn, izp, izn)
                    push!(buf, (ix, iy, iz, v))
                end
            end
        end
    end
    candidates = reduce(vcat, per_thread)
    sort!(candidates, by = c -> -c[4])
    return candidates
end

# Claim the spherical (Euclidean, periodic) patch of currently-unclaimed cells within
# radius R of (cx,cy,cz). If the surviving fraction n_new/V_nominal is below f_min,
# revert the claim (leaving `claimed` unchanged) and return (false, 0); otherwise keep
# the claim and return (true, n_new). `newly` is a caller-provided scratch buffer
# (emptied on entry, reused across candidates to avoid per-candidate allocation).
function _claim_or_discard!(claimed::Array{Bool,3}, cx::Int, cy::Int, cz::Int,
                             R::Float64, dx_cell::Float64, N::Int, V_nominal::Float64,
                             f_min::Float64, newly::Vector{Int})
    empty!(newly)
    w  = ceil(Int, R / dx_cell)
    R2 = R^2
    strideY = N
    strideZ = N * N
    @inbounds for dzi in -w:w
        zi = mod1(cz + dzi, N)
        zdist2 = (dzi * dx_cell)^2
        zdist2 > R2 && continue
        for dyi in -w:w
            yi = mod1(cy + dyi, N)
            ydist2 = zdist2 + (dyi * dx_cell)^2
            ydist2 > R2 && continue
            for dxi in -w:w
                xi = mod1(cx + dxi, N)
                dist2 = ydist2 + (dxi * dx_cell)^2
                dist2 > R2 && continue
                if !claimed[xi, yi, zi]
                    claimed[xi, yi, zi] = true
                    push!(newly, xi + strideY * (yi - 1) + strideZ * (zi - 1))
                end
            end
        end
    end
    n_new = length(newly)
    if n_new / V_nominal < f_min
        @inbounds for lin in newly
            claimed[lin] = false
        end
        return false, 0
    end
    return true, n_new
end

"""
    bin_halo_catalog(masses, V, M_grid) -> Vector{Float64}

Differential mass function n(M) = dn/d ln M from a halo catalog (e.g. `compute_pp`'s
per-realization mass list), binned onto the log-uniform `M_grid` (bin i is centered on
`M_grid[i]`, with the same log-width as the grid spacing). `V` is the box volume
[h^-3 Mpc^3]. Empty bins return 0.0 (not NaN): `compute_pp` averages this across
realizations, and 0 is a legitimate per-realization density estimate for an empty bin.
"""
function bin_halo_catalog(masses::Vector{Float64}, V::Float64, M_grid::Vector{Float64})
    n_bins = length(M_grid)
    dlnM = log(M_grid[end] / M_grid[1]) / (n_bins - 1)
    r = exp(dlnM / 2)
    edges = Vector{Float64}(undef, n_bins + 1)
    edges[1:n_bins] .= M_grid ./ r
    edges[n_bins+1]  = M_grid[end] * r
    counts = zeros(Int, n_bins)
    for m in masses
        i = searchsortedlast(edges, m)
        1 <= i <= n_bins && (counts[i] += 1)
    end
    return counts ./ (V * dlnM)
end

"""
    compute_pp(N, L, z, cosmo; n_R=30, seed=42, Nreal=1, generator=generate_field,
               paired=false, barrier=ConstantBarrier(), f_min=0.2, fftw_threads=1,
               to_device=identity, show_progress=false, verbose=false) -> NamedTuple

Method P (peak-patch shoreline, FRMF_project.md Section 5.5). Unlike Methods A-E
(`compute_frmf`), which assign a trajectory to every cell independently, Method P
restricts halo-candidate identification to local density maxima and assigns each
accepted peak its own spherical Lagrangian patch (Bond & Myers 1996).

Grid, R-range, and M-grid are identical to `compute_frmf`: N^3 cells, box side L
(h^-1 Mpc), R from 3*cell_size to L/4, log-uniform (n_R points).

Per realization: for each R from large to small, smooth the field, find unclaimed local
maxima above the barrier threshold (26-neighbor test, Section 3.5), process them in
descending density order, and claim a sphere of radius R of currently-unclaimed cells
around each accepted peak (spherical exclusion, Section 3.5). If the claimed fraction of
the nominal volume falls below `f_min`, the candidate is discarded (reverted) rather than
recorded. Accepted patches contribute a halo of mass M = rho_bar_m * n_claimed *
cell_volume (the *actual* claimed mass, not the nominal (4/3) pi rho_bar_m R^3) to a
per-realization catalog, which is then binned onto the M-grid via `bin_halo_catalog`.

Unlike `compute_frmf`, this is not a per-cell independent threshold test: the result is a
halo catalog (mass list), analogous to a halo-finder catalog, not a smooth
exceedance-fraction curve to be finite-differenced. `n`/`n_std` are the realization
mean/sample-std of the binned catalog density.

**Barrier (variant selector)**: any `AbstractBarrier` from `Barrier.jl` works --
`compute_pp` calls `setup!`/`reset!`/`compute_step!` exactly like `compute_frmf`'s
shoreline loop. `compute_step!` returning `Float32`/`Array{Float32,3}` (homogeneous
threshold) dispatches the candidate scan directly, scaled by `1/D(z)`; returning `nothing`
(nonlinear per-cell threshold: `ESPTauBarrier`/`DeformationBarrier`/`ODETableBarrier`)
means `compute_pp` instead calls `compute_threshold!(barrier, i, sigma_arr, R, Dz)` to get
the actual threshold at this run's redshift (`Dz` folded into the nonlinear reduction
itself -- see `AbstractBarrier`'s docstring).
  - `ConstantBarrier()` (default): Method P1, plain delta_c(z).
  - `ESPTauBarrier()`: Method P2, the trace-free shear invariant tau(x) (Castorina,
    Paranjape, Hahn & Sheth 2016) -- single free parameter `beta`, no eigenvalue sort.
  - `DeformationBarrier()`: Method P3, the Sandvik ellipsoidal threshold delta_ell(x)
    (same barrier as Method E), evaluated only at candidate cells here instead of every
    cell.
  - `ODETableBarrier()`: Method P4, the closed-form fit to the BM96 ODE table T(u,s)
    (same barrier as Method E2; Sec 12.7 found it more accurate than P3's Sandvik
    polynomial -- mean ~0.3% vs ~2% error in the core, typical-peak region, against
    the production table), evaluated only at candidate cells.
`STBarrier()`/`DiffusingBarrier()` also work mechanically (spatially-uniform / per-cell
dispatch covers them) but are not among the P1-P4 variants FRMF_project.md defines.

**GPU** (`to_device`, e.g. `CuArray` after `using CUDA`): moves the field/k-grid and, for
`ESPTauBarrier`/`DeformationBarrier`/`ODETableBarrier`, the barrier's own tensor-computation
scratch state onto device, so the smoothing IFFT and (for P2/P3/P4) the six-FFT Psi_ij tensor + per-cell
threshold reduction run entirely on GPU. The peak-scan and patch-claim are hand-written
CPU `Array`-indexed loops (candidate sort, stateful sequential region-growing) and stay
CPU-only regardless -- `delta_R` and the barrier's threshold are downloaded once per R
step, right before those. `n_halos_mean` (total catalog size) matches the CPU path exactly
at every N tested on an RTX 3050 (4 GB); the binned `n` array matches exactly for
P1/P2, and for P3 at small N (e.g. N=32), but at larger N (e.g. N=128) can differ by
<1% in one or two bins -- P3's per-cell eigenvalue solve runs Float32 on GPU vs Float64 on
CPU (see `symmetric3x3_eigenvalues`'s docstring), so a borderline cell can occasionally
land on the other side of the delta_ell threshold, nudging one halo's mass across a bin
edge; not a correctness bug, same order of magnitude as the Float32-vs-Float64 validation
bound. `scripts/benchmark_pp_gpu.jl` reports both n_halos_mean agreement and max per-bin
relative difference. Measured speedup grows with N and with how much
of the step budget the barrier's tensor computation dominates: P1 (no tensor computation)
is CPU-faster at N<=256 and only pulls ahead at N=256 (1.5x) since the smoothing IFFT alone
rarely amortizes transfer/launch overhead at modest N; P2/P3 (six extra FFTs + per-cell
reduction per step) win from N=128 (P2 1.4x, P3 2.0x) up to N=256 (P2 1.9x, P3 4.7x). Not
a universal win -- benchmark before relying on it (`scripts/benchmark_pp_gpu.jl`), and note
VRAM sets the ceiling on N well before compute_frmf's own to_device estimates (6+ extra N^3
Float32/ComplexF32 arrays for P2/P3's tensor state): the 4 GB RTX 3050 above ran P3 at
N=384 (1.7x speedup, VRAM-pressured relative to N=256's 4.7x) but ran out of memory at
N=512. A unified-memory AMD APU (Radeon 8060S/gfx1151, 124 GB shared RAM+VRAM) has no such
ceiling and reaches N=512 directly: P1 2.1x, P2 4.2x, P3 5.4x (n_halos_mean matching exactly
for P1/P2; P3 differed by 5 halos out of 42879, the same Float32-threshold-crossing effect
described above, at a correspondingly larger absolute cell count).
No `shoreline`/vector-`z` options (unlike `compute_frmf`) -- those extensions are deferred.

**Paired realizations** (Angulo & Pontzen 2016, §5B): set `paired=true` to run each
realization as a field/anti-field pair (`generator(...; anti=true)` for the second half,
same seed) and average the two resulting binned `n(M)` catalogs and halo counts -- mirrors
`compute_frmf`'s `paired` convention exactly, including that `Nreal` counts *pairs* (each
costs two full peak-scan/patch-claim passes, not one). Suppresses large-scale sample
variance the same way; unlike `compute_frmf`, the pairing here averages the two
realizations' independently-claimed halo catalogs post-binning, since peak-patch's
sequential patch-claiming has no notion of averaging mid-pipeline.

Returns NamedTuple: R, M (grid, same convention as compute_frmf), n, n_std (dn/dlnM
[h^3 Mpc^-3] and its realization std), n_halos_mean (mean total catalog size per
realization, for diagnostics), A, dc, f_min, barrier_name, k_min, k_nyq.
"""
function compute_pp(N::Int, L::Float64, z::Float64, cosmo::CosmologyParams;
                     n_R::Int=30, seed::Int=42, Nreal::Int=1,
                     generator=generate_field,
                     paired::Bool=false,
                     barrier::AbstractBarrier=ConstantBarrier(),
                     f_min::Float64=0.2,
                     fftw_threads::Int=1,
                     to_device=identity,
                     show_progress::Bool=false,
                     verbose::Bool=false)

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

    # k_dev/work_hat/delta_R live on whatever device to_device targets; the barrier's own
    # setup! (to_device=to_device below) allocates its scratch state to match, so
    # smooth_field_into! and compute_step! both run entirely on-device when to_device is a
    # GPU array constructor. The peak-scan/patch-claim below is inherently CPU-sequential
    # (candidate sort, stateful region-growing), so delta_R/thr are downloaded once per R
    # step, right before that -- everything upstream of the download is what benefits from
    # to_device (the smoothing IFFT, and for P2/P3 the six-FFT tensor + per-cell reduction).
    k_cpu, _ = make_k_grid(N, L)
    k_dev    = to_device(k_cpu)
    work_hat   = similar(k_dev, ComplexF32, N÷2+1, N, N)
    delta_R    = similar(k_dev, Float32, N, N, N)
    irfft_plan = _make_irfft_plan(work_hat, N)

    claimed = Array{Bool}(undef, N, N, N)
    prev = [i == 1 ? N : i - 1 for i in 1:N]
    next = [i == N ? 1 : i + 1 for i in 1:N]
    newly_buf = Int[]

    setup!(barrier, N, L, sigma_arr; to_device=to_device)

    n_per     = zeros(Float64, Nreal, n_R)
    nhalo_per = zeros(Float64, Nreal)

    gpu_str  = to_device === identity ? "cpu" : "gpu"
    mode_str = paired ? "paired" : "unpaired"
    println("  Running Method P (peak-patch/$(barrier_name(barrier))): N=$N, L=$L h-1 Mpc, " *
            "Nreal=$Nreal ($mode_str), z=$z, f_min=$f_min, " *
            "jl_threads=$(Threads.nthreads()), fftw=$fftw_threads, device=$gpu_str")

    prog = show_progress ? Progress(Nreal; desc="  Realizations: ", barlen=30) : nothing

    # One full peak-scan/patch-claim pass over an already-generated (device-resident)
    # field: R large -> small, threshold via compute_step!/compute_threshold!, claim
    # spherical patches, bin the resulting catalog. Returns (n(M) vector, halo count).
    # Factored out so `paired` can run it twice (once per anti-field pair) and average
    # the two independent catalogs, mirroring compute_frmf's paired convention.
    function _pp_pass(dh_dev, norm, r)
        fill!(claimed, false)
        reset!(barrier, r, seed)
        masses = Float64[]

        for i in n_R:-1:1
            R = R_arr[i]
            smooth_field_into!(delta_R, work_hat, dh_dev, k_dev, R, N, norm, irfft_plan)
            thr = compute_step!(barrier, dh_dev, k_dev, norm, i, sigma_arr, R)
            # Peak-scan/patch-claim are hand-written CPU Array loops; download once here.
            delta_R_cpu = delta_R isa Array{Float32,3} ? delta_R : Array(delta_R)
            candidates = if thr === nothing
                # Nonlinear per-cell threshold (Deformation/ODETable/ESPTau): Dz must be
                # folded into the reduction itself -- see AbstractBarrier's docstring.
                thr_z = compute_threshold!(barrier, i, sigma_arr, R, Dz)
                if thr_z isa Real
                    # uniform but z-dependent (STBarrier): Dz already folded in
                    _collect_candidates(delta_R_cpu, claimed, Float32(thr_z), N, prev, next)
                else
                    thr_cpu = thr_z isa Array{Float32,3} ? thr_z : Array(thr_z)
                    _collect_candidates_barrier(delta_R_cpu, claimed, thr_cpu, N, prev, next)
                end
            elseif thr isa Float32
                _collect_candidates(delta_R_cpu, claimed, thr * Dz_inv, N, prev, next)
            else
                thr_cpu = thr isa Array{Float32,3} ? thr : Array(thr)
                thr_cpu .*= Dz_inv
                _collect_candidates_barrier(delta_R_cpu, claimed, thr_cpu, N, prev, next)
            end
            V_nominal  = (4π/3) * R^3 / cell_volume
            n_accept   = 0
            for (cx, cy, cz, _) in candidates
                claimed[cx, cy, cz] && continue
                accepted, n_new = _claim_or_discard!(claimed, cx, cy, cz, R, cell_size, N,
                                                       V_nominal, f_min, newly_buf)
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
        n_plus, nhalo_plus = _pp_pass(to_device(dh_cpu), norm, r)

        if paired
            dh_cpu2, norm2, _ = generator(N, L, A, cosmo; seed = seed + r - 1, anti = true)
            n_minus, nhalo_minus = _pp_pass(to_device(dh_cpu2), norm2, r)
            n_per[r, :]  .= (n_plus .+ n_minus) ./ 2
            nhalo_per[r]  = (nhalo_plus + nhalo_minus) / 2
        else
            n_per[r, :]  .= n_plus
            nhalo_per[r]  = nhalo_plus
        end
        show_progress && next!(prog)
    end

    n_arr     = vec(mean(n_per, dims=1))
    n_std_arr = Nreal > 1 ? vec(std(n_per; dims=1, corrected=true)) : zeros(Float64, n_R)

    return (R=R_arr, M=M_arr, n=n_arr, n_std=n_std_arr,
            n_halos_mean=mean(nhalo_per),
            A=A, dc=dc, f_min=f_min, barrier_name=barrier_name(barrier),
            k_min=2π/L, k_nyq=π*N/L)
end

end # module
