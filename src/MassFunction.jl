module MassFunction

using FFTW: plan_irfft, set_num_threads, MEASURE
using LinearAlgebra: mul!
using ProgressMeter: Progress, next!
using Statistics: mean, std
using HDF5: h5open, attributes, File, Group
using ..Cosmology: CosmologyParams, rho_bar_m
using ..PowerSpectrum: normalize_amplitude, sigma_R, sigma_R_box
using ..GrowthFactor: delta_c, growth_factor
using ..GridField: make_k_grid, generate_field, smooth_field_into!,
                   exceedance_fraction, measure_skewness, measure_rms,
                   shore_update!, shore_update_barrier!
using ..Barrier: AbstractBarrier, ConstantBarrier, setup!, reset!, compute_step!,
                  compute_threshold!, barrier_name

export mass_from_R, R_from_mass, mass_grid, compute_exceedance, compute_shoreline,
       save_frmf_result, load_frmf_result

# CPU arrays: FFTW.MEASURE for best throughput. GPU arrays: no flags kwarg (cuFFT/rocFFT).
_make_irfft_plan(w::Array{ComplexF32}, N) = plan_irfft(w, N; flags=MEASURE)
_make_irfft_plan(w::AbstractArray, N)     = plan_irfft(w, N)

"""
    mass_from_R(R, cosmo) -> Float64

Mass enclosed in a sphere of comoving radius R (h⁻¹ Mpc):
  M = (4/3)π ρ̄_m R³   [h⁻¹ M⊙]
"""
function mass_from_R(R::Float64, cosmo::CosmologyParams)
    return (4π/3) * rho_bar_m(cosmo) * R^3
end

"""
    R_from_mass(M, cosmo) -> Float64

Comoving radius corresponding to mass M (h⁻¹ M⊙):
  R = (3M / 4π ρ̄_m)^{1/3}   [h⁻¹ Mpc]
"""
function R_from_mass(M::Float64, cosmo::CosmologyParams)
    return (3M / (4π * rho_bar_m(cosmo)))^(1/3)
end

"""
    mass_grid(N, L, cosmo; n_R=30) -> (R_arr, M_arr)

Log-uniform smoothing radii R (h⁻¹ Mpc) and halo masses M (h⁻¹ M⊙) used by the
mass-function methods: R spans [3×cell_size, L/4] in n_R points. Useful for pre-computing
the evaluation grid before a run (e.g. for theoretical curves on the same grid as a FRMF
run).
"""
function mass_grid(N::Int, L::Float64, cosmo::CosmologyParams; n_R::Int=30)
    cell_size = L / N
    R_min = 3.0 * cell_size
    R_max = L / 4.0
    @assert R_min < R_max "Box too small or grid too coarse for any valid smoothing scale"
    R_arr = exp.(range(log(R_min), log(R_max), length=n_R))
    return R_arr, mass_from_R.(R_arr, Ref(cosmo))
end

# Shared documentation for compute_exceedance / compute_shoreline. Both measure the mass
# function by counting cells of a top-hat-smoothed density field against a collapse
# threshold (a `barrier`), then differencing; they differ only in how cells are counted.
const _MF_DOC = """
    compute_exceedance(N, L, z, cosmo; kwargs...) -> NamedTuple
    compute_shoreline(N, L, z, cosmo; kwargs...) -> NamedTuple

FRMF mass function, averaged over Nreal independent realizations (or pairs).

Grid: N³ cells, box side L (h⁻¹ Mpc). Fields stored as Float32; physics integrals Float64.
Smoothing radii: [3×cell_size, L/4] log-uniformly spaced (n_R points).
Seeds: seed, seed+1, …, seed+Nreal-1.

**The two counting methods**

- `compute_exceedance` — for each R, count the fraction of cells above the barrier and
  multiply by 2 (the Press-Schechter cloud-in-cloud prescription). Exact for a Gaussian
  field with a constant barrier; approximate for non-Gaussian fields.
- `compute_shoreline` — first-upcrossing shoreline (BCEK excursion-set): process R from
  large to small and claim each cell at most once. No factor of 2; correct for Gaussian
  and non-Gaussian fields alike.

**Barrier**

`barrier` is an `AbstractBarrier` (default `ConstantBarrier()`), applied uniformly by both
methods. See `Barrier` for the concrete types: `ConstantBarrier`, `STBarrier`,
`DiffusingBarrier`, `DeformationBarrier` (Sandvik), `ESPTauBarrier`, `ODETableBarrier`
(BM96 ODE table).

**Redshift**

`z` may be a scalar `Float64` or an `AbstractVector` of redshifts.  When a vector is
given the expensive field generation and top-hat smoothing are performed only once; only
the cheap threshold `δ_c(z)` is evaluated per redshift.

- Scalar z: all returned arrays are 1-D (length n_R) — same as before.
- Vector z: z-dependent fields (`f`, `n`, `n_std`, `nu`, `dc`) are 2-D matrices
  of shape (n_R, n_z); z-independent fields (`R`, `M`, `sigma_M`, `sigma_M_box`,
  `sigma_M_measured`, `s3_mean`, `s3_std`) remain 1-D. The NamedTuple also gains
  a `z` field containing the input redshift array.

**Field generators**

`generator` is a callable `(N, L, A, cosmo; seed) -> (delta_hat, norm_factor, k_mag)`.
Default: `generate_field` (Gaussian). For non-Gaussian fields pass a closure, e.g.:
    generator = (N,L,A,c; seed=42) -> generate_ng_field(N,L,A,c,100.0; seed=seed)

**Paired realizations (§5B)**

Set `paired=true` to use the Angulo & Pontzen (2016) pairing technique: for each seed,
both a + field and its anti-field are generated; statistics are averaged over the pair.
This suppresses sample variance by ~4× at fixed computational cost.

`Nreal` is the number of *pairs*; each pair costs two field evaluations.

When `paired=true` the anti-field is produced by calling
    generator(N, L, A, cosmo; seed=seed+r-1, anti=true)
so the generator must accept an `anti::Bool=false` keyword.  The built-in generators
`generate_field` and `generate_ng_field` both support it.  For a custom closure:
    gen = (N,L,A,c; seed=42, anti=false) -> generate_ng_field(N,L,A,c,fNL; seed=seed, anti=anti)

**Threading**

Realizations always run serially.  Intra-realization parallelism is provided at two levels:

- `fftw_threads`: number of threads used by FFTW for the FFT transforms.  Passed directly to
  `FFTW.set_num_threads`; affects all plans created after this call.  Default 1.
- Julia threads: the per-element loops (spectral shaping, top-hat windowing, exceedance count,
  skewness/sigma reductions) automatically use all available Julia threads.  Set
  JULIA_NUM_THREADS before starting Julia; the current thread count is printed at startup.
- `to_device`: array constructor used to move `delta_hat` and `k_mag` to the compute device
  before the smoothing loop, and forwarded to the barrier's `setup!`.  Default `identity`
  (CPU).  Pass `CuArray` (after `using CUDA`) for NVIDIA, or `ROCArray` (after
  `using AMDGPU`) for AMD.  Field generation always runs on CPU; the smoothing loop
  (top-hat multiply + irfft + reductions) and, for `DeformationBarrier`/`ODETableBarrier`/
  `ESPTauBarrier`, the six-FFT tensor computation and per-cell reduction all run on GPU.

Returns NamedTuple with fields:
  - `R`, `M`              smoothing radii [h⁻¹ Mpc] and halo masses [h⁻¹ M⊙]
  - `f`                   mean exceedance fraction f(>M, z) over Nreal realizations/pairs
  - `n`                   halo mass function dn/d ln M [h³ Mpc⁻³], central differences
  - `n_std`               sample std of n across realizations (0 for Nreal=1); divide by √Nreal for error on the mean
  - `NgtM`                cumulative mass function N(>M, z) [h³ Mpc⁻³] = 2 ρ̄_m f(>M)/M (PS mass-fraction relation)
  - `NgtM_std`            sample std of N(>M) across realizations (0 for Nreal=1)
  - `sigma_M`             σ_M (continuous integral, z=0)
  - `sigma_M_box`         σ_M integrating only box modes [k_min, k_Nyq]
  - `sigma_M_measured`    σ_M measured from smoothed field, averaged over realizations
  - `s3_mean`             mean reduced skewness S₃(R) = ⟨δ³⟩/⟨δ²⟩²; pair-averaged when paired=true
  - `s3_std`              sample std of S₃ across Nreal realizations/pairs (0 for Nreal=1)
  - `nu`                  ν = δ_c(z)/σ_M (continuous); 2-D (n_R × n_z) when z is a vector
  - `A`, `dc`             normalization amplitude, δ_c(z); `dc` is a vector when z is a vector
  - `z`                   redshift array (only present when z input is a vector)
  - `k_min`, `k_nyq`      IR and UV k-limits of this box
"""

"""
    compute_exceedance(N, L, z, cosmo; kwargs...) -> NamedTuple

Simple exceedance mass function: fraction of cells above the barrier, ×2 (Press-Schechter).
See the shared docstring (`compute_shoreline`) for the full keyword and return-field
specification.
"""
function compute_exceedance(N::Int, L::Float64, z, cosmo::CosmologyParams; kwargs...)
    return _compute_mf(N, L, z, cosmo; method=:exceedance, kwargs...)
end

"""
    compute_shoreline(N, L, z, cosmo; kwargs...) -> NamedTuple

First-upcrossing (shoreline) mass function: each cell claimed at most once, R from large to
small. See the shared docstring for the full keyword and return-field specification.
"""
function compute_shoreline(N::Int, L::Float64, z, cosmo::CosmologyParams; kwargs...)
    return _compute_mf(N, L, z, cosmo; method=:shoreline, kwargs...)
end

function _compute_mf(N::Int, L::Float64, z, cosmo::CosmologyParams;
                     method::Symbol,
                     n_R::Int=30, seed::Int=42, Nreal::Int=1,
                     generator=generate_field,
                     paired::Bool=false,
                     fftw_threads::Int=1,
                     to_device=identity,
                     barrier::AbstractBarrier=ConstantBarrier(),
                     show_progress::Bool=false,
                     verbose_memory::Bool=false)

    @assert method in (:exceedance, :shoreline) "method must be :exceedance or :shoreline"

    scalar_z = !(z isa AbstractVector)
    z_arr    = scalar_z ? [Float64(z)] : Float64.(z)
    n_z      = length(z_arr)

    cell_size = L / N
    R_min = 3.0 * cell_size
    R_max = L / 4.0
    @assert R_min < R_max "Box too small or grid too coarse for any valid smoothing scale"

    R_arr = exp.(range(log(R_min), log(R_max), length=n_R))

    A         = normalize_amplitude(cosmo)
    dc_arr    = [delta_c(zi, cosmo) for zi in z_arr]
    k_min_box = 2π / L
    k_nyq     = π * N / L

    set_num_threads(fftw_threads)

    M_arr         = mass_from_R.(R_arr, Ref(cosmo))
    sigma_arr     = [sigma_R(R, A, cosmo) for R in R_arr]
    sigma_box_arr = [sigma_R_box(R, A, cosmo, k_min_box, k_nyq) for R in R_arr]

    # k_mag is identical for every realization; upload to device once and share.
    k_cpu, _ = make_k_grid(N, L)
    k_dev    = to_device(k_cpu)

    # work_hat/delta_R shape depends only on N and to_device, not on per-realization data,
    # so build them (and the irfft plan) once and reuse across all realizations/pairs —
    # avoids rebuilding a MEASURE-mode plan (expensive) on every realization.
    work_hat   = similar(k_dev, ComplexF32, N÷2+1, N, N)
    delta_R    = similar(k_dev, Float32, N, N, N)
    irfft_plan = _make_irfft_plan(work_hat, N)
    # DiffusingBarrier's random-walk scratch is CPU-only (its setup! ignores to_device), so
    # its compute_threshold! returns a CPU array even when delta_R lives on device. Keep one
    # reusable host buffer for that download, matching compute_pp's delta_R_host staging (a
    # fresh `Array(delta_R)` per (R, z) would allocate n_R*n_z throwaway N^3 arrays).
    delta_R_host = to_device === identity ? nothing : Array{Float32}(undef, N, N, N)

    # setup! allocates any scratch arrays the barrier needs; called once per run.
    # to_device is forwarded so DeformationBarrier/ODETableBarrier/ESPTauBarrier's
    # six-FFT tensor computation and per-cell reduction run on-device, matching
    # compute_pp's existing pattern.
    setup!(barrier, N, L, sigma_arr; to_device=to_device)

    mode_str = paired ? "paired" : "unpaired"
    z_str    = scalar_z ? "z=$(z_arr[1])" : "$(n_z) redshifts"
    gpu_str  = to_device === identity ? "cpu" : "gpu"
    meth_str = method === :shoreline ? "shoreline/" * barrier_name(barrier) : "exceedance/" * barrier_name(barrier)
    println("  Running FRMF: N=$N, L=$L h⁻¹Mpc, Nreal=$Nreal ($mode_str), $z_str, method=$meth_str, jl_threads=$(Threads.nthreads()), fftw=$fftw_threads, device=$gpu_str")

    # Per-realization storage. f_per is 3-D: (Nreal, n_R, n_z).
    # sigma_meas and s3 are z-independent: (Nreal, n_R).
    f_per          = zeros(Float64, Nreal, n_R, n_z)
    sigma_meas_per = zeros(Float64, Nreal, n_R)
    s3_per         = zeros(Float64, Nreal, n_R)

    prog = show_progress ? Progress(Nreal; desc="  Realizations: ", barlen=30) : nothing

    # Exceedance fractions at one smoothing radius R_arr[i], for every redshift. Returns a
    # length-n_z vector. Mirrors the shoreline threshold dispatch: ConstantBarrier is the
    # only homogeneous barrier and is evaluated at δ_c(z) directly (the PS prescription);
    # every other barrier goes through compute_step!/compute_threshold!.
    function _exceedance_row(i, field, norm)
        out = zeros(Float64, n_z)
        thr = compute_step!(barrier, field, k_dev, norm, i, sigma_arr, R_arr[i])
        for j in 1:n_z
            if thr isa Float32
                out[j] = exceedance_fraction(delta_R, delta_c(z_arr[j], cosmo))
            elseif thr === nothing
                thr_z = compute_threshold!(barrier, i, sigma_arr, R_arr[i],
                                           growth_factor(z_arr[j], cosmo))
                if thr_z isa Real
                    out[j] = exceedance_fraction(delta_R, Float64(thr_z))
                elseif thr_z isa Array{Float32,3} && delta_R_host !== nothing
                    # CPU-only per-cell threshold (DiffusingBarrier) with a device-resident
                    # field: download delta_R once into the shared host buffer.
                    copyto!(delta_R_host::Array{Float32,3}, delta_R)
                    out[j] = exceedance_fraction(delta_R_host, thr_z)
                else
                    out[j] = exceedance_fraction(delta_R, thr_z)
                end
            else
                error("barrier compute_step! returned unsupported type $(typeof(thr))")
            end
        end
        return out
    end

    function run_realization(r)
        # Generator always runs on CPU; upload to device (identity = no-op on CPU).
        dh_cpu, norm, _ = generator(N, L, A, cosmo; seed = seed + r - 1)
        dh = to_device(dh_cpu)

        if method === :shoreline
            # Shoreline first-upcrossing: R large → small. Barrier type determines
            # the threshold per step via compute_step!. GPU: irfft on device; delta_R
            # downloaded to CPU for shore_update. `field`/`k_dev` are passed directly
            # (device-resident when to_device is a GPU array constructor) so
            # DeformationBarrier/ODETableBarrier/ESPTauBarrier's tensor computation and
            # reduction run on the same device as the barrier's own setup! -- only the
            # nonlinear per-cell threshold (thr === nothing branch) needs downloading to
            # CPU, right before the CPU-only shore_update_barrier! call, mirroring
            # compute_pp's existing device handling.
            function _shore_loop(field)
                shores = [zeros(Bool, N, N, N) for _ in 1:n_z]
                fout   = zeros(Float64, n_R, n_z)
                σ_out  = zeros(Float64, n_R)
                s3_out = zeros(Float64, n_R)
                cumul  = zeros(Int, n_z)
                ntot   = N^3
                reset!(barrier, r, seed)
                for i in n_R:-1:1
                    smooth_field_into!(delta_R, work_hat, field, k_dev, R_arr[i], N, norm, irfft_plan)
                    σ_out[i]  = measure_rms(delta_R)
                    s3_out[i] = measure_skewness(delta_R)
                    dR_cpu = delta_R isa Array{Float32,3} ? delta_R : Array(delta_R)
                    thr = compute_step!(barrier, field, k_dev, norm,
                                        i, sigma_arr, R_arr[i])
                    for j in 1:n_z
                        if thr === nothing
                            # Nonlinear per-cell threshold (Deformation/ODETable/ESPTau):
                            # Dz must be folded into the reduction itself, not applied as
                            # a uniform post-hoc divisor -- see AbstractBarrier's docstring.
                            Dz = growth_factor(z_arr[j], cosmo)
                            thr_z = compute_threshold!(barrier, i, sigma_arr, R_arr[i], Dz)
                            if thr_z isa Real
                                # spatially uniform but z-dependent (STBarrier): Dz is already
                                # inside the value, so no further 1/D(z) scaling here
                                cumul[j] += shore_update!(shores[j], dR_cpu, Float32(thr_z))
                            else
                                thr_cpu = thr_z isa Array{Float32,3} ? thr_z : Array(thr_z)
                                cumul[j] += shore_update_barrier!(shores[j], dR_cpu, thr_cpu)
                            end
                        elseif thr isa Float32
                            Dz_inv = Float32(1.0 / growth_factor(z_arr[j], cosmo))
                            cumul[j] += shore_update!(shores[j], dR_cpu, thr * Dz_inv)
                        else
                            Dz_inv = Float32(1.0 / growth_factor(z_arr[j], cosmo))
                            cumul[j] += shore_update_barrier!(shores[j], dR_cpu, thr, Dz_inv)
                        end
                        fout[i, j] = cumul[j] / ntot
                    end
                end
                return fout, σ_out, s3_out
            end

            if paired
                f_p, σ_p, s3_p = _shore_loop(dh)
                dh = nothing
                dh_cpu2, _, _ = generator(N, L, A, cosmo; seed = seed + r - 1, anti = true)
                dh = to_device(dh_cpu2)
                f_m, _, s3_m = _shore_loop(dh)
                for i in 1:n_R, j in 1:n_z
                    f_per[r, i, j] = (f_p[i, j] + f_m[i, j]) / 2
                end
                sigma_meas_per[r, :] = σ_p        # σ is even under δ → −δ
                s3_per[r, :]         = (s3_p .+ s3_m) ./ 2
            else
                f_out, σ_out, s3_out = _shore_loop(dh)
                f_per[r, :, :]       .= f_out
                sigma_meas_per[r, :] .= σ_out
                s3_per[r, :]         .= s3_out
            end

        else
            # Exceedance: fraction of cells above the barrier, ×2 applied at output stage.
            if paired
                f_p  = zeros(Float64, n_R, n_z)
                s3_p = zeros(Float64, n_R)
                σ_p  = zeros(Float64, n_R)
                reset!(barrier, r, seed)
                for (i, R) in enumerate(R_arr)
                    smooth_field_into!(delta_R, work_hat, dh, k_dev, Float64(R), N, norm, irfft_plan)
                    s3_p[i] = measure_skewness(delta_R)
                    σ_p[i]  = measure_rms(delta_R)
                    f_p[i, :] .= _exceedance_row(i, dh, norm)
                end
                dh = nothing
                dh_cpu2, _, _ = generator(N, L, A, cosmo; seed = seed + r - 1, anti = true)
                dh = to_device(dh_cpu2)
                reset!(barrier, r, seed)
                for (i, R) in enumerate(R_arr)
                    smooth_field_into!(delta_R, work_hat, dh, k_dev, Float64(R), N, norm, irfft_plan)
                    s3_m = measure_skewness(delta_R)
                    f_m = _exceedance_row(i, dh, norm)
                    for j in 1:n_z
                        f_per[r, i, j] = (f_p[i, j] + f_m[j]) / 2
                    end
                    sigma_meas_per[r, i] = σ_p[i]       # σ is even under δ → −δ
                    s3_per[r, i]         = (s3_p[i] + s3_m) / 2
                end
            else
                reset!(barrier, r, seed)
                for (i, R) in enumerate(R_arr)
                    smooth_field_into!(delta_R, work_hat, dh, k_dev, Float64(R), N, norm, irfft_plan)
                    f_per[r, i, :] .= _exceedance_row(i, dh, norm)
                    sigma_meas_per[r, i] = measure_rms(delta_R)
                    s3_per[r, i]         = measure_skewness(delta_R)
                end
            end
        end

        show_progress && next!(prog)
    end

    for r in 1:Nreal
        run_realization(r)
    end

    # f_arr: (n_R, n_z); sigma/s3: (n_R,)
    f_arr          = dropdims(mean(f_per,          dims=1), dims=1)
    sigma_meas_arr = vec(mean(sigma_meas_per, dims=1))
    s3_mean_arr    = vec(mean(s3_per,         dims=1))
    s3_std_arr     = Nreal > 1 ?
        vec(std(s3_per; dims=1, corrected=true)) :
        zeros(Float64, n_R)

    # n(M,z) = -ps_factor * ρ̄_m/M × ∂f/∂ln M via central differences. n_per: (Nreal, n_R, n_z).
    # ps_factor=1 for shoreline (no cloud-in-cloud correction needed);
    # ps_factor=2 for exceedance (Press-Schechter factor of 2).
    lnM       = log.(M_arr)
    rho_m     = rho_bar_m(cosmo)
    ps_factor = method === :shoreline ? 1.0 : 2.0
    n_per = zeros(Float64, Nreal, n_R, n_z)
    for r in 1:Nreal, j in 1:n_z
        for i in 2:n_R-1
            df_dlnM        = (f_per[r, i+1, j] - f_per[r, i-1, j]) / (lnM[i+1] - lnM[i-1])
            n_per[r, i, j] = -ps_factor * rho_m / M_arr[i] * df_dlnM
        end
        n_per[r, 1,   j] = -ps_factor * rho_m / M_arr[1]   * (f_per[r, 2,   j] - f_per[r, 1,   j]) / (lnM[2]   - lnM[1])
        n_per[r, n_R, j] = -ps_factor * rho_m / M_arr[n_R] * (f_per[r, n_R, j] - f_per[r, n_R-1, j]) / (lnM[n_R] - lnM[n_R-1])
    end
    n_arr     = dropdims(mean(n_per, dims=1), dims=1)   # (n_R, n_z)
    n_std_arr = Nreal > 1 ?
        dropdims(std(n_per; dims=1, corrected=true), dims=1) :
        zeros(Float64, n_R, n_z)

    # N(>M, z) = ps_factor * rho_m / M * f(>M, z)
    # NgtM_per: (Nreal, n_R, n_z)
    NgtM_per = [ps_factor * rho_m / M_arr[i] * f_per[r, i, j]
                for r in 1:Nreal, i in 1:n_R, j in 1:n_z]
    NgtM_arr     = dropdims(mean(NgtM_per, dims=1), dims=1)
    NgtM_std_arr = Nreal > 1 ?
        dropdims(std(NgtM_per; dims=1, corrected=true), dims=1) :
        zeros(Float64, n_R, n_z)

    # nu: (n_R, n_z)
    nu_arr = [dc_arr[j] / sigma_arr[i] for i in 1:n_R, j in 1:n_z]

    if verbose_memory
        GC.gc()
        println("  [mem] final: $(round(Base.gc_live_bytes()/1024^2, digits=1)) MiB live, " *
                "$(round(Sys.maxrss()/1024^2, digits=1)) MiB peak RSS")
    end

    # Scalar z: squeeze z-dimension for backward compatibility.
    if scalar_z
        return (R=R_arr, M=M_arr,
                f=f_arr[:,1], n=n_arr[:,1], n_std=n_std_arr[:,1],
                NgtM=NgtM_arr[:,1], NgtM_std=NgtM_std_arr[:,1],
                sigma_M=sigma_arr, sigma_M_box=sigma_box_arr,
                sigma_M_measured=sigma_meas_arr,
                s3_mean=s3_mean_arr, s3_std=s3_std_arr,
                nu=nu_arr[:,1], A=A, dc=dc_arr[1],
                k_min=k_min_box, k_nyq=k_nyq)
    else
        return (R=R_arr, M=M_arr, z=z_arr,
                f=f_arr, n=n_arr, n_std=n_std_arr,
                NgtM=NgtM_arr, NgtM_std=NgtM_std_arr,
                sigma_M=sigma_arr, sigma_M_box=sigma_box_arr,
                sigma_M_measured=sigma_meas_arr,
                s3_mean=s3_mean_arr, s3_std=s3_std_arr,
                nu=nu_arr, A=A, dc=dc_arr,
                k_min=k_min_box, k_nyq=k_nyq)
    end
end

# A, k_min, k_nyq are the only fields that are always scalar (box/cosmology properties,
# not z-dependent); every other field of the result NamedTuple is an array (1-D for
# scalar z, 1-D or 2-D for vector z -- see the shared docstring). Scalars are stored as
# HDF5 attributes, everything else as datasets, so save/load round-trips without ambiguity.
const _FRMF_SCALAR_FIELDS = (:A, :k_min, :k_nyq)

"""
    save_frmf_result(dest, result::NamedTuple)

Write the full NamedTuple returned by `compute_exceedance`/`compute_shoreline` to HDF5,
one dataset per field (scalar fields as attributes). `dest` is either a file path
(creates/overwrites the file) or an already-open `HDF5.File`/`HDF5.Group` (e.g. from
`create_group`, to store several results side by side in one file).
"""
function save_frmf_result(dest::Union{File,Group}, result::NamedTuple)
    for k in keys(result)
        v = getfield(result, k)
        if k in _FRMF_SCALAR_FIELDS
            attributes(dest)[String(k)] = v
        else
            dest[String(k)] = v
        end
    end
end

save_frmf_result(path::String, result::NamedTuple) =
    h5open(io -> save_frmf_result(io, result), path, "w")

"""
    load_frmf_result(src) -> NamedTuple

Inverse of `save_frmf_result`. `src` is either a file path or an already-open
`HDF5.File`/`HDF5.Group`.
"""
function load_frmf_result(src::Union{File,Group})
    pairs = Pair{Symbol,Any}[Symbol(k) => read(src[k]) for k in keys(src)]
    append!(pairs, Symbol(k) => read(attributes(src)[k]) for k in keys(attributes(src)))
    return NamedTuple(pairs)
end

load_frmf_result(path::String) = h5open(load_frmf_result, path, "r")

end # module
