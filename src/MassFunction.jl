module MassFunction

using FFTW: plan_irfft, set_num_threads, MEASURE
using LinearAlgebra: mul!
using ProgressMeter: Progress, next!
using Random: MersenneTwister, randn!
using Statistics: mean, std
using ..Cosmology: CosmologyParams, rho_bar_m
using ..PowerSpectrum: normalize_amplitude, sigma_R, sigma_R_box
using ..GrowthFactor: delta_c, growth_factor
using ..GridField: make_k_grid, make_k_grids, generate_field, smooth_field_into!,
                   exceedance_fraction, measure_skewness, measure_rms,
                   shore_update!, shore_update_barrier!, st_barrier,
                   apply_tophat_window!, compute_delta_ell!

export mass_from_R, R_from_mass, compute_frmf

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
    compute_frmf(N, L, z, cosmo; n_R, seed, Nreal, generator,
                 paired, fftw_threads, to_device, show_progress, verbose_memory) -> NamedTuple

FRMF pipeline averaged over Nreal independent realizations (or pairs).

Grid: N³ cells, box side L (h⁻¹ Mpc). Fields stored as Float32; physics integrals Float64.
Smoothing radii: [3×cell_size, L/4] log-uniformly spaced (n_R points).
Seeds: seed, seed+1, …, seed+Nreal-1.

**Redshift**

`z` may be a scalar `Float64` or an `AbstractVector` of redshifts.  When a vector is
given the expensive field generation and top-hat smoothing are performed only once; only
the cheap exceedance-fraction threshold `δ_c(z)` is evaluated per redshift.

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
  before the smoothing loop.  Default `identity` (CPU).  Pass `CuArray` (after `using CUDA`)
  for NVIDIA, or `ROCArray` (after `using AMDGPU`) for AMD.  Field generation always runs on
  CPU; only the smoothing loop (top-hat multiply + irfft + reductions) runs on GPU.
- `shoreline`: exceedance method.  `true` (default): Method B — first-upcrossing shoreline
  (BCEK excursion-set); processes R from large to small; each cell claimed at most once;
  `n` and `N(>M)` have no PS factor of 2.  `false`: Method A — simple exceedance fraction ×2
  (Press-Schechter prescription; exact for Gaussian ICs, approximate for PNG).
- `barrier`: collapse threshold model, only used when `shoreline=true` (silently ignored for
  Method A).  `:constant` (default): fixed δ_c(z).  `:ST`: Sheth-Tormen moving barrier
  B_ST(σ_R²)/D(z) — spatially uniform, scale-dependent (Method D-ST).
  `(:diffusing, D_B)`: per-cell random-walk barrier with diffusion coefficient D_B (default
  0.41) — Method D-diff; adds ~N³ randn per R step on CPU.
  `:deformation`: per-cell ellipsoidal collapse threshold from the local deformation tensor
  eigenvalues (Sandvik et al. 2006 / Maggiore & Riotto 2010) — Method E; adds 6 irffts per
  R step; GPU path is bypassed (all tensor computation on CPU). Expected to approximate SMT
  for Gaussian ICs without free parameters.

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
function compute_frmf(N::Int, L::Float64, z, cosmo::CosmologyParams;
                      n_R::Int=30, seed::Int=42, Nreal::Int=1,
                      generator=generate_field,
                      paired::Bool=false,
                      fftw_threads::Int=1,
                      to_device=identity,
                      shoreline::Bool=true,
                      barrier=:constant,
                      show_progress::Bool=false,
                      verbose_memory::Bool=false)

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
    mode_str = paired ? "paired" : "unpaired"
    z_str    = scalar_z ? "z=$(z_arr[1])" : "$(n_z) redshifts"
    gpu_str  = to_device === identity ? "cpu" : "gpu"
    barrier_str = !shoreline ? "" :
                  barrier === :constant   ? "/constant" :
                  barrier === :ST         ? "/ST" :
                  barrier isa Tuple       ? "/diffusing(D_B=$(barrier[2]))" : "/unknown"
    meth_str = (shoreline ? "shoreline" : "exceedance") * barrier_str
    println("  Running FRMF: N=$N, L=$L h⁻¹Mpc, Nreal=$Nreal ($mode_str), $z_str, method=$meth_str, jl_threads=$(Threads.nthreads()), fftw=$fftw_threads, device=$gpu_str")

    M_arr         = mass_from_R.(R_arr, Ref(cosmo))
    sigma_arr     = [sigma_R(R, A, cosmo) for R in R_arr]
    sigma_box_arr = [sigma_R_box(R, A, cosmo, k_min_box, k_nyq) for R in R_arr]

    # k_mag is identical for every realization; upload to device once and share.
    k_cpu, _ = make_k_grid(N, L)
    k_dev    = to_device(k_cpu)

    # Method E: deformation tensor arrays allocated once per compute_frmf call.
    # k-component grids and six psi scratch arrays are reused across all realizations
    # and R steps. GPU path is not used for Method E (tensor computation is CPU-only).
    use_deformation = barrier === :deformation
    if use_deformation
        _, kx_3d, ky_3d, kz_3d = make_k_grids(N, L)
        k_sq_3d   = k_cpu .^ 2f0          # (N÷2+1, N, N) Float32
        psi_xx    = Array{Float32}(undef, N, N, N)
        psi_yy    = Array{Float32}(undef, N, N, N)
        psi_zz    = Array{Float32}(undef, N, N, N)
        psi_xy    = Array{Float32}(undef, N, N, N)
        psi_xz    = Array{Float32}(undef, N, N, N)
        psi_yz    = Array{Float32}(undef, N, N, N)
        psi_hat   = Array{ComplexF32}(undef, N÷2+1, N, N)
        dell_arr  = Array{Float32}(undef, N, N, N)
        tensor_plan = plan_irfft(psi_hat, N; flags=MEASURE)
    end

    # Per-realization storage. f_per is 3-D: (Nreal, n_R, n_z).
    # sigma_meas and s3 are z-independent: (Nreal, n_R).
    f_per          = zeros(Float64, Nreal, n_R, n_z)
    sigma_meas_per = zeros(Float64, Nreal, n_R)
    s3_per         = zeros(Float64, Nreal, n_R)

    prog = show_progress ? Progress(Nreal; desc="  Realizations: ", barlen=30) : nothing

    function run_realization(r)
        # Generator always runs on CPU; upload to device (identity = no-op on CPU).
        dh_cpu, norm, _ = generator(N, L, A, cosmo; seed = seed + r - 1)
        dh = to_device(dh_cpu)

        work_hat   = similar(dh)
        delta_R    = similar(dh, Float32, N, N, N)
        irfft_plan = _make_irfft_plan(work_hat, N)

        if shoreline
            # Methods B / D-ST / D-diff: first-upcrossing shoreline, large R to small R.
            # Barrier variants (only differ in how `threshold` is determined per step):
            #   :constant  — fixed dc_arr[j] (Method B)
            #   :ST        — Sheth-Tormen scalar B_ST(σ_R²)/D(z) (Method D-ST)
            #   (:diffusing, D_B) — per-cell random-walk barrier (Method D-diff)
            # GPU: irfft on GPU; delta_R downloaded to CPU once per R for shore step.
            # D-diff barrier always on CPU; barrier_rng seeded from r so paired fields
            # sharing the same r also share the same barrier trajectory.
            use_diffusing = barrier isa Tuple && barrier[1] === :diffusing
            D_B = use_diffusing ? Float64(barrier[2]) : 0.0
            barrier_rng   = use_diffusing ? MersenneTwister(seed + r - 1 + 100_000) : nothing
            barrier_arr   = use_diffusing ? fill(Float32(1.686), N, N, N) : nothing
            noise_buf     = use_diffusing ? Array{Float32}(undef, N, N, N) : nothing

            function _shore_loop(field)
                shores = [zeros(Bool, N, N, N) for _ in 1:n_z]
                fout   = zeros(Float64, n_R, n_z)
                σ_out  = zeros(Float64, n_R)
                s3_out = zeros(Float64, n_R)
                cumul  = zeros(Int, n_z)
                ntot   = N^3
                # Reset diffusing barrier to delta_c at start of each field pass.
                use_diffusing && fill!(barrier_arr, Float32(1.686))
                # For deformation barrier, always use the CPU delta_R (tensor computation is CPU-only).
                field_cpu = field isa Array{ComplexF32,3} ? field : Array(field)
                for i in n_R:-1:1
                    smooth_field_into!(delta_R, work_hat, field, k_dev, R_arr[i], N, norm, irfft_plan)
                    σ_out[i]  = measure_rms(delta_R)
                    s3_out[i] = measure_skewness(delta_R)
                    dR_cpu = delta_R isa Array{Float32,3} ? delta_R : Array(delta_R)
                    if use_deformation
                        # --- Method E: deformation tensor threshold ---
                        # Restore δ̂_R(k) into work_hat (smooth_field_into! consumed it).
                        apply_tophat_window!(work_hat, field_cpu, k_cpu, R_arr[i])
                        # Compute the six deformation tensor components in real space.
                        # Ψ_αβ(x) = IFFT[(kα kβ / k²) δ̂_R(k)] * norm_factor
                        for (psi_out, ka, kb) in (
                                (psi_xx, kx_3d, kx_3d),
                                (psi_yy, ky_3d, ky_3d),
                                (psi_zz, kz_3d, kz_3d),
                                (psi_xy, kx_3d, ky_3d),
                                (psi_xz, kx_3d, kz_3d),
                                (psi_yz, ky_3d, kz_3d))
                            @inbounds Threads.@threads :static for ii in eachindex(psi_hat)
                                k2 = k_sq_3d[ii]
                                psi_hat[ii] = k2 > 0f0 ? (ka[ii] * kb[ii] / k2) * work_hat[ii] :
                                              zero(ComplexF32)
                            end
                            mul!(psi_out, tensor_plan, psi_hat)
                            psi_out .*= norm
                        end
                        compute_delta_ell!(dell_arr, psi_xx, psi_yy, psi_zz,
                                           psi_xy, psi_xz, psi_yz)
                        for j in 1:n_z
                            Dz_inv = Float32(1.0 / growth_factor(z_arr[j], cosmo))
                            cumul[j]   += shore_update_barrier!(shores[j], dR_cpu, dell_arr, Dz_inv)
                            fout[i, j]  = cumul[j] / ntot
                        end
                    elseif use_diffusing
                        # Advance barrier: B[x] += sqrt(2 D_B Δs) * N(0,1) per cell.
                        # Δs > 0 because R decreases → σ increases as i decreases.
                        Δs = i > 1 ? sigma_arr[i-1]^2 - sigma_arr[i]^2 : 0.0
                        if Δs > 0.0
                            randn!(barrier_rng, noise_buf)
                            coeff = Float32(sqrt(2.0 * D_B * Δs))
                            @inbounds for k in eachindex(barrier_arr)
                                barrier_arr[k] += coeff * noise_buf[k]
                            end
                        end
                        for j in 1:n_z
                            Dz_inv = Float32(1.0 / growth_factor(z_arr[j], cosmo))
                            cumul[j]  += shore_update_barrier!(shores[j], dR_cpu, barrier_arr, Dz_inv)
                            fout[i, j] = cumul[j] / ntot
                        end
                    else
                        for j in 1:n_z
                            thr = barrier === :ST ?
                                Float32(st_barrier(sigma_arr[i]^2) / growth_factor(z_arr[j], cosmo)) :
                                Float32(dc_arr[j])
                            cumul[j]   += shore_update!(shores[j], dR_cpu, thr)
                            fout[i, j]  = cumul[j] / ntot
                        end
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
            # Method A: simple exceedance fraction (ps_factor=2 applied at output stage).
            if paired
                f_p  = zeros(Float64, n_R, n_z)
                s3_p = zeros(Float64, n_R)
                σ_p  = zeros(Float64, n_R)
                for (i, R) in enumerate(R_arr)
                    smooth_field_into!(delta_R, work_hat, dh, k_dev, Float64(R), N, norm, irfft_plan)
                    s3_p[i] = measure_skewness(delta_R)
                    σ_p[i]  = measure_rms(delta_R)
                    for j in 1:n_z
                        f_p[i, j] = exceedance_fraction(delta_R, dc_arr[j])
                    end
                end
                dh = nothing
                dh_cpu2, _, _ = generator(N, L, A, cosmo; seed = seed + r - 1, anti = true)
                dh = to_device(dh_cpu2)
                for (i, R) in enumerate(R_arr)
                    smooth_field_into!(delta_R, work_hat, dh, k_dev, Float64(R), N, norm, irfft_plan)
                    s3_m = measure_skewness(delta_R)
                    for j in 1:n_z
                        f_per[r, i, j] = (f_p[i, j] + exceedance_fraction(delta_R, dc_arr[j])) / 2
                    end
                    sigma_meas_per[r, i] = σ_p[i]       # σ is even under δ → −δ
                    s3_per[r, i]         = (s3_p[i] + s3_m) / 2
                end
            else
                for (i, R) in enumerate(R_arr)
                    smooth_field_into!(delta_R, work_hat, dh, k_dev, Float64(R), N, norm, irfft_plan)
                    for j in 1:n_z
                        f_per[r, i, j] = exceedance_fraction(delta_R, dc_arr[j])
                    end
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
    # ps_factor=1 for shoreline (Method B: no cloud-in-cloud correction needed);
    # ps_factor=2 for exceedance (Method A: PS factor of 2).
    lnM       = log.(M_arr)
    rho_m     = rho_bar_m(cosmo)
    ps_factor = shoreline ? 1.0 : 2.0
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

end # module
