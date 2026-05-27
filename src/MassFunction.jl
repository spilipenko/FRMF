module MassFunction

using FFTW: plan_irfft
using ProgressMeter: Progress, next!
using Statistics: mean, std
using ..Cosmology: CosmologyParams, rho_bar_m
using ..PowerSpectrum: normalize_amplitude, sigma_R, sigma_R_box
using ..GrowthFactor: delta_c
using ..GridField: generate_field, smooth_field_into!, exceedance_fraction, measure_skewness

export mass_from_R, R_from_mass, compute_frmf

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
    compute_frmf(N, L, z, cosmo; n_R, seed, Nreal, generator, anti_generator,
                 paired, nthreads, show_progress, verbose_memory) -> NamedTuple

FRMF pipeline averaged over Nreal independent realizations (or pairs).

Grid: N³ cells, box side L (h⁻¹ Mpc). Fields stored as Float32; physics integrals Float64.
Smoothing radii: [3×cell_size, L/4] log-uniformly spaced (n_R points).
Seeds: seed, seed+1, …, seed+Nreal-1.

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

**Other options**

`nthreads=1` runs serially. `nthreads>1` parallelises realizations over Julia threads
(set JULIA_NUM_THREADS before starting Julia; each thread allocates its own field buffers).

Returns NamedTuple with fields:
  - `R`, `M`              smoothing radii [h⁻¹ Mpc] and halo masses [h⁻¹ M⊙]
  - `f`                   mean exceedance fraction f(>M, z) over Nreal realizations/pairs
  - `n`                   halo mass function dn/d ln M [h³ Mpc⁻³], central differences
  - `n_std`               sample std of n across realizations (0 for Nreal=1); divide by √Nreal for error on the mean
  - `sigma_M`             σ_M (continuous integral, z=0)
  - `sigma_M_box`         σ_M integrating only box modes [k_min, k_Nyq]
  - `sigma_M_measured`    σ_M measured from smoothed field, averaged over realizations
  - `s3_mean`             mean reduced skewness S₃(R) = ⟨δ³⟩/⟨δ²⟩²; pair-averaged when paired=true
  - `s3_std`              sample std of S₃ across Nreal realizations/pairs (0 for Nreal=1)
  - `nu`                  ν = δ_c(z)/σ_M (continuous)
  - `A`, `dc`             normalization amplitude, δ_c(z)
  - `k_min`, `k_nyq`      IR and UV k-limits of this box
"""
function compute_frmf(N::Int, L::Float64, z::Float64, cosmo::CosmologyParams;
                      n_R::Int=30, seed::Int=42, Nreal::Int=1,
                      generator=generate_field,
                      paired::Bool=false,
                      nthreads::Int=1,
                      show_progress::Bool=false,
                      verbose_memory::Bool=false)

    cell_size = L / N
    R_min = 3.0 * cell_size
    R_max = L / 4.0
    @assert R_min < R_max "Box too small or grid too coarse for any valid smoothing scale"

    R_arr = exp.(range(log(R_min), log(R_max), length=n_R))

    A         = normalize_amplitude(cosmo)
    dc        = delta_c(z, cosmo)
    k_min_box = 2π / L
    k_nyq     = π * N / L

    parallel = nthreads > 1
    nactive  = parallel ? Threads.nthreads() : 1
    mode_str = paired ? "paired" : "unpaired"
    println("  Running FRMF: N=$N, L=$L h⁻¹Mpc, Nreal=$Nreal ($mode_str), threads=$nactive")

    M_arr         = mass_from_R.(R_arr, Ref(cosmo))
    sigma_arr     = [sigma_R(R, A, cosmo) for R in R_arr]
    sigma_box_arr = [sigma_R_box(R, A, cosmo, k_min_box, k_nyq) for R in R_arr]
    nu_arr        = dc ./ sigma_arr

    # Per-realization (or per-pair) storage; rows = realizations, cols = smoothing scales.
    f_per          = zeros(Float64, Nreal, n_R)
    sigma_meas_per = zeros(Float64, Nreal, n_R)
    s3_per         = zeros(Float64, Nreal, n_R)

    prog = show_progress ? Progress(Nreal; desc="  Realizations: ", barlen=30) : nothing

    function run_realization(r)
        dh_plus, norm, km = generator(N, L, A, cosmo; seed = seed + r - 1)

        work_hat   = similar(dh_plus)
        delta_R    = Array{Float32}(undef, N, N, N)
        irfft_plan = plan_irfft(work_hat, N)

        if paired
            dh_minus, _, _ = generator(N, L, A, cosmo; seed = seed + r - 1, anti = true)

            for (i, R) in enumerate(R_arr)
                smooth_field_into!(delta_R, work_hat, dh_plus, km, Float64(R), N, norm, irfft_plan)
                f_p  = exceedance_fraction(delta_R, dc)
                s3_p = measure_skewness(delta_R)
                σ_p  = sqrt(sum(x -> Float64(x)^2, delta_R) / length(delta_R))

                smooth_field_into!(delta_R, work_hat, dh_minus, km, Float64(R), N, norm, irfft_plan)
                f_m  = exceedance_fraction(delta_R, dc)
                s3_m = measure_skewness(delta_R)

                f_per[r, i]          = (f_p + f_m) / 2
                sigma_meas_per[r, i] = σ_p          # σ is even under δ → −δ
                s3_per[r, i]         = (s3_p + s3_m) / 2
            end
        else
            for (i, R) in enumerate(R_arr)
                smooth_field_into!(delta_R, work_hat, dh_plus, km, Float64(R), N, norm, irfft_plan)
                f_per[r, i]          = exceedance_fraction(delta_R, dc)
                sigma_meas_per[r, i] = sqrt(sum(x -> Float64(x)^2, delta_R) / length(delta_R))
                s3_per[r, i]         = measure_skewness(delta_R)
            end
        end

        show_progress && next!(prog)
    end

    if parallel
        Threads.@threads for r in 1:Nreal
            run_realization(r)
        end
    else
        for r in 1:Nreal
            run_realization(r)
        end
    end

    f_arr          = vec(mean(f_per,          dims=1))
    sigma_meas_arr = vec(mean(sigma_meas_per, dims=1))
    s3_mean_arr    = vec(mean(s3_per,         dims=1))
    s3_std_arr     = Nreal > 1 ?
        vec(std(s3_per; dims=1, corrected=true)) :
        zeros(Float64, n_R)

    # n(M) = -2 ρ̄_m/M × ∂f/∂ln M via central differences in ln M, per realization.
    # Finite differences commute with averaging, so mean(n_per) == n from mean(f).
    lnM   = log.(M_arr)
    rho_m = rho_bar_m(cosmo)
    n_per = zeros(Float64, Nreal, n_R)
    for r in 1:Nreal
        for i in 2:n_R-1
            df_dlnM      = (f_per[r, i+1] - f_per[r, i-1]) / (lnM[i+1] - lnM[i-1])
            n_per[r, i]  = -2rho_m / M_arr[i] * df_dlnM
        end
        n_per[r, 1]   = -2rho_m / M_arr[1]   * (f_per[r, 2]     - f_per[r, 1])     / (lnM[2]     - lnM[1])
        n_per[r, n_R] = -2rho_m / M_arr[n_R] * (f_per[r, n_R]   - f_per[r, n_R-1]) / (lnM[n_R]   - lnM[n_R-1])
    end
    n_arr     = vec(mean(n_per, dims=1))
    n_std_arr = Nreal > 1 ?
        vec(std(n_per; dims=1, corrected=true)) :
        zeros(Float64, n_R)

    if verbose_memory
        GC.gc()
        println("  [mem] final: $(round(Base.gc_live_bytes()/1024^2, digits=1)) MiB live, " *
                "$(round(Sys.maxrss()/1024^2, digits=1)) MiB peak RSS")
    end

    return (R=R_arr, M=M_arr, f=f_arr, n=n_arr, n_std=n_std_arr,
            sigma_M=sigma_arr, sigma_M_box=sigma_box_arr,
            sigma_M_measured=sigma_meas_arr,
            s3_mean=s3_mean_arr, s3_std=s3_std_arr,
            nu=nu_arr, A=A, dc=dc,
            k_min=k_min_box, k_nyq=k_nyq)
end

end # module
