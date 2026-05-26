module MassFunction

using FFTW: plan_irfft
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
    compute_frmf(N, L, z, cosmo; n_R, seed, Nreal, show_progress, verbose_memory) -> NamedTuple

FRMF pipeline averaged over Nreal independent Gaussian realizations.

Grid: N³ cells, box side L (h⁻¹ Mpc). Fields stored as Float32; physics integrals Float64.

Smoothing radii: [3×cell_size, L/4] log-uniformly spaced (n_R points).
Seeds: seed, seed+1, …, seed+Nreal-1.

Set `show_progress=true` to print a progress bar over realizations.
Set `verbose_memory=true` to print live-GC and peak-RSS at pipeline stages.

Returns NamedTuple with fields:
  - `R`, `M`              smoothing radii [h⁻¹ Mpc] and halo masses [h⁻¹ M⊙]
  - `f`                   mean exceedance fraction f(>M, z) over Nreal realizations
  - `n`                   halo mass function dn/d ln M [h³ Mpc⁻³], central differences
  - `sigma_M`             σ_M (continuous integral, z=0)
  - `sigma_M_box`         σ_M integrating only box modes [k_min, k_Nyq]
  - `sigma_M_measured`    σ_M measured from smoothed field, averaged over realizations
  - `s3_mean`             mean reduced skewness S₃(R) = ⟨δ³⟩/⟨δ²⟩² averaged over Nreal
  - `s3_std`              sample std of S₃ across Nreal realizations (0 for Nreal=1)
  - `nu`                  ν = δ_c(z)/σ_M (continuous)
  - `A`, `dc`             normalization amplitude, δ_c(z)
  - `k_min`, `k_nyq`      IR and UV k-limits of this box
"""
function compute_frmf(N::Int, L::Float64, z::Float64, cosmo::CosmologyParams;
                      n_R::Int=30, seed::Int=42, Nreal::Int=1,
                      show_progress::Bool=false, verbose_memory::Bool=false)

    cell_size = L / N
    R_min = 3.0 * cell_size
    R_max = L / 4.0

    @assert R_min < R_max "Box too small or grid too coarse for any valid smoothing scale"

    R_arr = exp.(range(log(R_min), log(R_max), length=n_R))

    A         = normalize_amplitude(cosmo)
    dc        = delta_c(z, cosmo)
    k_min_box = 2π / L
    k_nyq     = π * N / L

    println("  Running FRMF: N=$N, L=$L h⁻¹Mpc, Nreal=$Nreal")

    # Generate the first realization to obtain k_mag, norm_factor, and buffer shapes.
    # Subsequent realizations reuse all buffers; only delta_hat is regenerated.
    delta_hat, norm_factor, k_mag = generate_field(N, L, A, cosmo; seed=seed)
    work_hat   = similar(delta_hat)
    delta_R    = Array{Float32}(undef, N, N, N)
    irfft_plan = plan_irfft(work_hat, N)

    if verbose_memory
        GC.gc()
        println("  [mem] after setup:       $(round(Base.gc_live_bytes()/1024^2, digits=1)) MiB live")
    end

    f_acc          = zeros(Float64, n_R)
    sigma_meas_acc = zeros(Float64, n_R)
    s3_acc         = zeros(Float64, n_R)
    s3_sq_acc      = zeros(Float64, n_R)

    for r in 1:Nreal
        if r > 1
            delta_hat, _, _ = generate_field(N, L, A, cosmo; seed=seed + r - 1)
        end

        for (i, R) in enumerate(R_arr)
            smooth_field_into!(delta_R, work_hat, delta_hat, k_mag, Float64(R), N, norm_factor, irfft_plan)
            f_acc[i]          += exceedance_fraction(delta_R, dc)
            sigma_meas_acc[i] += sqrt(sum(x -> Float64(x)^2, delta_R) / length(delta_R))
            s3 = measure_skewness(delta_R)
            s3_acc[i]    += s3
            s3_sq_acc[i] += s3^2
        end

        if show_progress
            filled = round(Int, r / Nreal * 30)
            print("\r  [" * "#"^filled * "-"^(30 - filled) * "] $r/$Nreal")
            flush(stdout)
        end
    end

    if show_progress
        println()
    end

    if verbose_memory
        GC.gc()
        println("  [mem] after Nreal loop:  $(round(Base.gc_live_bytes()/1024^2, digits=1)) MiB live, " *
                "$(round(Sys.maxrss()/1024^2, digits=1)) MiB peak RSS")
    end

    f_arr          = f_acc ./ Nreal
    sigma_meas_arr = sigma_meas_acc ./ Nreal
    s3_mean_arr    = s3_acc ./ Nreal
    s3_std_arr     = Nreal > 1 ?
        sqrt.(max.(0.0, (s3_sq_acc .- Nreal .* s3_mean_arr.^2) ./ (Nreal - 1))) :
        zeros(Float64, n_R)

    M_arr         = mass_from_R.(R_arr, Ref(cosmo))
    sigma_arr     = [sigma_R(R, A, cosmo) for R in R_arr]
    sigma_box_arr = [sigma_R_box(R, A, cosmo, k_min_box, k_nyq) for R in R_arr]
    nu_arr        = dc ./ sigma_arr

    # n(M) = -2 ρ̄_m/M × ∂f/∂ln M via central differences in ln M.
    # Factor of 2: cloud-in-cloud correction (Press-Schechter 1974) ensuring
    # ∫ n(M) M/ρ̄_m d ln M = 1, matching the √(2/π) prefactor in the analytical formula.
    lnM   = log.(M_arr)
    n_arr = Vector{Float64}(undef, n_R)
    rho_m = rho_bar_m(cosmo)
    for i in 2:n_R-1
        df_dlnM  = (f_arr[i+1] - f_arr[i-1]) / (lnM[i+1] - lnM[i-1])
        n_arr[i] = -2rho_m / M_arr[i] * df_dlnM
    end
    n_arr[1]   = -2rho_m / M_arr[1]   * (f_arr[2]    - f_arr[1])    / (lnM[2]    - lnM[1])
    n_arr[end] = -2rho_m / M_arr[end] * (f_arr[end]   - f_arr[end-1]) / (lnM[end]   - lnM[end-1])

    if verbose_memory
        GC.gc()
        println("  [mem] final:             $(round(Base.gc_live_bytes()/1024^2, digits=1)) MiB live, " *
                "$(round(Sys.maxrss()/1024^2, digits=1)) MiB peak RSS")
    end

    return (R=R_arr, M=M_arr, f=f_arr, n=n_arr,
            sigma_M=sigma_arr, sigma_M_box=sigma_box_arr,
            sigma_M_measured=sigma_meas_arr,
            s3_mean=s3_mean_arr, s3_std=s3_std_arr,
            nu=nu_arr, A=A, dc=dc,
            k_min=k_min_box, k_nyq=k_nyq)
end

end # module
