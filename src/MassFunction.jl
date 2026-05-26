module MassFunction

using FFTW: plan_irfft
using ..Cosmology: CosmologyParams, rho_bar_m
using ..PowerSpectrum: normalize_amplitude, sigma_R, sigma_R_box
using ..GrowthFactor: delta_c
using ..GridField: generate_field, smooth_field_into!, exceedance_fraction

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
    compute_frmf(N, L, z, cosmo; n_R=30, seed=42, verbose_memory=false) -> NamedTuple

Full Phase 1 FRMF pipeline for a single realization.

Grid: N³ cells, box side L (h⁻¹ Mpc). Field stored as Float32 throughout to
halve memory usage. All physics integrals (σ_R, δ_c, …) remain Float64.

Smoothing radii span [R_min, R_max] log-uniformly, where:
  R_min = 3 × cell_size  (3 cells — minimum for adequate filter sampling)
  R_max = L/4            (Pen 1997 upper limit for accurate σ_R on the grid)

Set `verbose_memory=true` to print live-GC and peak-RSS at each pipeline stage.

Returns NamedTuple with fields:
  - `R`:               smoothing radii [h⁻¹ Mpc]
  - `M`:               halo masses [h⁻¹ M⊙]
  - `f`:               exceedance fractions f(>M, z)
  - `n`:               halo mass function dn/d ln M [h³ Mpc⁻³], central finite differences
  - `sigma_M`:         σ_M (continuous integral, z=0)
  - `sigma_M_box`:     σ_M integrating only modes in box [k_min, k_Nyq]
  - `sigma_M_measured`: σ_M measured directly from the smoothed field
  - `nu`:              ν = δ_c(z)/σ_M (continuous)
  - `A`:               normalization amplitude
  - `dc`:              δ_c(z)
  - `k_min`, `k_nyq`:  IR and UV k-limits of this box
"""
function compute_frmf(N::Int, L::Float64, z::Float64, cosmo::CosmologyParams;
                      n_R::Int=30, seed::Int=42, verbose_memory::Bool=false)

    cell_size = L / N
    R_min = 3.0 * cell_size
    R_max = L / 4.0

    @assert R_min < R_max "Box too small or grid too coarse for any valid smoothing scale"

    R_arr = exp.(range(log(R_min), log(R_max), length=n_R))

    A         = normalize_amplitude(cosmo)
    dc        = delta_c(z, cosmo)
    k_min_box = 2π / L
    k_nyq     = π * N / L

    println("  Generating Gaussian field (N=$N, L=$L h⁻¹Mpc, seed=$seed)...")
    # generate_field also returns k_mag to avoid a redundant make_k_grid call
    delta_hat, norm_factor, k_mag = generate_field(N, L, A, cosmo; seed=seed)
    if verbose_memory
        GC.gc()
        println("  [mem] after field gen:   $(round(Base.gc_live_bytes()/1024^2, digits=1)) MiB live")
    end

    # Pre-allocate buffers reused across all smoothing radii.
    # smooth_field_into! uses mul!(delta_R, plan, work_hat) for an allocation-free IFFT.
    work_hat   = similar(delta_hat)               # ComplexF32 scratch for windowed Fourier field
    delta_R    = Array{Float32}(undef, N, N, N)   # real-space smoothed field
    irfft_plan = plan_irfft(work_hat, N)
    if verbose_memory
        GC.gc()
        println("  [mem] after buf alloc:   $(round(Base.gc_live_bytes()/1024^2, digits=1)) MiB live")
    end

    f_arr          = Vector{Float64}(undef, n_R)
    sigma_meas_arr = Vector{Float64}(undef, n_R)
    println("  Smoothing over $n_R radii [$(round(R_min,digits=2)), $(round(R_max,digits=2))] h⁻¹Mpc...")
    for (i, R) in enumerate(R_arr)
        smooth_field_into!(delta_R, work_hat, delta_hat, k_mag, Float64(R), N, norm_factor, irfft_plan)
        f_arr[i]          = exceedance_fraction(delta_R, dc)
        # Accumulate sum-of-squares in Float64 to avoid Float32 precision loss
        sigma_meas_arr[i] = sqrt(sum(x -> Float64(x)^2, delta_R) / length(delta_R))
    end
    if verbose_memory
        GC.gc()
        println("  [mem] after smooth loop: $(round(Base.gc_live_bytes()/1024^2, digits=1)) MiB live, " *
                "$(round(Sys.maxrss()/1024^2, digits=1)) MiB peak RSS")
    end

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
            nu=nu_arr, A=A, dc=dc,
            k_min=k_min_box, k_nyq=k_nyq)
end

end # module
