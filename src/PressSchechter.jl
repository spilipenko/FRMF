module PressSchechter

using SpecialFunctions: erfc
using ..Cosmology: CosmologyParams, rho_bar_m
using ..PowerSpectrum: sigma_R, sigma_R_deriv_lnM, sigma_R_box
using ..GrowthFactor: delta_c

export ps_hmf, ps_exceedance, ps_hmf_box, ps_exceedance_box

"""
    ps_hmf(M, z, A, cosmo) -> Float64

Press-Schechter halo mass function dn/d ln M at mass M (h⁻¹ M⊙) and redshift z.
Returns number density in h³ Mpc⁻³.

  n(M,z) = √(2/π) · (ρ̄_m/M) · |d ln σ_M / d ln M| · ν · exp(-ν²/2)

σ_M is the z=0 variance; redshift dependence enters via δ_c(z) = Δ_c/D(z).
The prefactor √(2/π) = 2/√(2π) includes the cloud-in-cloud factor of 2.
"""
function ps_hmf(M::Float64, z::Float64, A::Float64, cosmo::CosmologyParams)
    rho_m = rho_bar_m(cosmo)
    R = (3M / (4π * rho_m))^(1/3)
    sigma_M = sigma_R(R, A, cosmo)
    dc = delta_c(z, cosmo)
    nu = dc / sigma_M
    dlnsig_dlnM = sigma_R_deriv_lnM(R, A, cosmo)
    return sqrt(2/π) * (rho_m / M) * abs(dlnsig_dlnM) * nu * exp(-nu^2 / 2)
end

"""
    ps_exceedance(M, z, A, cosmo) -> Float64

Analytical PS exceedance fraction f(>M, z) = (1/2) erfc(ν/√2),
where ν = δ_c(z) / σ_M(z=0).
"""
function ps_exceedance(M::Float64, z::Float64, A::Float64, cosmo::CosmologyParams)
    rho_m = rho_bar_m(cosmo)
    R = (3M / (4π * rho_m))^(1/3)
    sigma_M = sigma_R(R, A, cosmo)
    dc = delta_c(z, cosmo)
    nu = dc / sigma_M
    return 0.5 * erfc(nu / sqrt(2))
end

"""
    ps_hmf_box(M, z, A, cosmo, k_min, k_max) -> Float64

Press-Schechter n(M,z) using only modes in [k_min, k_max].
For comparison against FRMF on a finite box (k_min=2π/L, k_max=πN/L).
"""
function ps_hmf_box(M::Float64, z::Float64, A::Float64, cosmo::CosmologyParams,
                    k_min::Float64, k_max::Float64)
    rho_m = rho_bar_m(cosmo)
    R = (3M / (4π * rho_m))^(1/3)
    sigma_M = sigma_R_box(R, A, cosmo, k_min, k_max)
    dc = delta_c(z, cosmo)
    nu = dc / sigma_M
    eps = 1e-3
    Rp = R * exp(eps); Rm = R * exp(-eps)
    dlnsig_dlnR = (log(sigma_R_box(Rp, A, cosmo, k_min, k_max)) -
                   log(sigma_R_box(Rm, A, cosmo, k_min, k_max))) / (2eps)
    dlnsig_dlnM = dlnsig_dlnR / 3.0
    return sqrt(2/π) * (rho_m / M) * abs(dlnsig_dlnM) * nu * exp(-nu^2 / 2)
end

"""
    ps_exceedance_box(M, z, A, cosmo, k_min, k_max) -> Float64

Press-Schechter exceedance f(>M) using only modes in [k_min, k_max].
For comparison against FRMF on a finite box (k_min=2π/L, k_max=πN/L).
"""
function ps_exceedance_box(M::Float64, z::Float64, A::Float64, cosmo::CosmologyParams,
                           k_min::Float64, k_max::Float64)
    rho_m = rho_bar_m(cosmo)
    R = (3M / (4π * rho_m))^(1/3)
    sigma_M = sigma_R_box(R, A, cosmo, k_min, k_max)
    dc = delta_c(z, cosmo)
    nu = dc / sigma_M
    return 0.5 * erfc(nu / sqrt(2))
end

end # module
