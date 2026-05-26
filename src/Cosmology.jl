module Cosmology

export CosmologyParams, planck2015, rho_bar_m, hubble_E

"""
Cosmological parameters struct. All distances in h⁻¹ Mpc, masses in h⁻¹ M⊙.
"""
struct CosmologyParams
    Omega_m::Float64    # matter density parameter
    Omega_b::Float64    # baryon fraction
    h::Float64          # dimensionless Hubble constant
    n_s::Float64        # primordial spectral index
    sigma8::Float64     # RMS linear fluctuation at 8 h⁻¹ Mpc
    Delta_c::Float64    # spherical collapse threshold (EdS value)
end

"""
    planck2015() -> CosmologyParams

Return Planck 2015 parameters consistent with Baldi et al. 2024.
"""
function planck2015()
    CosmologyParams(
        0.3175,   # Omega_m
        0.049,    # Omega_b
        0.6711,   # h
        0.9624,   # n_s
        0.834,    # sigma8
        1.686,    # Delta_c
    )
end

"""
    rho_bar_m(cosmo) -> Float64

Mean comoving matter density in units of h² M⊙ Mpc⁻³.
Numerically: ρ̄_m = 2.775e11 * Omega_m * h² [M⊙ h² / Mpc³]
In simulation units (h⁻¹ Mpc, h⁻¹ M⊙): ρ̄_m = 2.775e11 * Omega_m [h² M⊙ / Mpc³]
"""
function rho_bar_m(cosmo::CosmologyParams)
    # 2.775e11 Omega_m h² [M⊙/Mpc³] = 2.775e11 Omega_m [h² M⊙/Mpc³]
    # In h-units (h⁻¹ Mpc, h⁻¹ M⊙): rho = 2.775e11 * Omega_m
    return 2.775e11 * cosmo.Omega_m
end

"""
    hubble_E(a, cosmo) -> Float64

Dimensionless Hubble function E(a) = H(a)/H₀ for flat ΛCDM.
"""
function hubble_E(a::Float64, cosmo::CosmologyParams)
    Omega_L = 1.0 - cosmo.Omega_m
    return sqrt(cosmo.Omega_m / a^3 + Omega_L)
end

end # module
