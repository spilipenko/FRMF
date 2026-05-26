module GrowthFactor

using QuadGK
using ..Cosmology: CosmologyParams, hubble_E

export growth_factor, delta_c

"""
    growth_factor(z, cosmo) -> Float64

Linear growth factor D(z), normalized to D(z=0) = 1.
Uses the Heath (1977) integral in the numerically stable form from FRMF_project.md §3.1:

  D(a) = √(Ω_Λ a³ + Ω_m) · a^{-3/2} · ∫₀ᵃ a'^{3/2} / (Ω_Λ a'³ + Ω_m)^{3/2} da'

The integrand goes as a'^{3/2}/Ω_m^{3/2} → 0 at a'=0 (no cusp).
"""
function growth_factor(z::Float64, cosmo::CosmologyParams)
    a = 1.0 / (1.0 + z)
    Omega_L = 1.0 - cosmo.Omega_m

    function D_unnorm(a_val::Float64)
        integrand(ap) = ap^1.5 / (Omega_L * ap^3 + cosmo.Omega_m)^1.5
        val, _ = quadgk(integrand, 0.0, a_val; rtol=1e-8)
        prefactor = sqrt(Omega_L * a_val^3 + cosmo.Omega_m) / a_val^1.5
        return prefactor * val
    end

    D0 = D_unnorm(1.0)
    return D_unnorm(a) / D0
end

"""
    delta_c(z, cosmo) -> Float64

Linearly-extrapolated spherical collapse threshold at redshift z:
  δ_c(z) = Δ_c / D(z)
where Δ_c = 1.686 (EdS value) and D(z) is normalized to 1 at z=0.
"""
function delta_c(z::Float64, cosmo::CosmologyParams)
    return cosmo.Delta_c / growth_factor(z, cosmo)
end

end # module
