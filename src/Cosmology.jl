module Cosmology

export CosmologyParams, planck2015, rho_bar_m, hubble_E, AbstractPkTable, with_pk_table

"""
    AbstractPkTable

Supertype for a tabulated linear power spectrum attached to a `CosmologyParams`.
The concrete type (`PowerSpectrum.PkTable`) and all its logic live in `PowerSpectrum.jl`;
only this declaration is here, so that `CosmologyParams` can hold one without `Cosmology`
depending on `PowerSpectrum` (the include order is Cosmology first).
"""
abstract type AbstractPkTable end

"""
Cosmological parameters struct. All distances in h⁻¹ Mpc, masses in h⁻¹ M⊙.

`pk_table` selects where the linear power spectrum comes from:
  `nothing` (default) -- the analytic BBKS transfer function, as before;
  a `PkTable`        -- an interpolated tabulated P(k) (see `load_pk_table`).
Everything downstream (`sigma_R`, `normalize_amplitude`, field generation, `poisson_kernel`)
reads the spectrum through `power_spectrum_unnorm`/`transfer_function`, so attaching a table
here switches the whole pipeline over with no other changes. The table's absolute
normalization is irrelevant: `normalize_amplitude` rescales to σ₈ regardless, so only its
shape matters (which is also why a z=99 table can be used for a z=0 spectrum -- linear
growth is scale-independent).
"""
struct CosmologyParams
    Omega_m::Float64    # matter density parameter
    Omega_b::Float64    # baryon fraction
    h::Float64          # dimensionless Hubble constant
    n_s::Float64        # primordial spectral index
    sigma8::Float64     # RMS linear fluctuation at 8 h⁻¹ Mpc
    Delta_c::Float64    # spherical collapse threshold (EdS value)
    pk_table::Union{Nothing,AbstractPkTable}
end

# Keep the 6-argument positional form working everywhere it is already used.
CosmologyParams(Om, Ob, h, ns, s8, Dc) = CosmologyParams(Om, Ob, h, ns, s8, Dc, nothing)

"""
    with_pk_table(cosmo, table) -> CosmologyParams

Copy of `cosmo` with a tabulated power spectrum attached (or `nothing` to go back to BBKS).
"""
with_pk_table(cosmo::CosmologyParams, table) = CosmologyParams(
    cosmo.Omega_m, cosmo.Omega_b, cosmo.h, cosmo.n_s, cosmo.sigma8, cosmo.Delta_c, table)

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
