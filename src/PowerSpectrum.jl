module PowerSpectrum

using QuadGK
using Printf: @printf
using ..Cosmology: CosmologyParams, AbstractPkTable

export transfer_function, tophat_window, power_spectrum_unnorm,
       sigma_R, normalize_amplitude, power_spectrum, sigma_R_deriv_lnM,
       sigma_R_box, poisson_kernel,
       PkTable, load_pk_table, save_pk_table

"""
    PkTable

Tabulated linear power spectrum, interpolated log-log in k.

Outside the tabulated range the spectrum is continued as a power law, anchored to the
nearest tabulated endpoint:
  k < k_first :  P ∝ k^n_s_prim   (the primordial spectrum; T(k) → const)
  k > k_last  :  P ∝ k^n_high
Both indices come from the file header, not from `CosmologyParams`, since they describe
the table itself.

Only the *shape* is used: `normalize_amplitude` rescales to σ₈, so the table's absolute
amplitude (and hence the redshift it was tabulated at) does not matter.
"""
struct PkTable <: AbstractPkTable
    lnk::Vector{Float64}      # ascending
    lnP::Vector{Float64}
    n_s_prim::Float64         # low-k (primordial) slope
    n_high::Float64           # high-k slope
    lnT0::Float64             # ln of P/k^n_s_prim at the first point; makes T(k→0) = 1
end

"""
    load_pk_table(path) -> PkTable

Read a two-column `k  P(k)` table. The first line is a comment whose three numbers are the
number of data rows, the primordial spectral index (used to extrapolate below k_first), and
the high-k power index (used above k_last), e.g.

    #  928 0.961 -3.0

k in h Mpc⁻¹. Rows must be ascending in k; P must be positive (the interpolation is log-log).
"""
function load_pk_table(path::AbstractString)
    lines = readlines(path)
    isempty(lines) && error("empty power spectrum file: $path")
    hdr = split(replace(first(lines), "#" => " "))
    length(hdr) >= 3 || error("header of $path must hold: nrows n_s_primordial n_high")
    nrows   = parse(Int, hdr[1])
    n_prim  = parse(Float64, hdr[2])
    n_high  = parse(Float64, hdr[3])

    ks = Float64[]; Ps = Float64[]
    for line in Iterators.drop(lines, 1)
        (isempty(strip(line)) || startswith(strip(line), "#")) && continue
        f = split(line)
        length(f) >= 2 || continue
        push!(ks, parse(Float64, f[1])); push!(Ps, parse(Float64, f[2]))
    end
    length(ks) == nrows ||
        @warn "header of $path declares $nrows rows but $(length(ks)) were read; using what was read"
    length(ks) >= 2 || error("need at least two rows in $path")
    issorted(ks) || error("k column of $path must be ascending")
    all(>(0), ks) && all(>(0), Ps) || error("k and P must be positive in $path (log-log interpolation)")

    lnk = log.(ks); lnP = log.(Ps)
    # T(k) = sqrt(P(k) / (C k^n_prim)) with C fixed by the first point, so that T -> 1 across
    # the primordial-extrapolation region where P ∝ k^n_prim exactly.
    lnT0 = lnP[1] - n_prim * lnk[1]
    PkTable(lnk, lnP, n_prim, n_high, lnT0)
end

"""
    save_pk_table(path, ks, Ps; n_s_prim, n_high)

Write `ks`/`Ps` in the same format `load_pk_table` reads. Used to round-trip an analytic
spectrum through the file format as a correctness check (see test/runtests.jl).
"""
function save_pk_table(path::AbstractString, ks::AbstractVector, Ps::AbstractVector;
                       n_s_prim::Float64, n_high::Float64)
    length(ks) == length(Ps) || error("ks and Ps must have equal length")
    open(path, "w") do io
        println(io, "# ", length(ks), " ", n_s_prim, " ", n_high)
        for (k, P) in zip(ks, Ps)
            @printf(io, "   %14.5E %14.5E\n", k, P)
        end
    end
    return path
end

# Log-log linear interpolation with power-law extrapolation outside the table.
function _table_lnP(tb::PkTable, lnk::Float64)
    if lnk <= tb.lnk[1]
        return tb.lnP[1] + tb.n_s_prim * (lnk - tb.lnk[1])
    elseif lnk >= tb.lnk[end]
        return tb.lnP[end] + tb.n_high * (lnk - tb.lnk[end])
    end
    j = searchsortedlast(tb.lnk, lnk)
    j = clamp(j, 1, length(tb.lnk) - 1)
    w = (lnk - tb.lnk[j]) / (tb.lnk[j+1] - tb.lnk[j])
    return tb.lnP[j] * (1 - w) + tb.lnP[j+1] * w
end

"""
    transfer_function(k, cosmo) -> Float64

BBKS (1986) CDM transfer function. k in h Mpc⁻¹.
"""
function transfer_function(k::Float64, cosmo::CosmologyParams)
    # With a tabulated spectrum, T is whatever the table implies:
    # P(k) = C k^n_prim T²(k), with C fixed so T → 1 below the first tabulated k.
    tb = cosmo.pk_table
    if tb isa PkTable
        lnk = log(k)
        return exp(0.5 * (_table_lnP(tb, lnk) - tb.lnT0 - tb.n_s_prim * lnk))
    end
    # q uses k in Mpc⁻¹, so k * h converts from h Mpc⁻¹ to Mpc⁻¹
    q = (k * cosmo.h) / (cosmo.Omega_m * cosmo.h^2)  # = k / (Omega_m * h)
    x = 2.34 * q
    ln_term = x < 1e-4 ? 1.0 - x/2 + x^2/6 : log(1.0 + x) / x  # avoid 0/0
    bracket = 1.0 + 3.89q + (16.1q)^2 + (5.46q)^3 + (6.71q)^4
    return ln_term * bracket^(-0.25)
end

"""
    tophat_window(x) -> Float64

Spherical top-hat filter in Fourier space: W(x) = 3(sin x - x cos x)/x³.
Uses Taylor expansion for |x| < 1e-3 to avoid numerical cancellation.
"""
function tophat_window(x::Float64)
    if abs(x) < 1e-3
        return 1.0 - x^2/10.0 + x^4/280.0
    else
        return 3.0 * (sin(x) - x*cos(x)) / x^3
    end
end

"""
    power_spectrum_unnorm(k, cosmo) -> Float64

Unnormalized linear power spectrum P(k) ∝ k^n_s T²(k). k in h Mpc⁻¹.
"""
function power_spectrum_unnorm(k::Float64, cosmo::CosmologyParams)
    tb = cosmo.pk_table
    tb isa PkTable && return exp(_table_lnP(tb, log(k)))
    T = transfer_function(k, cosmo)
    return k^cosmo.n_s * T^2
end

"""
    sigma_R(R, A, cosmo) -> Float64

RMS density fluctuation smoothed on comoving radius R (h⁻¹ Mpc).
σ²_R = (1/2π²) ∫ k² P(k) W²(kR) dk, integrated in log-k.
"""
function sigma_R(R::Float64, A::Float64, cosmo::CosmologyParams)
    # Integrate in log-k: u = ln k, dk = k du
    integrand(lnk) = begin
        k = exp(lnk)
        W = tophat_window(k * R)
        return k^3 * A * power_spectrum_unnorm(k, cosmo) * W^2
    end
    # Integration limits: k from 1e-5 to 1e3 h Mpc⁻¹ covers all relevant modes
    val, _ = quadgk(integrand, log(1e-5), log(1e3); rtol=1e-6)
    return sqrt(val / (2π^2))
end

"""
    normalize_amplitude(cosmo) -> Float64

Find the normalization amplitude A such that σ(R=8 h⁻¹ Mpc) = σ₈.
"""
function normalize_amplitude(cosmo::CosmologyParams)
    R8 = 8.0  # h⁻¹ Mpc
    sigma_unnorm = sigma_R(R8, 1.0, cosmo)
    return (cosmo.sigma8 / sigma_unnorm)^2
end

"""
    power_spectrum(k, A, cosmo) -> Float64

Normalized linear power spectrum at z=0. k in h Mpc⁻¹, P(k) in (h⁻¹ Mpc)³.
"""
function power_spectrum(k::Float64, A::Float64, cosmo::CosmologyParams)
    return A * power_spectrum_unnorm(k, cosmo)
end

"""
    sigma_R_deriv_lnM(R, A, cosmo) -> Float64

Numerical logarithmic derivative d ln σ_R / d ln M at mass M(R), via
d ln σ / d ln M = (d ln σ / d ln R) × (1/3), since M ∝ R³.
Uses central finite differences with ε = 1e-3 in ln R.
"""
function sigma_R_deriv_lnM(R::Float64, A::Float64, cosmo::CosmologyParams)
    eps = 1e-3
    Rp = R * exp(eps)
    Rm = R * exp(-eps)
    dlnsig_dlnR = (log(sigma_R(Rp, A, cosmo)) - log(sigma_R(Rm, A, cosmo))) / (2eps)
    return dlnsig_dlnR / 3.0  # d ln σ / d ln M = (1/3) d ln σ / d ln R
end

"""
    sigma_R_box(R, A, cosmo, k_min, k_max) -> Float64

RMS density fluctuation σ_R using only the modes present in a finite box,
i.e. integrating from k_min = 2π/L to k_max = πN/L (Nyquist).

This is the variance that the discrete FRMF field actually has; comparing
FRMF against PS with this σ removes finite-box and UV-cutoff biases and
isolates purely statistical noise.
"""
function sigma_R_box(R::Float64, A::Float64, cosmo::CosmologyParams,
                     k_min::Float64, k_max::Float64)
    integrand(lnk) = begin
        k = exp(lnk)
        W = tophat_window(k * R)
        return k^3 * A * power_spectrum_unnorm(k, cosmo) * W^2
    end
    val, _ = quadgk(integrand, log(k_min), log(k_max); rtol=1e-6)
    return sqrt(val / (2π^2))
end

"""
    poisson_kernel(k, cosmo) -> Float64

Poisson kernel M(k) relating density contrast to gravitational potential: δ(k) = M(k) Φ(k).
k in h Mpc⁻¹; returns dimensionless M(k) = 2k²T(k)(c/H₀)² / (3Ω_m) with c/H₀ = 3000 h⁻¹ Mpc.
"""
function poisson_kernel(k::Float64, cosmo::CosmologyParams)
    T = transfer_function(k, cosmo)
    return 2k^2 * T * 3000.0^2 / (3 * cosmo.Omega_m)
end

end # module
