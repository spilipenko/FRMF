module NonGaussian

using LinearAlgebra: eigen, SymTridiagonal
using QuadGK: quadgk
using SpecialFunctions: erfc
using ..Cosmology: rho_bar_m
using ..PowerSpectrum: power_spectrum, tophat_window, sigma_R, poisson_kernel
using ..GrowthFactor: delta_c

export skewness_integral_I, reduced_skewness_s3, s3_deriv_dlnsig,
       ratio_lv, ratio_mvj, ratio_grossi

# Gauss-Legendre nodes and weights on [-1,1] via Golub-Welsch eigenvalue method.
function gauss_legendre(n::Int)
    β = [i / sqrt(4.0*i^2 - 1.0) for i in 1:n-1]
    E = eigen(SymTridiagonal(zeros(n), β))
    return E.values, 2.0 .* E.vectors[1, :].^2
end

"""
    skewness_integral_I(R, A, cosmo; Nk=100, Nmu=20) -> Float64

Triple integral I(R) defined by ⟨δ_R³⟩ = 6 f_NL I(R):

  I(R) = ∫ k₁²dk₁/(2π²) ∫ k₂²dk₂/(2π²) ∫ dμ/2 × f(k₁) f(k₂) g(k₁₂)

where f(k) = P(k)W(kR)/M(k),  g(k) = M(k)W(kR),  k₁₂ = √(k₁²+k₂²+2k₁k₂μ).

Uses log-k grid [1e-4/R, 1e4/R] with Gauss-Legendre quadrature over μ.
"""
function skewness_integral_I(R::Float64, A::Float64, cosmo; Nk::Int=100, Nmu::Int=20)
    lk  = range(log(1e-4 / R), log(1e4 / R), length=Nk)
    dlk = step(lk)
    k   = exp.(collect(lk))

    f  = [power_spectrum(ki, A, cosmo) * tophat_window(ki * R) / poisson_kernel(ki, cosmo) for ki in k]
    wf = @. k^3 * dlk / (2π^2) * f

    mu, wmu_raw = gauss_legendre(Nmu)
    wmu = wmu_raw ./ 2   # normalize ∫_{-1}^{1} dμ/2

    k1  = reshape(k,  Nk,  1,   1)
    k2  = reshape(k,   1, Nk,   1)
    mu3 = reshape(mu,  1,  1, Nmu)
    k12 = sqrt.(k1.^2 .+ k2.^2 .+ 2.0 .* k1 .* k2 .* mu3)   # (Nk, Nk, Nmu)

    g_func(kv) = poisson_kernel(kv, cosmo) * tophat_window(kv * R)
    g_k12    = g_func.(k12)
    g_mu_int = dropdims(sum(g_k12 .* reshape(wmu, 1, 1, Nmu), dims=3), dims=3)

    return sum(wf .* wf' .* g_mu_int)
end

"""
    reduced_skewness_s3(R, fNL, A, cosmo; Nk=100, Nmu=20) -> Float64

Reduced skewness S₃(R) = 6 f_NL I(R) / σ_R⁴  (continuous, z=0).
"""
function reduced_skewness_s3(R::Float64, fNL::Float64, A::Float64, cosmo;
                              Nk::Int=100, Nmu::Int=20)
    σ = sigma_R(R, A, cosmo)
    I = skewness_integral_I(R, A, cosmo; Nk=Nk, Nmu=Nmu)
    return 6fNL * I / σ^4
end

"""
    s3_deriv_dlnsig(R, fNL, A, cosmo; h=0.01, Nk=100, Nmu=20) -> Float64

Derivative dS₃/d lnσ at radius R via central differences in ln R.
"""
function s3_deriv_dlnsig(R::Float64, fNL::Float64, A::Float64, cosmo;
                          h::Float64=0.01, Nk::Int=100, Nmu::Int=20)
    Rp, Rm = R * exp(h), R * exp(-h)
    S3p = reduced_skewness_s3(Rp, fNL, A, cosmo; Nk=Nk, Nmu=Nmu)
    S3m = reduced_skewness_s3(Rm, fNL, A, cosmo; Nk=Nk, Nmu=Nmu)
    lnσp = log(sigma_R(Rp, A, cosmo))
    lnσm = log(sigma_R(Rm, A, cosmo))
    return (S3p - S3m) / (lnσp - lnσm)
end

# Internal: comoving radius from mass without importing MassFunction.
_R_from_M(M, cosmo) = (3M / (4π * rho_bar_m(cosmo)))^(1/3)

"""
    ratio_lv(M, z, fNL, A, cosmo; q=0.9, Nk=100, Nmu=20) -> Float64

LoVerde et al. (2008) Edgeworth HMF ratio R = n_NG / n_G.
q is the halo-model fudge factor calibrated vs N-body (0.75–0.90 for local shape).
"""
function ratio_lv(M::Float64, z::Float64, fNL::Float64, A::Float64, cosmo;
                  q::Float64=0.9, Nk::Int=100, Nmu::Int=20)
    R  = _R_from_M(M, cosmo)
    σ  = sigma_R(R, A, cosmo)
    S3 = reduced_skewness_s3(R, fNL, A, cosmo; Nk=Nk, Nmu=Nmu)
    dS3 = s3_deriv_dlnsig(R, fNL, A, cosmo; Nk=Nk, Nmu=Nmu)
    Dc = sqrt(q) * delta_c(z, cosmo)
    ν  = Dc / σ
    return 1.0 + σ^2 / (6Dc) * (S3 * (ν^4 - 2ν^2 - 1) + dS3 * (ν^2 - 1))
end

"""
    ratio_mvj(M, z, fNL, A, cosmo; q=1.5, Nk=100, Nmu=20) -> Float64

Matarrese-Verde-Jimenez saddle-point ratio (Baldi et al. 2024, Eq. 4.1).
Returns NaN when the saddle-point condition 1 - Δ_c S₃/3 ≤ 0 fails.
"""
function ratio_mvj(M::Float64, z::Float64, fNL::Float64, A::Float64, cosmo;
                   q::Float64=1.5, Nk::Int=100, Nmu::Int=20)
    R  = _R_from_M(M, cosmo)
    σ  = sigma_R(R, A, cosmo)
    S3 = reduced_skewness_s3(R, fNL, A, cosmo; Nk=Nk, Nmu=Nmu)
    dS3 = s3_deriv_dlnsig(R, fNL, A, cosmo; Nk=Nk, Nmu=Nmu)
    Dc = sqrt(q) * delta_c(z, cosmo)
    x  = 1.0 - Dc * S3 / 3.0
    x ≤ 0.0 && return NaN
    return exp(Dc^3 * S3 / (6σ^2)) * abs(Dc / (6sqrt(x)) * dS3 + sqrt(x))
end

"""
    ratio_grossi(M, z, fNL, A, cosmo; Nk=100, Nmu=20) -> Float64

Grossi et al. (2007) all-orders integral ratio. Resums S₃σ to all orders;
preferred for large positive f_NL. Uses ν = δ_c(z)/σ_M (no q factor).
"""
function ratio_grossi(M::Float64, z::Float64, fNL::Float64, A::Float64, cosmo;
                      Nk::Int=100, Nmu::Int=20)
    R   = _R_from_M(M, cosmo)
    σ   = sigma_R(R, A, cosmo)
    S3  = reduced_skewness_s3(R, fNL, A, cosmo; Nk=Nk, Nmu=Nmu)
    dc  = delta_c(z, cosmo)
    ν   = dc / σ
    c   = S3 * σ / 6   # coefficient of t³ in sin argument: κ₃/(6σ³) = S3σ/6
    P_NG, _ = quadgk(1e-15, Inf; rtol=1e-6) do t
        exp(-t^2/2) / t * sin(ν*t + c * t^3)
    end
    P_NG = 0.5 - P_NG / π
    P_G  = erfc(ν / sqrt(2)) / 2
    return P_NG / P_G
end

end # module
