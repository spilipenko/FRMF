module NonGaussian

using LinearAlgebra: eigen, SymTridiagonal
using QuadGK: quadgk
using SpecialFunctions: erfc
using ..Cosmology: rho_bar_m
using ..PowerSpectrum: power_spectrum, tophat_window, sigma_R, poisson_kernel
using ..GrowthFactor: delta_c

export skewness_integral_I, reduced_skewness_s3, s3_deriv_dlnsig,
       ratio_lv, ratio_mvj, ratio_grossi,
       make_fnl_tanh, make_fnl_step, make_fnl_powerlaw, make_fnl_gaussian,
       skewness_integrals_running, reduced_skewness_s3_running, s3_deriv_dlnsig_running,
       ratio_lv_running, ratio_mvj_running, ratio_grossi_running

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

"""
    make_fnl_tanh(fnl_max, fnl0, cosmo; k0_Mpc=0.05, n_ng=2) -> (k -> Float64)

Baldi et al. (2024) tanh-saturated f_NL(k) model (Eq. 2.3):

  F(k) = fnl_max * tanh(alpha * k / k0)^n_ng

alpha is fixed so that F(k0) = fnl0 exactly:
  alpha = atanh(|fnl0/fnl_max|^{1/n_ng})

k0 = k0_Mpc / h  (converts CMB pivot 0.05 Mpc⁻¹ to h Mpc⁻¹).
Requirements: fnl0 and fnl_max have the same sign, |fnl0| < |fnl_max|.
"""
function make_fnl_tanh(fnl_max::Float64, fnl0::Float64, cosmo;
                        k0_Mpc::Float64=0.05, n_ng::Int=2)
    abs(fnl0) >= abs(fnl_max) && error("require |fnl0| < |fnl_max|")
    sign(fnl0) != sign(fnl_max) && error("fnl0 and fnl_max must have the same sign")
    k0    = k0_Mpc / cosmo.h
    R_abs = abs(fnl0 / fnl_max)
    alpha = atanh(R_abs^(1.0 / n_ng))
    return k -> fnl_max * tanh(alpha * k / k0)^n_ng
end

"""
    make_fnl_step(fNL; alpha=1.0, sigma=0.1, k_min=0.15, direction=1) -> (k -> Float64)

Smooth step in k (all scales in h Mpc⁻¹):

  F(k) = fNL / (1 + alpha) * [1 + tanh(direction * alpha * (k - k_min) / sigma)]

- direction = +1  (default): UV step — F rises from ~0 at k << k_min to fNL at k >> k_min.
- direction = -1:            IR step — F falls from fNL at k << k_min to ~0 at k >> k_min.
- alpha controls sharpness relative to sigma; larger alpha → steeper step.
- sigma is the transition width in h Mpc⁻¹; k_min is the centre in h Mpc⁻¹.
"""
function make_fnl_step(fNL::Float64;
                        alpha::Float64=1.0, sigma::Float64=0.1,
                        k_min::Float64=0.15, direction::Int=1)
    direction in (1, -1) || error("direction must be +1 or -1")
    return k -> fNL / (1.0 + alpha) * (1.0 + tanh(direction * alpha * (k - k_min) / sigma))
end

"""
    make_fnl_powerlaw(fNL, spectral_index; k_pivot=0.1) -> (k -> Float64)

Power-law scale dependence (k in h Mpc⁻¹):

  F(k) = fNL * (k / k_pivot)^spectral_index

spectral_index > 0: more NG toward small scales; < 0: toward large scales.
Default pivot k_pivot = 0.1 h Mpc⁻¹.
"""
function make_fnl_powerlaw(fNL::Float64, spectral_index::Float64;
                            k_pivot::Float64=0.1)
    return k -> fNL * (k / k_pivot)^spectral_index
end

"""
    make_fnl_gaussian(fNL_peak, k0; sigma_lnk=1.0) -> (k -> Float64)

Gaussian peak in log-k (k in h Mpc⁻¹):

  F(k) = fNL_peak * exp(-0.5 * (ln(k / k0) / sigma_lnk)^2)

NG is concentrated near scale k0 with log-width sigma_lnk.
Default sigma_lnk = 1.0 (one decade half-width at 1/sqrt(e)).
"""
function make_fnl_gaussian(fNL_peak::Float64, k0::Float64;
                            sigma_lnk::Float64=1.0)
    return k -> fNL_peak * exp(-0.5 * (log(k / k0) / sigma_lnk)^2)
end

"""
    skewness_integrals_running(R, F, A, cosmo; Nk=100, Nmu=20) -> (I_A, I_B)

Third-cumulant integrals for scale-dependent f_NL(k) = F(k):

  I_A = int k1^2 dk1/(2pi^2) int k2^2 dk2/(2pi^2) int dmu/2
            F(k12) f(k1) f(k2) g(k12)

  I_B = int k1^2 dk1/(2pi^2) int k2^2 dk2/(2pi^2) int dmu/2
            F(k1) g(k1) f(k2) f(k12)

where f(k) = P(k)W(kR)/M(k), g(k) = M(k)W(kR), k12 = |k1+k2|.

Self-consistency: for constant F=fNL, I_A = I_B = fNL*I(R), so
2(I_A + 2*I_B) = 6*fNL*I(R) = <delta_R^3> (recovering reduced_skewness_s3).
"""
function skewness_integrals_running(R::Float64, F, A::Float64, cosmo;
                                     Nk::Int=100, Nmu::Int=20)
    lk  = range(log(1e-4 / R), log(1e4 / R), length=Nk)
    dlk = step(lk)
    k   = exp.(collect(lk))
    wk  = @. k^3 * dlk / (2π^2)

    f_k = [power_spectrum(ki, A, cosmo) * tophat_window(ki * R) / poisson_kernel(ki, cosmo)
           for ki in k]
    g_k = [poisson_kernel(ki, cosmo) * tophat_window(ki * R) for ki in k]
    F_k = Float64.(F.(k))

    mu, wmu_raw = gauss_legendre(Nmu)
    wmu = wmu_raw ./ 2

    k1_v = reshape(k,   Nk, 1,  1)
    k2_v = reshape(k,    1, Nk, 1)
    mu_v = reshape(mu,   1,  1, Nmu)
    k12  = sqrt.(k1_v.^2 .+ k2_v.^2 .+ 2.0 .* k1_v .* k2_v .* mu_v)

    g_k12 = [poisson_kernel(k12[a,b,c], cosmo) * tophat_window(k12[a,b,c] * R)
             for a in 1:Nk, b in 1:Nk, c in 1:Nmu]
    f_k12 = [power_spectrum(k12[a,b,c], A, cosmo) * tophat_window(k12[a,b,c] * R) /
             poisson_kernel(k12[a,b,c], cosmo)
             for a in 1:Nk, b in 1:Nk, c in 1:Nmu]
    F_k12 = [F(k12[a,b,c]) for a in 1:Nk, b in 1:Nk, c in 1:Nmu]

    wk1  = reshape(wk,   Nk, 1,  1)
    wk2  = reshape(wk,    1, Nk, 1)
    wmu3 = reshape(wmu,   1,  1, Nmu)
    f1   = reshape(f_k,  Nk, 1,  1)
    g1   = reshape(g_k,  Nk, 1,  1)
    f2   = reshape(f_k,   1, Nk, 1)
    F1   = reshape(F_k,  Nk, 1,  1)

    I_A = sum(F_k12 .* f1 .* f2 .* g_k12 .* wk1 .* wk2 .* wmu3)
    I_B = sum(F1    .* g1 .* f2 .* f_k12 .* wk1 .* wk2 .* wmu3)
    return I_A, I_B
end

"""
    reduced_skewness_s3_running(R, F, A, cosmo; Nk=100, Nmu=20) -> Float64

Reduced skewness S3(R) = 2(I_A + 2*I_B) / sigma_R^4 for scale-dependent F(k).
"""
function reduced_skewness_s3_running(R::Float64, F, A::Float64, cosmo;
                                      Nk::Int=100, Nmu::Int=20)
    I_A, I_B = skewness_integrals_running(R, F, A, cosmo; Nk=Nk, Nmu=Nmu)
    σ = sigma_R(R, A, cosmo)
    return 2(I_A + 2I_B) / σ^4
end

"""
    s3_deriv_dlnsig_running(R, F, A, cosmo; h=0.01, Nk=100, Nmu=20) -> Float64

Derivative dS3/d ln sigma_R via central differences in ln R, using running S3.
"""
function s3_deriv_dlnsig_running(R::Float64, F, A::Float64, cosmo;
                                  h::Float64=0.01, Nk::Int=100, Nmu::Int=20)
    Rp, Rm = R * exp(h), R * exp(-h)
    S3p = reduced_skewness_s3_running(Rp, F, A, cosmo; Nk=Nk, Nmu=Nmu)
    S3m = reduced_skewness_s3_running(Rm, F, A, cosmo; Nk=Nk, Nmu=Nmu)
    lnσp = log(sigma_R(Rp, A, cosmo))
    lnσm = log(sigma_R(Rm, A, cosmo))
    return (S3p - S3m) / (lnσp - lnσm)
end

"""
    ratio_lv_running(M, z, F, A, cosmo; q=0.9, Nk=100, Nmu=20) -> Float64

LoVerde et al. (2008) HMF ratio for scale-dependent F(k).
"""
function ratio_lv_running(M::Float64, z::Float64, F, A::Float64, cosmo;
                           q::Float64=0.9, Nk::Int=100, Nmu::Int=20)
    R   = _R_from_M(M, cosmo)
    σ   = sigma_R(R, A, cosmo)
    S3  = reduced_skewness_s3_running(R, F, A, cosmo; Nk=Nk, Nmu=Nmu)
    dS3 = s3_deriv_dlnsig_running(R, F, A, cosmo; Nk=Nk, Nmu=Nmu)
    Dc  = sqrt(q) * delta_c(z, cosmo)
    ν   = Dc / σ
    return 1.0 + σ^2 / (6Dc) * (S3 * (ν^4 - 2ν^2 - 1) + dS3 * (ν^2 - 1))
end

"""
    ratio_mvj_running(M, z, F, A, cosmo; q=1.5, Nk=100, Nmu=20) -> Float64

MVJ saddle-point HMF ratio (Baldi et al. 2024 Eq. 4.1) for scale-dependent F(k).
Returns NaN when 1 - Delta_c * S3/3 <= 0.
"""
function ratio_mvj_running(M::Float64, z::Float64, F, A::Float64, cosmo;
                            q::Float64=1.5, Nk::Int=100, Nmu::Int=20)
    R   = _R_from_M(M, cosmo)
    σ   = sigma_R(R, A, cosmo)
    S3  = reduced_skewness_s3_running(R, F, A, cosmo; Nk=Nk, Nmu=Nmu)
    dS3 = s3_deriv_dlnsig_running(R, F, A, cosmo; Nk=Nk, Nmu=Nmu)
    Dc  = sqrt(q) * delta_c(z, cosmo)
    x   = 1.0 - Dc * S3 / 3.0
    x ≤ 0.0 && return NaN
    return exp(Dc^3 * S3 / (6σ^2)) * abs(Dc / (6sqrt(x)) * dS3 + sqrt(x))
end

"""
    ratio_grossi_running(M, z, F, A, cosmo; Nk=100, Nmu=20) -> Float64

Grossi et al. (2007) all-orders integral HMF ratio for scale-dependent F(k).
"""
function ratio_grossi_running(M::Float64, z::Float64, F, A::Float64, cosmo;
                               Nk::Int=100, Nmu::Int=20)
    R  = _R_from_M(M, cosmo)
    σ  = sigma_R(R, A, cosmo)
    S3 = reduced_skewness_s3_running(R, F, A, cosmo; Nk=Nk, Nmu=Nmu)
    dc = delta_c(z, cosmo)
    ν  = dc / σ
    c  = S3 * σ / 6
    P_NG, _ = quadgk(1e-15, Inf; rtol=1e-6) do t
        exp(-t^2/2) / t * sin(ν*t + c * t^3)
    end
    P_NG = 0.5 - P_NG / π
    P_G  = erfc(ν / sqrt(2)) / 2
    return P_NG / P_G
end

end # module
