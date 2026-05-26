module GridField

using FFTW
using LinearAlgebra: mul!
using Random: MersenneTwister
using ..PowerSpectrum: power_spectrum, tophat_window, poisson_kernel

export make_k_grid, generate_field, smooth_field, smooth_field_into!, exceedance_fraction,
       generate_ng_field, measure_skewness

"""
    make_k_grid(N, L) -> (k_mag, k_nyq)

3D |k| grid for the rfft layout of an N³ box of side L (h⁻¹ Mpc).

Julia's `rfft` on an (N,N,N) array returns shape (N÷2+1, N, N):
  - dim 1: kx via rfftfreq  (non-negative, length N÷2+1)
  - dim 2: ky via fftfreq   (full range,   length N)
  - dim 3: kz via fftfreq   (full range,   length N)

Returns k_mag as Float32 in h Mpc⁻¹, shape (N÷2+1, N, N); k_nyq as Float64.
"""
function make_k_grid(N::Int, L::Float64)
    dk = 2π / L
    kx = Float32.(rfftfreq(N, N) .* dk)   # length N÷2+1
    ky = Float32.(fftfreq(N, N) .* dk)    # length N
    kz = Float32.(fftfreq(N, N) .* dk)    # length N
    k_mag = sqrt.(reshape(kx, :, 1, 1).^2 .+
                  reshape(ky, 1, :, 1).^2 .+
                  reshape(kz, 1, 1, :).^2)
    return k_mag, π * N / L
end

"""
    generate_field(N, L, A, cosmo; seed=42) -> (delta_hat, norm_factor, k_mag)

Gaussian random density field in Fourier space (ComplexF32, shape N÷2+1 × N × N).

Pipeline:
  η(x) ~ N(0,1) Float32  →  rfft  →  η̂(k) ComplexF32  →  ×√P(k)  →  δ̂(k)

k=0 mode set to zero (zero mean). Apply `norm_factor = N^{3/2}/L^{3/2}` after irfft
to recover δ(x) with Var[δ_R] = σ_R². Also returns k_mag (Float32) to avoid
recomputing it in the caller.
"""
function generate_field(N::Int, L::Float64, A::Float64, cosmo; seed::Int=42)
    rng = MersenneTwister(seed)
    eta = randn(rng, Float32, N, N, N)
    delta_hat = rfft(eta)                  # ComplexF32, shape (N÷2+1, N, N)
    k_mag, _ = make_k_grid(N, L)          # Float32, shape (N÷2+1, N, N)

    # Multiply √P(k) in-place: avoids allocating a separate sqrt_Pk array.
    # Physics functions require Float64; cast k explicitly.
    @inbounds for i in eachindex(k_mag)
        k = Float64(k_mag[i])
        sp = k == 0.0 ? 0.0f0 : Float32(sqrt(power_spectrum(k, A, cosmo)))
        delta_hat[i] *= sp
    end

    norm_factor = Float32(Float64(N)^1.5 / L^1.5)
    return delta_hat, norm_factor, k_mag
end

"""
    smooth_field_into!(delta_R, work_hat, delta_hat, k_mag, R, N, norm_factor, irfft_plan)

In-place top-hat smoothing at radius R (h⁻¹ Mpc) into pre-allocated buffers.
Uses `mul!` with the FFTW plan to write the IFFT result directly into `delta_R`
with no heap allocations in the hot path.

Caller must pre-allocate:
  - `work_hat`  :: Array{ComplexF32,3}, shape (N÷2+1, N, N)
  - `delta_R`   :: Array{Float32,3},   shape (N, N, N)
  - `irfft_plan = plan_irfft(work_hat, N)`
"""
function smooth_field_into!(delta_R::Array{Float32,3}, work_hat::Array{ComplexF32,3},
                             delta_hat::Array{ComplexF32,3}, k_mag::Array{Float32,3},
                             R::Float64, N::Int, norm_factor::Float32, irfft_plan)
    @inbounds for i in eachindex(k_mag)
        w = Float32(tophat_window(Float64(k_mag[i]) * R))
        work_hat[i] = delta_hat[i] * w
    end
    mul!(delta_R, irfft_plan, work_hat)   # in-place IFFT: no allocation
    delta_R .*= norm_factor
    return delta_R
end

"""
    smooth_field(delta_hat, k_mag, R, N, L) -> Array{Float32,3}

Top-hat smooth δ̂(k) at radius R (h⁻¹ Mpc) and IFFT to real space.
Returns δ_R(x), shape (N, N, N). Allocates fresh buffers each call;
use `smooth_field_into!` in performance-critical loops.
"""
function smooth_field(delta_hat::Array{ComplexF32,3}, k_mag::Array{Float32,3},
                      R::Float64, N::Int, L::Float64)
    norm_factor = Float32(Float64(N)^1.5 / L^1.5)
    work_hat = similar(delta_hat)
    delta_R = Array{Float32}(undef, N, N, N)
    irfft_plan = plan_irfft(work_hat, N)
    smooth_field_into!(delta_R, work_hat, delta_hat, k_mag, R, N, norm_factor, irfft_plan)
    return delta_R
end

"""
    generate_ng_field(N, L, A, cosmo, fNL; seed=42) -> (delta_hat, norm_factor, k_mag)

Non-Gaussian density field from the local f_NL model (§8.2 of FRMF_project.md).
Returns same shape and signature as `generate_field`; fNL=0 is algebraically identical
to the Gaussian pipeline.

Pipeline:
  1. φ_G(k) = η̂(k) √(P(k)/M(k)²)   [gravitational potential, spectrum P_Φ = P/M²]
  2. Φ_NG(x) = φ_G(x) + f_NL [φ_G²(x) − ⟨φ_G²⟩]   [quadratic correction, real space]
  3. δ̂_NG(k) = M(k) FFT[Φ_NG](k) / norm   [Poisson kernel back to density]

Note: aliasing from φ_G² is O(0.1%) for |f_NL| ≲ 100; zero-padding not applied.
"""
function generate_ng_field(N::Int, L::Float64, A::Float64, cosmo, fNL::Float64; seed::Int=42)
    rng = MersenneTwister(seed)
    eta = randn(rng, Float32, N, N, N)
    eta_hat = rfft(eta)
    k_mag, _ = make_k_grid(N, L)
    norm_factor = Float32(Float64(N)^1.5 / L^1.5)

    # Step 1: φ̂_G with spectrum P_Φ = P(k)/M(k)²
    phi_hat = similar(eta_hat)
    @inbounds for i in eachindex(k_mag)
        k = Float64(k_mag[i])
        if k == 0.0
            phi_hat[i] = zero(ComplexF32)
        else
            Mk = poisson_kernel(k, cosmo)
            phi_hat[i] = eta_hat[i] * Float32(sqrt(power_spectrum(k, A, cosmo) / Mk^2))
        end
    end

    # Step 2: real-space φ_G and local f_NL correction
    phi_G = irfft(phi_hat, N) .* norm_factor          # shape (N,N,N), physical units
    phi_G_sq_mean = Float32(sum(x -> Float64(x)^2, phi_G) / length(phi_G))
    Phi_NG = phi_G .+ Float32(fNL) .* (phi_G .^ 2 .- phi_G_sq_mean)

    # Step 3: FFT Φ_NG and apply Poisson kernel to get δ̂_NG in "internal" units
    # rfft(phi_G) = norm_factor * phi_hat (exact up to Float32 rounding), so dividing
    # rfft(Phi_NG) by norm_factor converts back to the same internal normalization as
    # generate_field, i.e. irfft(delta_hat, N) * norm_factor = δ_NG(x).
    Phi_NG_hat = rfft(Phi_NG)
    delta_hat = similar(phi_hat)
    @inbounds for i in eachindex(k_mag)
        k = Float64(k_mag[i])
        if k == 0.0
            delta_hat[i] = zero(ComplexF32)
        else
            delta_hat[i] = Float32(poisson_kernel(k, cosmo)) * Phi_NG_hat[i] / norm_factor
        end
    end

    return delta_hat, norm_factor, k_mag
end

"""
    measure_skewness(delta_R) -> Float64

Reduced skewness S₃ = ⟨δ³⟩ / ⟨δ²⟩² of the smoothed real-space density field.
For a Gaussian field, S₃ = 0 in expectation; finite-sample noise scales as 1/√N³.
"""
function measure_skewness(delta_R::Array{Float32,3})
    n = length(delta_R)
    m2 = sum(x -> Float64(x)^2, delta_R) / n
    m3 = sum(x -> Float64(x)^3, delta_R) / n
    return m3 / m2^2
end

"""
    exceedance_fraction(delta_R, threshold) -> Float64

Fraction of grid cells with δ_R(x) > threshold.
"""
function exceedance_fraction(delta_R::Array{Float32,3}, threshold::Float64)
    thr = Float32(threshold)
    return count(>(thr), delta_R) / length(delta_R)
end

end # module
