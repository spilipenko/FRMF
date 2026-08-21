module Barrier

using FFTW: plan_irfft, MEASURE
using Random: MersenneTwister, randn!
using ..GridField: compute_delta_ell!, st_barrier, make_k_grids,
                     compute_psi_tensor!, compute_esptau_threshold!

export AbstractBarrier, ConstantBarrier, STBarrier, DiffusingBarrier, DeformationBarrier,
       ESPTauBarrier
export setup!, reset!, compute_step!, barrier_name

"""
    AbstractBarrier

Abstract type for shoreline collapse barriers. All subtypes implement:

  setup!(b, N, L, sigma_arr)
    Allocate scratch arrays and precompute static data. Called once per
    `compute_frmf` call, after `sigma_arr` is known.

  reset!(b, r, seed)
    Reset mutable per-realization state (e.g. RNG, barrier array). Called at
    the start of each field pass inside `_shore_loop`.

  compute_step!(b, field_cpu, k_cpu, norm, i, sigma_arr, R) -> Union{Float32, Array{Float32,3}}
    Return the z=0 collapse threshold for the current R step:
      - Float32: spatially uniform threshold (applied as thr * Dz_inv per z)
      - Array{Float32,3}: per-cell threshold (applied via shore_update_barrier! + Dz_inv)
    The caller (compute_frmf) applies the 1/D(z) redshift factor separately.

  barrier_name(b) -> String
    Human-readable label for logging.
"""
abstract type AbstractBarrier end

setup!(::AbstractBarrier, N::Int, L::Float64, sigma_arr::Vector{Float64}) = nothing
reset!(::AbstractBarrier, r::Int, seed::Int) = nothing
barrier_name(::AbstractBarrier) = "unknown"

# ─── ConstantBarrier ─────────────────────────────────────────────────────────

"""
    ConstantBarrier()

Fixed collapse threshold δ_c = Δ_c = 1.686 at all scales and cells (Method B).
"""
struct ConstantBarrier <: AbstractBarrier end

barrier_name(::ConstantBarrier) = "constant"

compute_step!(::ConstantBarrier, field_cpu, k_cpu, norm, i, sigma_arr, R) = Float32(1.686)

# ─── STBarrier ───────────────────────────────────────────────────────────────

"""
    STBarrier()

Sheth-Tormen scale-dependent moving barrier B_ST(σ_R²) — Method D-ST.
Spatially uniform at each R step; caller applies 1/D(z) for redshift.
B_ST(s) = Δ_c √a [1 + b(s/aΔ_c²)^c], a=0.707, b=0.485, c=0.615.
"""
struct STBarrier <: AbstractBarrier end

barrier_name(::STBarrier) = "ST"

compute_step!(::STBarrier, field_cpu, k_cpu, norm, i, sigma_arr, R) =
    Float32(st_barrier(sigma_arr[i]^2))

# ─── DiffusingBarrier ────────────────────────────────────────────────────────

"""
    DiffusingBarrier(D_B=0.41)

Per-cell stochastic barrier performing a random walk in variance space
(Maggiore & Riotto 2010, Paper II) — Method D-diff.
At each R step: B[x] += sqrt(2 D_B Δs) N(0,1), where Δs = σ²(R_i) - σ²(R_{i+1}).
D_B=0.41 matches the Sheth-Tormen calibration (a = 1/(1+D_B) = 0.707).

Warning: per-cell barrier noise dilutes the PNG signal by a^{7/2} in the
exponent. Useful for testing the Gaussian HMF; not recommended for n_NG/n_G.
"""
mutable struct DiffusingBarrier <: AbstractBarrier
    D_B::Float64
    arr::Array{Float32,3}
    noise::Array{Float32,3}
    rng::MersenneTwister

    DiffusingBarrier(D_B::Float64=0.41) =
        new(D_B, Array{Float32}(undef,0,0,0), Array{Float32}(undef,0,0,0),
            MersenneTwister(0))
end

barrier_name(b::DiffusingBarrier) = "diffusing(D_B=$(b.D_B))"

function setup!(b::DiffusingBarrier, N::Int, L::Float64, sigma_arr::Vector{Float64})
    b.arr   = fill(Float32(1.686), N, N, N)
    b.noise = Array{Float32}(undef, N, N, N)
end

function reset!(b::DiffusingBarrier, r::Int, seed::Int)
    fill!(b.arr, Float32(1.686))
    b.rng = MersenneTwister(seed + r - 1 + 100_000)
end

function compute_step!(b::DiffusingBarrier, field_cpu, k_cpu, norm, i, sigma_arr, R)
    # Δs = increase in variance from previous R step to current (both > 0)
    Δs = i > 1 ? sigma_arr[i-1]^2 - sigma_arr[i]^2 : 0.0
    if Δs > 0.0
        randn!(b.rng, b.noise)
        coeff = Float32(sqrt(2.0 * b.D_B * Δs))
        @inbounds for k in eachindex(b.arr)
            b.arr[k] += coeff * b.noise[k]
        end
    end
    return b.arr
end

# ─── DeformationBarrier ──────────────────────────────────────────────────────

"""
    DeformationBarrier(factor=1.0)

Per-cell ellipsoidal collapse threshold from the local deformation tensor
eigenvalues (Sandvik et al. 2006; Maggiore & Riotto 2010 Paper II eq. 15)
— Method E.

At each R step, computes six irffts for Ψ_αβ(x) = IFFT[(kα kβ/k²) δ̂_R(k)],
solves the 3×3 eigenvalue problem per cell, and applies the asphericity formula:
  δ_ell = δ_c [1 + 0.2809(λ₂-λ₁)^1.3557 + 0.070(2λ₃-λ₂-λ₁)^1.41205]

where λ₁ ≤ λ₂ ≤ λ₃ are the ascending eigenvalues and δ_c = 1.686 * `factor`.
`factor` (default 1.0, the unmodified Sandvik threshold) is passed through to
`compute_delta_ell!` on every step; pass e.g. `DeformationBarrier(0.84)` to test a
rescaled threshold. Always CPU-only (tensor computation cannot efficiently run on
GPU due to per-cell eigenvalue solve).
"""
mutable struct DeformationBarrier <: AbstractBarrier
    factor::Float64
    kx_3d::Array{Float32,3}
    ky_3d::Array{Float32,3}
    kz_3d::Array{Float32,3}
    k_sq_3d::Array{Float32,3}
    psi_xx::Array{Float32,3}
    psi_yy::Array{Float32,3}
    psi_zz::Array{Float32,3}
    psi_xy::Array{Float32,3}
    psi_xz::Array{Float32,3}
    psi_yz::Array{Float32,3}
    psi_hat::Array{ComplexF32,3}
    work_hat::Array{ComplexF32,3}
    dell_arr::Array{Float32,3}
    tensor_plan

    function DeformationBarrier(factor::Float64=1.0)
        z  = Array{Float32}(undef, 0, 0, 0)
        zh = Array{ComplexF32}(undef, 0, 0, 0)
        new(factor, z, z, z, z, z, z, z, z, z, z, zh, zh, z, nothing)
    end
end

barrier_name(b::DeformationBarrier) = "deformation(factor=$(b.factor))"

function setup!(b::DeformationBarrier, N::Int, L::Float64, sigma_arr::Vector{Float64})
    k_mag, b.kx_3d, b.ky_3d, b.kz_3d = make_k_grids(N, L)
    b.k_sq_3d    = k_mag .^ 2f0
    b.psi_xx     = Array{Float32}(undef, N, N, N)
    b.psi_yy     = Array{Float32}(undef, N, N, N)
    b.psi_zz     = Array{Float32}(undef, N, N, N)
    b.psi_xy     = Array{Float32}(undef, N, N, N)
    b.psi_xz     = Array{Float32}(undef, N, N, N)
    b.psi_yz     = Array{Float32}(undef, N, N, N)
    b.psi_hat    = Array{ComplexF32}(undef, N÷2+1, N, N)
    b.work_hat   = Array{ComplexF32}(undef, N÷2+1, N, N)
    b.dell_arr   = Array{Float32}(undef, N, N, N)
    b.tensor_plan = plan_irfft(b.psi_hat, N; flags=MEASURE)
end

function compute_step!(b::DeformationBarrier, field_cpu, k_cpu, norm, i, sigma_arr, R)
    compute_psi_tensor!(b.psi_xx, b.psi_yy, b.psi_zz, b.psi_xy, b.psi_xz, b.psi_yz,
                         b.work_hat, b.psi_hat, field_cpu, k_cpu,
                         b.kx_3d, b.ky_3d, b.kz_3d, b.k_sq_3d, R, norm, b.tensor_plan)
    compute_delta_ell!(b.dell_arr, b.psi_xx, b.psi_yy, b.psi_zz,
                        b.psi_xy, b.psi_xz, b.psi_yz; factor=b.factor)
    return b.dell_arr
end

# ─── ESPTauBarrier ───────────────────────────────────────────────────────────

"""
    ESPTauBarrier(beta=0.5)

Per-cell ESP-tau collapse threshold (Castorina, Paranjape, Hahn & Sheth 2016) -- Method
P2 (FRMF_project.md Section 3.5 "ESPtau shear scalar", Section 5.5 Method P). The
literature formula is

  B = delta_c + beta_tilde * sigma_0T * tau,   beta_tilde = beta * sqrt((1-gamma^2)/5)

where tau is a rotationally-invariant scalar built from the traceless part of the tidal
tensor Psi_ij, normalized so tau is chi(5)-distributed for a Gaussian field, and gamma is
the cross-correlation between the (top-hat-filtered) tidal tensor and a second,
Gaussian-filtered "shape tensor" used in the full peak-conditioned construction to
subtract the part of the shear already implied by the peak's own curvature.

FRMF's adopted P2 (per FRMF_project.md: "No eigenvalue decomposition is needed for P2 --
only the trace of Psibar^2") does not compute that second shape tensor or its eigenbasis,
which is equivalent to setting gamma=0: beta_tilde = beta/sqrt(5). With
tau(x) = sqrt(15/2) * sqrt(tr[Psibar_ij(x)^2]) / sigma_0T (the normalization that makes
tau chi(5)-distributed -- derived from ⟨tr[Psibar^2]⟩ = (2/3) sigma_0T^2 for a Gaussian
field, itself following from the standard isotropic-Gaussian-field angular average
⟨Psi_ij Psi_kl⟩ = (sigma_0T^2/15)(delta_ij delta_kl + delta_ik delta_jl + delta_il delta_jk)),
sigma_0T cancels algebraically:

  B - delta_c = beta_tilde * sigma_0T * tau = beta * sqrt(3/2) * sqrt(tr[Psibar^2])

i.e. the threshold depends only on the physical (un-normalized) shear invariant, with no
explicit sigma_0T/R dependence -- the "microscopic barrier" property required for the
b_phi consistency relation (unlike moving barriers such as ST, which have explicit sigma_0
dependence). `compute_esptau_threshold!` (GridField.jl) implements this directly.

Shares the six-FFT Psi_ij computation with `DeformationBarrier` via `compute_psi_tensor!`;
always CPU-only (same reason as `DeformationBarrier`: per-cell tensor reduction).
"""
mutable struct ESPTauBarrier <: AbstractBarrier
    beta::Float64
    kx_3d::Array{Float32,3}
    ky_3d::Array{Float32,3}
    kz_3d::Array{Float32,3}
    k_sq_3d::Array{Float32,3}
    psi_xx::Array{Float32,3}
    psi_yy::Array{Float32,3}
    psi_zz::Array{Float32,3}
    psi_xy::Array{Float32,3}
    psi_xz::Array{Float32,3}
    psi_yz::Array{Float32,3}
    psi_hat::Array{ComplexF32,3}
    work_hat::Array{ComplexF32,3}
    thr_arr::Array{Float32,3}
    tensor_plan

    function ESPTauBarrier(beta::Float64=0.5)
        z  = Array{Float32}(undef, 0, 0, 0)
        zh = Array{ComplexF32}(undef, 0, 0, 0)
        new(beta, z, z, z, z, z, z, z, z, z, z, zh, zh, z, nothing)
    end
end

barrier_name(b::ESPTauBarrier) = "esptau(beta=$(b.beta))"

function setup!(b::ESPTauBarrier, N::Int, L::Float64, sigma_arr::Vector{Float64})
    k_mag, b.kx_3d, b.ky_3d, b.kz_3d = make_k_grids(N, L)
    b.k_sq_3d  = k_mag .^ 2f0
    b.psi_xx   = Array{Float32}(undef, N, N, N)
    b.psi_yy   = Array{Float32}(undef, N, N, N)
    b.psi_zz   = Array{Float32}(undef, N, N, N)
    b.psi_xy   = Array{Float32}(undef, N, N, N)
    b.psi_xz   = Array{Float32}(undef, N, N, N)
    b.psi_yz   = Array{Float32}(undef, N, N, N)
    b.psi_hat  = Array{ComplexF32}(undef, N÷2+1, N, N)
    b.work_hat = Array{ComplexF32}(undef, N÷2+1, N, N)
    b.thr_arr  = Array{Float32}(undef, N, N, N)
    b.tensor_plan = plan_irfft(b.psi_hat, N; flags=MEASURE)
end

function compute_step!(b::ESPTauBarrier, field_cpu, k_cpu, norm, i, sigma_arr, R)
    compute_psi_tensor!(b.psi_xx, b.psi_yy, b.psi_zz, b.psi_xy, b.psi_xz, b.psi_yz,
                         b.work_hat, b.psi_hat, field_cpu, k_cpu,
                         b.kx_3d, b.ky_3d, b.kz_3d, b.k_sq_3d, R, norm, b.tensor_plan)
    compute_esptau_threshold!(b.thr_arr, b.psi_xx, b.psi_yy, b.psi_zz,
                               b.psi_xy, b.psi_xz, b.psi_yz; beta=b.beta)
    return b.thr_arr
end

end # module Barrier
