module Barrier

using Random: MersenneTwister, randn!
using ..GridField: compute_delta_ell!, compute_delta_ell_e2!, st_barrier, st_barrier_z,
                   make_k_grids,
                     compute_psi_tensor!, compute_esptau_threshold!, _make_irfft_plan

export AbstractBarrier, ConstantBarrier, STBarrier, DiffusingBarrier, DeformationBarrier,
       ESPTauBarrier, ODETableBarrier
export setup!, reset!, compute_step!, compute_threshold!, barrier_name

"""
    AbstractBarrier

Abstract type for shoreline collapse barriers. All subtypes implement:

  setup!(b, N, L, sigma_arr; to_device=identity)
    Allocate scratch arrays and precompute static data. Called once per
    `compute_exceedance`/`compute_shoreline`/`compute_pp` call, after `sigma_arr` is known.
    `to_device` is the same array constructor the calling method uses for the main field pipeline
    (default `identity` = CPU); barriers with GPU-capable scratch state (`DeformationBarrier`,
    `ESPTauBarrier`) allocate their arrays via it so `compute_step!` can run entirely on
    device. Barriers with no such state (`ConstantBarrier`, `STBarrier`) or state that
    doesn't benefit from GPU (`DiffusingBarrier`) accept and ignore the kwarg.

  reset!(b, r, seed)
    Reset mutable per-realization state (e.g. RNG, barrier array). Called at
    the start of each field pass inside `_shore_loop`.

  compute_step!(b, field, k_mag, norm, i, sigma_arr, R) -> Union{Nothing, Float32, AbstractArray{Float32,3}}
    Called once per R step (shared across every redshift being evaluated in that step --
    the caller may loop over several z per R without recomputing this). Two conventions,
    depending on whether the barrier's threshold is a *homogeneous* (degree-1) function of
    the underlying z=0 field or not:
      - Float32 / AbstractArray{Float32,3}: the z=0 threshold (`ConstantBarrier`,
        `STBarrier`, `DiffusingBarrier`). Homogeneous thresholds satisfy
        threshold(z) = threshold(z=0) / D(z) exactly, so the caller applies 1/D(z) itself
        (Float32: `shore_update!(shore, delta_R, thr/Dz)`; array: the 4-arg
        `shore_update_barrier!(shore, delta_R, thr, 1/Dz)`, which avoids allocating a
        scaled copy per z).
      - `nothing`: the barrier's threshold is a *nonlinear* function of local field values
        (`DeformationBarrier`, `ODETableBarrier`, `ESPTauBarrier` -- fractional powers of
        eigenvalue differences, or an additive shear term). For these, `compute_step!`
        only performs the R-dependent, z-independent work (the six-FFT Ψ_ij(x) tensor
        computation, cached in the barrier's own scratch arrays) and returns `nothing` as
        a signal that `compute_threshold!` must be called once per (R, z) pair to get the
        actual threshold -- D(z) has to be folded into the nonlinear reduction itself, not
        applied as a uniform post-hoc divisor (see `GridField.compute_delta_ell!`'s
        docstring for the derivation of why this distinction matters physically).
    Per-cell array thresholds run on the same device as `field`/`k_mag` when the barrier
    was `setup!` with a matching `to_device` (`DeformationBarrier`/`ESPTauBarrier`/
    `ODETableBarrier`); `compute_pp` downloads to CPU before the peak-scan/patch-claim
    step, since that part is inherently CPU-sequential regardless of barrier device.

  compute_threshold!(b, i, sigma_arr, R, Dz) -> AbstractArray{Float32,3}
    Only needs a method for barriers whose `compute_step!` returns `nothing` (see above).
    Called once per (R, z) pair, after `compute_step!` has been called for that R; uses
    the barrier's cached per-R state (e.g. the Ψ_ij tensor) plus `Dz` = D(z) to compute
    the actual per-cell threshold at that redshift, already including any redshift
    scaling -- the caller does not apply any further factor. No default method is
    provided; the caller only invokes it when `compute_step!` returned `nothing`.
    Returns a reference to the barrier's own scratch array (e.g. `b.dell_arr`), reused
    and overwritten on the next call -- consume the result before calling again (as the
    R/z loop in `compute_exceedance`/`compute_shoreline`/`compute_pp` does) or `copy()` it if a snapshot across
    calls is needed.

  barrier_name(b) -> String
    Human-readable label for logging.
"""
abstract type AbstractBarrier end

setup!(::AbstractBarrier, N::Int, L::Float64, sigma_arr::Vector{Float64}; to_device=identity) = nothing
reset!(::AbstractBarrier, r::Int, seed::Int) = nothing
barrier_name(::AbstractBarrier) = "unknown"

# ─── ConstantBarrier ─────────────────────────────────────────────────────────

"""
    ConstantBarrier()

Fixed collapse threshold δ_c = Δ_c = 1.686 at all scales and cells.
"""
struct ConstantBarrier <: AbstractBarrier end

barrier_name(::ConstantBarrier) = "constant"

compute_step!(::ConstantBarrier, field_cpu, k_cpu, norm, i, sigma_arr, R) = Float32(1.686)

# ─── STBarrier ───────────────────────────────────────────────────────────────

"""
    STBarrier()

Sheth-Tormen scale-dependent moving barrier B_ST(σ_R²).
Spatially uniform at each R step; caller applies 1/D(z) for redshift.
B_ST(s) = Δ_c √a [1 + b(s/aΔ_c²)^c], a=0.707, b=0.485, c=0.615.
"""
struct STBarrier <: AbstractBarrier end

barrier_name(::STBarrier) = "ST"

# Returns `nothing`, i.e. "call compute_threshold! once per (R, z)". The barrier CANNOT be
# evaluated without the redshift: delta_c appears inside the bracket of
#     B_ST(s) = sqrt(a) dc [1 + b (s/(a dc^2))^c]
# so the correct barrier at z uses dc -> dc(z) = Delta_c/D(z) throughout. Returning the z=0
# value and letting the caller divide by D(z) rescales the bracket too, which leaves the
# barrier up to 1.7x too high at z=5 and exactly right at z=0 -- the behaviour measured in
# results/comparison/total/README.txt before this was fixed (2026-10-17).
compute_step!(::STBarrier, field_cpu, k_cpu, norm, i, sigma_arr, R) = nothing

compute_threshold!(::STBarrier, i, sigma_arr, R, Dz::Float64) =
    Float32(st_barrier_z(sigma_arr[i]^2, Dz))

# ─── DiffusingBarrier ────────────────────────────────────────────────────────

"""
    DiffusingBarrier(D_B=0.41)

Per-cell stochastic barrier performing a random walk in variance space
(Maggiore & Riotto 2010, Paper II).
At each R step: B[x] += sqrt(2 D_B Δs) N(0,1), where Δs = σ²(R_i) - σ²(R_{i+1}).
D_B=0.41 matches the Sheth-Tormen calibration (a = 1/(1+D_B) = 0.707).

Warning: per-cell barrier noise dilutes the PNG signal by a^{7/2} in the
exponent. Useful for testing the Gaussian HMF; not recommended for n_NG/n_G.
"""
mutable struct DiffusingBarrier <: AbstractBarrier
    D_B::Float64
    arr::Array{Float32,3}      # the random walk ALONE, with no delta_c offset
    out::Array{Float32,3}      # delta_c(z) + walk, filled per (R, z) by compute_threshold!
    noise::Array{Float32,3}
    rng::MersenneTwister

    DiffusingBarrier(D_B::Float64=0.41) =
        new(D_B, Array{Float32}(undef,0,0,0), Array{Float32}(undef,0,0,0),
            Array{Float32}(undef,0,0,0), MersenneTwister(0))
end

barrier_name(b::DiffusingBarrier) = "diffusing(D_B=$(b.D_B))"

function setup!(b::DiffusingBarrier, N::Int, L::Float64, sigma_arr::Vector{Float64}; to_device=identity)
    # to_device accepted for interface uniformity (compute_pp calls setup! the same way
    # for every barrier) but ignored: the per-cell random walk is cheap (no FFT/eigenvalue
    # solve) and stays CPU-only.
    b.arr   = zeros(Float32, N, N, N)
    b.out   = Array{Float32}(undef, N, N, N)
    b.noise = Array{Float32}(undef, N, N, N)
end

function reset!(b::DiffusingBarrier, r::Int, seed::Int)
    fill!(b.arr, 0.0f0)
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
    return nothing      # needs the redshift; see compute_threshold! below
end

# B(x,z) = delta_c(z) + walk(x). Only the MEAN carries 1/D(z): the walk is an increment in
# variance space, which is measured in the same z=0 units as sigma_R, so dividing it by D(z)
# as well would inflate the per-cell scatter by 1/D (a factor 4.8 at z=5) and manufacture
# spurious early upcrossings in its low tail.
function compute_threshold!(b::DiffusingBarrier, i, sigma_arr, R, Dz::Float64)
    dcz = Float32(1.686 / Dz)
    @inbounds for k in eachindex(b.out)
        b.out[k] = dcz + b.arr[k]
    end
    return b.out
end

# ─── DeformationBarrier ──────────────────────────────────────────────────────

"""
    DeformationBarrier(factor=1.0)

Per-cell ellipsoidal collapse threshold from the local deformation tensor
eigenvalues (Sandvik et al. 2006; Maggiore & Riotto 2010 Paper II eq. 15).

At each R step, computes six irffts for Ψ_αβ(x) = IFFT[(kα kβ/k²) δ̂_R(k)],
solves the 3×3 eigenvalue problem per cell, and applies the asphericity formula:
  δ_ell = δ_c [1 + 0.2809(λ₂-λ₁)^1.3557 + 0.070(2λ₃-λ₂-λ₁)^1.41205]

where λ₁ ≤ λ₂ ≤ λ₃ are the ascending eigenvalues and δ_c = 1.686 * `factor`.
`factor` (default 1.0, the unmodified Sandvik threshold) is passed through to
`compute_delta_ell!` on every step; pass e.g. `DeformationBarrier(0.84)` to test a
rescaled threshold.

GPU-capable: `setup!(b, N, L, sigma_arr; to_device=CuArray)` allocates this barrier's
scratch arrays on device, so `compute_step!` runs the six-FFT tensor computation
(`compute_psi_tensor!`) and the per-cell Sandvik reduction (`compute_delta_ell!`) entirely
on GPU when `compute_pp`/`compute_shoreline` pass a matching device field. The eigenvalue solve
(`symmetric3x3_eigenvalues`) runs in Float32 on GPU rather than Float64 as on CPU; validated
in test/runtests.jl ("symmetric3x3_eigenvalues: Float32 vs Float64") to a worst-case 2.1e-5
relative error in δ_ell over 30665 realistic + adversarial (near-degenerate) matrices --
not a precision concern in practice.
"""
mutable struct DeformationBarrier <: AbstractBarrier
    factor::Float64
    kx_3d::AbstractArray{Float32,3}
    ky_3d::AbstractArray{Float32,3}
    kz_3d::AbstractArray{Float32,3}
    k_sq_3d::AbstractArray{Float32,3}
    psi_xx::AbstractArray{Float32,3}
    psi_yy::AbstractArray{Float32,3}
    psi_zz::AbstractArray{Float32,3}
    psi_xy::AbstractArray{Float32,3}
    psi_xz::AbstractArray{Float32,3}
    psi_yz::AbstractArray{Float32,3}
    psi_hat::AbstractArray{ComplexF32,3}
    work_hat::AbstractArray{ComplexF32,3}
    dell_arr::AbstractArray{Float32,3}
    tensor_plan

    function DeformationBarrier(factor::Float64=1.0)
        z  = Array{Float32}(undef, 0, 0, 0)
        zh = Array{ComplexF32}(undef, 0, 0, 0)
        new(factor, z, z, z, z, z, z, z, z, z, z, zh, zh, z, nothing)
    end
end

barrier_name(b::DeformationBarrier) = "deformation(factor=$(b.factor))"

function setup!(b::DeformationBarrier, N::Int, L::Float64, sigma_arr::Vector{Float64}; to_device=identity)
    k_mag, kx_3d, ky_3d, kz_3d = make_k_grids(N, L)
    b.kx_3d      = to_device(kx_3d)   # one-time CPU->device copy of the (small) k-grids
    b.ky_3d      = to_device(ky_3d)
    b.kz_3d      = to_device(kz_3d)
    b.k_sq_3d    = to_device(k_mag .^ 2f0)
    # similar(b.kx_3d, ...) allocates directly on b.kx_3d's device -- avoids a throwaway
    # N^3 CPU allocation for every scratch array (matters at N=512+: to_device(Array(undef,
    # N,N,N)) would allocate ~537 MB on CPU just to immediately copy and discard it).
    # b.kx_3d itself has the Fourier-space shape (N÷2+1,N,N); psi_*/dell_arr are
    # real-space (N,N,N), so the shape must be given explicitly.
    b.psi_xx     = similar(b.kx_3d, N, N, N)
    b.psi_yy     = similar(b.kx_3d, N, N, N)
    b.psi_zz     = similar(b.kx_3d, N, N, N)
    b.psi_xy     = similar(b.kx_3d, N, N, N)
    b.psi_xz     = similar(b.kx_3d, N, N, N)
    b.psi_yz     = similar(b.kx_3d, N, N, N)
    b.dell_arr   = similar(b.kx_3d, N, N, N)
    b.psi_hat    = similar(b.kx_3d, ComplexF32, N÷2+1, N, N)
    b.work_hat   = similar(b.kx_3d, ComplexF32, N÷2+1, N, N)
    b.tensor_plan = _make_irfft_plan(b.psi_hat, N)
end

function compute_step!(b::DeformationBarrier, field_cpu, k_cpu, norm, i, sigma_arr, R)
    compute_psi_tensor!(b.psi_xx, b.psi_yy, b.psi_zz, b.psi_xy, b.psi_xz, b.psi_yz,
                         b.work_hat, b.psi_hat, field_cpu, k_cpu,
                         b.kx_3d, b.ky_3d, b.kz_3d, b.k_sq_3d, R, norm, b.tensor_plan)
    return nothing
end

# Redshift-dependent reduction (see AbstractBarrier's docstring): reuses the Ψ_ij tensor
# cached by compute_step! above, folding Dz into the nonlinear Sandvik reduction itself
# rather than dividing the finished array by Dz -- see compute_delta_ell!'s docstring.
function compute_threshold!(b::DeformationBarrier, i, sigma_arr, R, Dz::Float64)
    compute_delta_ell!(b.dell_arr, b.psi_xx, b.psi_yy, b.psi_zz,
                        b.psi_xy, b.psi_xz, b.psi_yz; factor=b.factor, Dz=Dz)
    return b.dell_arr
end

# ─── ODETableBarrier ─────────────────────────────────────────────────────────

"""
    ODETableBarrier(factor=1.0)

Per-cell ellipsoidal collapse threshold from the closed-form fit to the BM96
ODE table `T(u,s)` (FRMF_project.md §6) --
`EllipsoidalCollapse.t_e2_fit`, fitted to the spherically-renormalized
production table (worst-case 1.25% error, exact at the spherical point; see
`t_e2_fit`'s and `_T_E2_FIT_COEFFS`'s docstrings). Replaces `DeformationBarrier`'s
Sandvik polynomial, which Sec 12.7 found less accurate against the same table
(mean ~2%, max ~8% in the core, typical-peak region; essentially unbiased,
not a systematic overestimate) than `t_e2_fit` (mean ~0.3%, max ~1.3%).

At each R step, computes six irffts for Ψ_αβ(x) = IFFT[(kα kβ/k²) δ̂_R(k)]
(identical to `DeformationBarrier` -- shares `compute_psi_tensor!`), solves
the 3×3 eigenvalue problem per cell, and applies:
  δ_ell = δ_c * T_fit(u, s),  u = (λ₂-λ₁)/δ_c,  s = (2λ₃-λ₂-λ₁)/δ_c

where λ₁ ≤ λ₂ ≤ λ₃ are the ascending eigenvalues and δ_c = 1.686 * `factor`.
`factor` (default 1.0) is forwarded to `compute_delta_ell_e2!` every step,
matching `DeformationBarrier(factor)`'s convention.

GPU-capable via the same mechanism as `DeformationBarrier`/`ESPTauBarrier`:
`setup!(b, N, L, sigma_arr; to_device=CuArray)` allocates this barrier's
scratch arrays on device, so `compute_step!` runs the six-FFT tensor
computation and the per-cell `T_fit` reduction entirely on GPU.
"""
mutable struct ODETableBarrier <: AbstractBarrier
    factor::Float64
    kx_3d::AbstractArray{Float32,3}
    ky_3d::AbstractArray{Float32,3}
    kz_3d::AbstractArray{Float32,3}
    k_sq_3d::AbstractArray{Float32,3}
    psi_xx::AbstractArray{Float32,3}
    psi_yy::AbstractArray{Float32,3}
    psi_zz::AbstractArray{Float32,3}
    psi_xy::AbstractArray{Float32,3}
    psi_xz::AbstractArray{Float32,3}
    psi_yz::AbstractArray{Float32,3}
    psi_hat::AbstractArray{ComplexF32,3}
    work_hat::AbstractArray{ComplexF32,3}
    dell_arr::AbstractArray{Float32,3}
    tensor_plan

    function ODETableBarrier(factor::Float64=1.0)
        z  = Array{Float32}(undef, 0, 0, 0)
        zh = Array{ComplexF32}(undef, 0, 0, 0)
        new(factor, z, z, z, z, z, z, z, z, z, z, zh, zh, z, nothing)
    end
end

barrier_name(b::ODETableBarrier) = "odetable(factor=$(b.factor))"

function setup!(b::ODETableBarrier, N::Int, L::Float64, sigma_arr::Vector{Float64}; to_device=identity)
    k_mag, kx_3d, ky_3d, kz_3d = make_k_grids(N, L)
    b.kx_3d      = to_device(kx_3d)
    b.ky_3d      = to_device(ky_3d)
    b.kz_3d      = to_device(kz_3d)
    b.k_sq_3d    = to_device(k_mag .^ 2f0)
    # similar(...) avoids a throwaway N^3 CPU allocation per scratch array -- see the
    # matching comment in DeformationBarrier.setup!.
    b.psi_xx     = similar(b.kx_3d, N, N, N)
    b.psi_yy     = similar(b.kx_3d, N, N, N)
    b.psi_zz     = similar(b.kx_3d, N, N, N)
    b.psi_xy     = similar(b.kx_3d, N, N, N)
    b.psi_xz     = similar(b.kx_3d, N, N, N)
    b.psi_yz     = similar(b.kx_3d, N, N, N)
    b.dell_arr   = similar(b.kx_3d, N, N, N)
    b.psi_hat    = similar(b.kx_3d, ComplexF32, N÷2+1, N, N)
    b.work_hat   = similar(b.kx_3d, ComplexF32, N÷2+1, N, N)
    b.tensor_plan = _make_irfft_plan(b.psi_hat, N)
end

function compute_step!(b::ODETableBarrier, field_cpu, k_cpu, norm, i, sigma_arr, R)
    compute_psi_tensor!(b.psi_xx, b.psi_yy, b.psi_zz, b.psi_xy, b.psi_xz, b.psi_yz,
                         b.work_hat, b.psi_hat, field_cpu, k_cpu,
                         b.kx_3d, b.ky_3d, b.kz_3d, b.k_sq_3d, R, norm, b.tensor_plan)
    return nothing
end

# Redshift-dependent reduction (see AbstractBarrier's docstring, and DeformationBarrier's
# compute_threshold! above): reuses the Ψ_ij tensor cached by compute_step!, folding Dz
# into the T_fit(u,s) lookup itself -- see compute_delta_ell_e2!'s docstring.
function compute_threshold!(b::ODETableBarrier, i, sigma_arr, R, Dz::Float64)
    compute_delta_ell_e2!(b.dell_arr, b.psi_xx, b.psi_yy, b.psi_zz,
                           b.psi_xy, b.psi_xz, b.psi_yz; factor=b.factor, Dz=Dz)
    return b.dell_arr
end

# ─── ESPTauBarrier ───────────────────────────────────────────────────────────

"""
    ESPTauBarrier(beta=0.5, factor=1.0)

Per-cell ESP-tau collapse threshold (Castorina, Paranjape, Hahn & Sheth 2016; FRMF_project.md §5.6). The
literature formula is

  B = delta_c + beta_tilde * sigma_0T * tau,   beta_tilde = beta * sqrt((1-gamma^2)/5)

where tau is a rotationally-invariant scalar built from the traceless part of the tidal
tensor Psi_ij, normalized so tau is chi(5)-distributed for a Gaussian field, and gamma is
the cross-correlation between the (top-hat-filtered) tidal tensor and a second,
Gaussian-filtered "shape tensor" used in the full peak-conditioned construction to
subtract the part of the shear already implied by the peak's own curvature.

FRMF's adopted ESPτ barrier (per FRMF_project.md: "No eigenvalue decomposition is needed --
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

`factor` is a pure barrier-height multiplier, exactly as in `DeformationBarrier` and
`ODETableBarrier`:
  B = factor * (Delta_c/D + beta*sqrt(3/2)*sqrt(tr[Psibar^2]))
so `ESPTauBarrier(0.5, 0.84)` rescales the whole threshold by 0.84 (the Sheth-Mo-Tormen
amplitude sqrt(a)=sqrt(0.707)=0.8408), matching the other ellipsoidal barriers.

Shares the six-FFT Psi_ij computation with `DeformationBarrier` via `compute_psi_tensor!`.

GPU-capable: `setup!(b, N, L, sigma_arr; to_device=CuArray)` allocates this barrier's
scratch arrays on device (same mechanism as `DeformationBarrier`) -- `compute_esptau_threshold!`
is pure elementwise arithmetic (no eigenvalue solve), the simplest of the barrier
reductions to run on GPU.
"""
mutable struct ESPTauBarrier <: AbstractBarrier
    beta::Float64
    factor::Float64
    kx_3d::AbstractArray{Float32,3}
    ky_3d::AbstractArray{Float32,3}
    kz_3d::AbstractArray{Float32,3}
    k_sq_3d::AbstractArray{Float32,3}
    psi_xx::AbstractArray{Float32,3}
    psi_yy::AbstractArray{Float32,3}
    psi_zz::AbstractArray{Float32,3}
    psi_xy::AbstractArray{Float32,3}
    psi_xz::AbstractArray{Float32,3}
    psi_yz::AbstractArray{Float32,3}
    psi_hat::AbstractArray{ComplexF32,3}
    work_hat::AbstractArray{ComplexF32,3}
    thr_arr::AbstractArray{Float32,3}
    tensor_plan

    function ESPTauBarrier(beta::Float64=0.5, factor::Float64=1.0)
        z  = Array{Float32}(undef, 0, 0, 0)
        zh = Array{ComplexF32}(undef, 0, 0, 0)
        new(beta, factor, z, z, z, z, z, z, z, z, z, z, zh, zh, z, nothing)
    end
end

barrier_name(b::ESPTauBarrier) = "esptau(beta=$(b.beta), factor=$(b.factor))"

function setup!(b::ESPTauBarrier, N::Int, L::Float64, sigma_arr::Vector{Float64}; to_device=identity)
    k_mag, kx_3d, ky_3d, kz_3d = make_k_grids(N, L)
    b.kx_3d    = to_device(kx_3d)
    b.ky_3d    = to_device(ky_3d)
    b.kz_3d    = to_device(kz_3d)
    b.k_sq_3d  = to_device(k_mag .^ 2f0)
    # similar(...) avoids a throwaway N^3 CPU allocation per scratch array -- see the
    # matching comment in DeformationBarrier.setup!. b.kx_3d has the Fourier-space shape
    # (N÷2+1,N,N); psi_*/thr_arr are real-space (N,N,N), so shape must be given explicitly.
    b.psi_xx   = similar(b.kx_3d, N, N, N)
    b.psi_yy   = similar(b.kx_3d, N, N, N)
    b.psi_zz   = similar(b.kx_3d, N, N, N)
    b.psi_xy   = similar(b.kx_3d, N, N, N)
    b.psi_xz   = similar(b.kx_3d, N, N, N)
    b.psi_yz   = similar(b.kx_3d, N, N, N)
    b.thr_arr  = similar(b.kx_3d, N, N, N)
    b.psi_hat  = similar(b.kx_3d, ComplexF32, N÷2+1, N, N)
    b.work_hat = similar(b.kx_3d, ComplexF32, N÷2+1, N, N)
    b.tensor_plan = _make_irfft_plan(b.psi_hat, N)
end

function compute_step!(b::ESPTauBarrier, field_cpu, k_cpu, norm, i, sigma_arr, R)
    compute_psi_tensor!(b.psi_xx, b.psi_yy, b.psi_zz, b.psi_xy, b.psi_xz, b.psi_yz,
                         b.work_hat, b.psi_hat, field_cpu, k_cpu,
                         b.kx_3d, b.ky_3d, b.kz_3d, b.k_sq_3d, R, norm, b.tensor_plan)
    return nothing
end

# Redshift-dependent reduction (see AbstractBarrier's docstring): reuses the Ψ_ij tensor
# cached by compute_step! above -- see compute_esptau_threshold!'s docstring for why Dz
# multiplies the shear term rather than dividing the whole result.
function compute_threshold!(b::ESPTauBarrier, i, sigma_arr, R, Dz::Float64)
    compute_esptau_threshold!(b.thr_arr, b.psi_xx, b.psi_yy, b.psi_zz,
                               b.psi_xy, b.psi_xz, b.psi_yz; beta=b.beta, factor=b.factor, Dz=Dz)
    return b.thr_arr
end

end # module Barrier
