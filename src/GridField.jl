module GridField

using FFTW
using LinearAlgebra: mul!
using Random: MersenneTwister
using LoopVectorization: @tturbo
using ..PowerSpectrum: power_spectrum, tophat_window, poisson_kernel
using ..EllipsoidalCollapse: _t_e2_fit_scalar

export make_k_grid, make_k_grids, generate_field, smooth_field, smooth_field_into!,
       exceedance_fraction, generate_ng_field, generate_fk_field,
       measure_skewness, measure_rms,
       shore_update!, shore_update_barrier!, st_barrier, st_barrier_z,
       apply_tophat_window!, symmetric3x3_eigenvalues, compute_delta_ell!,
       compute_delta_ell_e2!,
       compute_psi_tensor!, compute_esptau_threshold!

# CPU arrays: FFTW.MEASURE for best throughput. GPU arrays: no flags kwarg (cuFFT/rocFFT).
# Shared by Barrier.jl (DeformationBarrier/ESPTauBarrier) and PeakPatch.jl (compute_pp);
# not exported (internal), accessed via qualified `..GridField._make_irfft_plan`.
_make_irfft_plan(w::Array{ComplexF32}, N) = plan_irfft(w, N; flags=FFTW.MEASURE)
_make_irfft_plan(w::AbstractArray, N)     = plan_irfft(w, N)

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
    make_k_grids(N, L) -> (k_mag, kx_3d, ky_3d, kz_3d)

Like `make_k_grid` but also returns the three component grids kx, ky, kz as full
Float32 arrays of shape (N÷2+1, N, N). Used by `DeformationBarrier` to form the deformation
tensor projections k_i k_j / k².
"""
function make_k_grids(N::Int, L::Float64)
    dk  = 2π / L
    kx1 = Float32.(rfftfreq(N, N) .* dk)  # length N÷2+1
    ky1 = Float32.(fftfreq(N, N)  .* dk)  # length N
    kz1 = Float32.(fftfreq(N, N)  .* dk)  # length N
    Nx  = N ÷ 2 + 1
    kx_3d = Array{Float32}(undef, Nx, N, N)
    ky_3d = Array{Float32}(undef, Nx, N, N)
    kz_3d = Array{Float32}(undef, Nx, N, N)
    @inbounds for iz in 1:N, iy in 1:N, ix in 1:Nx
        kx_3d[ix, iy, iz] = kx1[ix]
        ky_3d[ix, iy, iz] = ky1[iy]
        kz_3d[ix, iy, iz] = kz1[iz]
    end
    k_mag = sqrt.(kx_3d.^2 .+ ky_3d.^2 .+ kz_3d.^2)
    return k_mag, kx_3d, ky_3d, kz_3d
end

"""
    apply_tophat_window!(work_hat, delta_hat, k_mag, R)

Fill `work_hat` with the top-hat filtered Fourier field δ̂_R(k) = δ̂(k) W(|k|R),
without performing the irfft. Used by `DeformationBarrier` after `smooth_field_into!` has
consumed work_hat, to restore δ̂_R for the deformation tensor projections.
"""
function apply_tophat_window!(work_hat::Array{ComplexF32,3},
                               delta_hat::Array{ComplexF32,3},
                               k_mag::Array{Float32,3},
                               R::Float64)
    R_f32 = Float32(R)
    @inbounds Threads.@threads :static for i in eachindex(k_mag)
        work_hat[i] = delta_hat[i] * _tophat_w32(k_mag[i] * R_f32)
    end
end

# GPU path: no LUT; direct _tophat_w32 per element via broadcast fusion into one kernel
# (mirrors smooth_field_into!'s AbstractArray method).
function apply_tophat_window!(work_hat::AbstractArray, delta_hat::AbstractArray,
                               k_mag::AbstractArray, R::Float64)
    R_f32 = Float32(R)
    @. work_hat = delta_hat * _tophat_w32(k_mag * R_f32)
end

"""
    symmetric3x3_eigenvalues(a11, a22, a33, a12, a13, a23) -> (λ1, λ2, λ3)

Analytical eigenvalues of a real symmetric 3×3 matrix, in ascending order λ1 ≤ λ2 ≤ λ3.
Uses the standard Cardano-based formula. Generic over `T<:AbstractFloat`: all constants
are `T`-typed so a `Float32` call stays in Float32 throughout (no silent promotion to
Float64 from a bare literal like `3.0`) -- needed for the GPU broadcast path
(`compute_delta_ell!`'s `AbstractArray` method), where Float64 throughput is often much
lower than Float32. The CPU reduction (`compute_delta_ell!`'s `Array` method) still
explicitly converts to Float64 before calling this, for maximum accuracy at negligible
CPU cost; test/runtests.jl's "symmetric3x3_eigenvalues: Float32 vs Float64" testset
verifies Float32 matches Float64 to <1e-4 relative error in the downstream δ_ell (worst
case over 20000 random + adversarial near-degenerate matrices), so the GPU path's Float32
solve is not a precision regression in practice.
"""
@inline function symmetric3x3_eigenvalues(a11::T, a22::T, a33::T,
                                            a12::T, a13::T, a23::T) where {T<:AbstractFloat}
    tr = a11 + a22 + a33
    q  = tr / T(3)

    # Shift B = A - q*I; compute half-Frobenius norm p of B
    b11 = a11 - q;  b22 = a22 - q;  b33 = a33 - q
    p2  = (b11^2 + b22^2 + b33^2 + T(2)*(a12^2 + a13^2 + a23^2)) / T(6)
    p   = sqrt(p2)

    if p < T(1e-10) * (abs(a11) + abs(a22) + abs(a33) + T(1e-30))
        # Nearly diagonal: sort the diagonal entries directly
        λ1 = min(a11, a22, a33)
        λ3 = max(a11, a22, a33)
        λ2 = tr - λ1 - λ3
        return λ1, λ2, λ3
    end

    # r = det(B/p) / 2, clamped to [-1, 1] to guard against rounding
    detB = b11*(b22*b33 - a23^2) - a12*(a12*b33 - a23*a13) + a13*(a12*a23 - b22*a13)
    r    = clamp(detB / (T(2) * p^3), T(-1), T(1))

    # Eigenvalues of B/p are 2cos(φ), 2cos(φ+2π/3), 2cos(φ+4π/3)
    phi = acos(r) / T(3)
    λa  = q + 2p * cos(phi)
    λb  = q + 2p * cos(phi + T(2π/3))
    λc  = q + 2p * cos(phi + T(4π/3))

    λ1 = min(λa, λb, λc)
    λ3 = max(λa, λb, λc)
    λ2 = tr - λ1 - λ3   # use trace identity for numerical stability
    return λ1, λ2, λ3
end

"""
    compute_delta_ell!(delta_ell, psi_xx, psi_yy, psi_zz, psi_xy, psi_xz, psi_yz; factor=1.0, Dz=1.0)

Compute the per-cell ellipsoidal collapse threshold δ_ell(x) from the six
real-space deformation tensor components. Uses the Sandvik et al. (2006)
formula (cited in Maggiore & Riotto 2010 Paper II eq. 15):

  δ_ell = (δ_c/Dz) [1 + 0.2809 (Dz(λ₂-λ₁))^1.3557 + 0.070 (Dz(2λ₃-λ₂-λ₁))^1.41205]

where λ₁ ≤ λ₂ ≤ λ₃ are the ascending eigenvalues of Ψ_ij(x) (computed from the
z=0-extrapolated field passed in), δ_c = 1.686 * factor, and `Dz` = D(z) is the linear
growth factor at the redshift being evaluated (default 1.0 = z=0, reducing to the
original z-independent formula). `factor` rescales the spherical-collapse threshold
(default 1.0 = unmodified Δc=1.686); passed through from `DeformationBarrier.factor`.
The spherical limit λ₁=λ₂=λ₃ gives δ_ell = δ_c/Dz (both corrections vanish), independent
of the common eigenvalue's magnitude.

**Why Dz multiplies the shape terms, not just the prefactor** (FRMF_project.md §3.6
derives this explicitly for the ODE-table barrier; the same argument applies here since
both formulas are nonlinear, non-homogeneous-degree-1 functions of raw, dimensional
eigenvalue differences): (λ₂-λ₁) etc. are z=0-extrapolated quantities. The *physical*
value of these differences at redshift z is `Dz*(λ₂-λ₁)`, and the ellipsoidal collapse
threshold (a fixed function of the *physical* shape at the epoch being probed, by EdS
self-similarity) must be evaluated using that physical value, not the z=0-extrapolated
one. Passing `Dz` only as a uniform divisor of the whole bracket (as an earlier version of
this function did) is exact at Dz=1 but wrong at any other z, since `x -> x^1.3557` is not
homogeneous of degree 1 -- this was a real bug (silently inflating the barrier at z>0,
worse at higher z) fixed by moving Dz inside the fractional powers.

Dominates `DeformationBarrier`'s per-step cost (~85% of wall time at N=512, unthreaded);
parallelized with `Threads.@threads` — embarrassingly parallel, each cell writes only its
own `delta_ell[i]` and `symmetric3x3_eigenvalues` is a pure allocation-free function.

`oblate`/`prolate` are clamped to >= 0 before the fractional-power exponentiation: they
are >= 0 by the ascending-order guarantee λ1<=λ2<=λ3 in exact arithmetic, but roundoff can
push one very slightly negative in near-degenerate cases (found empirically while
validating the GPU/Float32 path -- `x^1.3557` for `x` a tiny negative Float32/Float64
throws a DomainError, since a non-integer power of a negative real is complex).
"""
function compute_delta_ell!(delta_ell::Array{Float32,3},
                              psi_xx::Array{Float32,3}, psi_yy::Array{Float32,3},
                              psi_zz::Array{Float32,3}, psi_xy::Array{Float32,3},
                              psi_xz::Array{Float32,3}, psi_yz::Array{Float32,3};
                              factor::Float64=1.0, Dz::Float64=1.0)
    Δc = 1.686 * factor
    @inbounds Threads.@threads :static for i in eachindex(delta_ell)
        delta_ell[i] = Float32(_delta_ell_scalar(
            Float64(psi_xx[i]), Float64(psi_yy[i]), Float64(psi_zz[i]),
            Float64(psi_xy[i]), Float64(psi_xz[i]), Float64(psi_yz[i]), Δc, Dz
        ))
    end
end

# Scalar Sandvik formula shared by compute_delta_ell!'s CPU (Float64-accumulated, per-cell
# threaded loop) and GPU (Float32-throughout, broadcast) methods -- keeps the two paths
# from silently drifting apart. Pure/allocation-free, so it also broadcasts on GPU.
@inline function _delta_ell_scalar(a11::T, a22::T, a33::T, a12::T, a13::T, a23::T,
                                    Δc::T, Dz::T) where {T<:AbstractFloat}
    λ1, λ2, λ3 = symmetric3x3_eigenvalues(a11, a22, a33, a12, a13, a23)
    oblate  = max(λ2 - λ1, zero(T)) * Dz
    prolate = max(2λ3 - λ2 - λ1, zero(T)) * Dz
    return (Δc/Dz) * (1 + T(0.2809) * oblate^T(1.3557) + T(0.070) * prolate^T(1.41205))
end

# GPU path: Float32 throughout (validated against the CPU Float64 path in
# test/runtests.jl's "symmetric3x3_eigenvalues: Float32 vs Float64" -- worst-case relative
# error 2.1e-5 in δ_ell over 30665 matrices including near-degenerate adversarial cases).
function compute_delta_ell!(delta_ell::AbstractArray,
                              psi_xx::AbstractArray, psi_yy::AbstractArray,
                              psi_zz::AbstractArray, psi_xy::AbstractArray,
                              psi_xz::AbstractArray, psi_yz::AbstractArray;
                              factor::Float64=1.0, Dz::Float64=1.0)
    Δc = Float32(1.686 * factor)
    Dz32 = Float32(Dz)
    @. delta_ell = _delta_ell_scalar(psi_xx, psi_yy, psi_zz, psi_xy, psi_xz, psi_yz, Δc, Dz32)
end

"""
    compute_delta_ell_e2!(delta_ell, psi_xx, psi_yy, psi_zz, psi_xy, psi_xz, psi_yz; factor=1.0, Dz=1.0)

`ODETableBarrier`'s per-cell ellipsoidal collapse threshold, using the closed-form
fit `EllipsoidalCollapse.t_e2_fit` to the BM96 ODE table `T(u,s)` (Sec 3.6,
Sec 12.7) in place of `compute_delta_ell!`'s Sandvik polynomial:

  δ_ell = (δ_c/Dz) * T_fit(u, s),  u = Dz(λ₂-λ₁)/δ_c,  s = Dz(2λ₃-λ₂-λ₁)/δ_c

with λ₁ ≤ λ₂ ≤ λ₃ the ascending eigenvalues of Ψ_ij(x) (computed from the z=0-extrapolated
field passed in), δ_c = 1.686 * `factor`, and `Dz` = D(z) the linear growth factor at the
redshift being evaluated (default 1.0 = z=0, reducing to the original z-independent
formula) -- this is exactly the z-dependent condition FRMF_project.md §3.6 derives (the
`u,s` arguments to `T` there are explicitly `D(z)*v/δ_c`, `D(z)*w/δ_c`, not the raw z=0
ratios), see `compute_delta_ell!`'s docstring for why Dz must multiply the shape terms
rather than only divide the final output. Same structure as `compute_delta_ell!` (same six
real-space tensor components, same `Threads.@threads`/broadcast CPU-GPU split) -- only the
per-cell reduction differs, so `ODETableBarrier` otherwise mirrors
`DeformationBarrier` exactly.
"""
function compute_delta_ell_e2!(delta_ell::Array{Float32,3},
                                 psi_xx::Array{Float32,3}, psi_yy::Array{Float32,3},
                                 psi_zz::Array{Float32,3}, psi_xy::Array{Float32,3},
                                 psi_xz::Array{Float32,3}, psi_yz::Array{Float32,3};
                                 factor::Float64=1.0, Dz::Float64=1.0)
    Δc = 1.686                      # the physical threshold; `factor` scales the height only
    @inbounds Threads.@threads :static for i in eachindex(delta_ell)
        delta_ell[i] = Float32(_delta_ell_e2_scalar(
            Float64(psi_xx[i]), Float64(psi_yy[i]), Float64(psi_zz[i]),
            Float64(psi_xy[i]), Float64(psi_xz[i]), Float64(psi_yz[i]), Δc, Dz, factor
        ))
    end
end

# Scalar T_fit-based reduction shared by compute_delta_ell_e2!'s CPU (Float64-accumulated)
# and GPU (Float32-throughout) methods -- mirrors _delta_ell_scalar's structure exactly.
# `factor` is a pure barrier-HEIGHT multiplier:  B = factor * (Delta_c/D) * T(u,s), with u and s
# always normalised by the physical Delta_c = 1.686.
#
# It used to be applied by substituting Delta_c -> factor*Delta_c everywhere, which also rescaled
# u and s and so queried the table at a DIFFERENT SHAPE than the cell actually has. Since T grows
# with u,s that partly cancelled the prefactor, leaving factor=0.84 worth only 0.862 at z=5 and
# 0.940 at z=0 -- a redshift-dependent net effect, because u,s carry D(z). That conflates a
# calibration choice with the ellipsoid's geometry and makes `factor` uninterpretable.
#
# The Sheth-Mo-Tormen calibration this factor represents is an amplitude rescale of the whole
# barrier (their sqrt(a) with a=0.707, i.e. 0.8408 -- the origin of "0.84"), so the amplitude is
# where it belongs. This also makes ODETableBarrier(f) and DeformationBarrier(f) mean the same
# thing, the latter having always been a clean amplitude factor (its shape terms are raw
# eigenvalue combinations, not Delta_c-normalised). factor=1.0 is unaffected either way.
@inline function _delta_ell_e2_scalar(a11::T, a22::T, a33::T, a12::T, a13::T, a23::T,
                                       Δc::T, Dz::T, factor::T) where {T<:AbstractFloat}
    λ1, λ2, λ3 = symmetric3x3_eigenvalues(a11, a22, a33, a12, a13, a23)
    u = Dz * (λ2 - λ1) / Δc
    s = Dz * (2λ3 - λ2 - λ1) / Δc
    return factor * (Δc/Dz) * _t_e2_fit_scalar(u, s)
end

function compute_delta_ell_e2!(delta_ell::AbstractArray,
                                 psi_xx::AbstractArray, psi_yy::AbstractArray,
                                 psi_zz::AbstractArray, psi_xy::AbstractArray,
                                 psi_xz::AbstractArray, psi_yz::AbstractArray;
                                 factor::Float64=1.0, Dz::Float64=1.0)
    Δc = Float32(1.686)
    Dz32 = Float32(Dz)
    f32 = Float32(factor)
    @. delta_ell = _delta_ell_e2_scalar(psi_xx, psi_yy, psi_zz, psi_xy, psi_xz, psi_yz,
                                        Δc, Dz32, f32)
end

"""
    compute_psi_tensor!(psi_xx, psi_yy, psi_zz, psi_xy, psi_xz, psi_yz,
                         work_hat, psi_hat, field_hat, k_mag, kx_3d, ky_3d, kz_3d, k_sq_3d,
                         R, norm, tensor_plan)

Compute the six real-space deformation tensor components at smoothing scale R:
  Psi_ab(x) = IFFT[(k_a k_b / k^2) delta_hat_R(k)] * norm,  delta_hat_R(k) = delta_hat(k) W(kR)
k=0 mode is zero (guarded division by k_sq_3d). Shared by `DeformationBarrier` (Sandvik eigenvalue polynomial) and `ESPTauBarrier` (trace-free quadratic
invariant) -- both need the identical six-FFT tensor computation; only the downstream
per-cell reduction of the six components differs.

Caller must pre-allocate all six `psi_*` output arrays and the scratch buffers `work_hat`,
`psi_hat` (shape N÷2+1 x N x N), plus `tensor_plan = plan_irfft(psi_hat, N; flags=MEASURE)`.
"""
function compute_psi_tensor!(psi_xx::Array{Float32,3}, psi_yy::Array{Float32,3},
                              psi_zz::Array{Float32,3}, psi_xy::Array{Float32,3},
                              psi_xz::Array{Float32,3}, psi_yz::Array{Float32,3},
                              work_hat::Array{ComplexF32,3}, psi_hat::Array{ComplexF32,3},
                              field_hat::Array{ComplexF32,3}, k_mag::Array{Float32,3},
                              kx_3d::Array{Float32,3}, ky_3d::Array{Float32,3},
                              kz_3d::Array{Float32,3}, k_sq_3d::Array{Float32,3},
                              R::Float64, norm::Float32, tensor_plan)
    apply_tophat_window!(work_hat, field_hat, k_mag, R)
    for (psi_out, ka, kb) in (
            (psi_xx, kx_3d, kx_3d), (psi_yy, ky_3d, ky_3d), (psi_zz, kz_3d, kz_3d),
            (psi_xy, kx_3d, ky_3d), (psi_xz, kx_3d, kz_3d), (psi_yz, ky_3d, kz_3d))
        @inbounds Threads.@threads :static for ii in eachindex(psi_hat)
            k2 = k_sq_3d[ii]
            psi_hat[ii] = k2 > 0f0 ? (ka[ii] * kb[ii] / k2) * work_hat[ii] : zero(ComplexF32)
        end
        mul!(psi_out, tensor_plan, psi_hat)
        psi_out .*= norm
    end
    return nothing
end

# GPU path: same six-FFT structure, k-space projection multiply fused into one broadcast
# kernel per component instead of Threads.@threads (mirrors smooth_field_into!'s GPU
# method). `ifelse` is used instead of a branch: CUDA/ROCm compile branchless per-element
# select far better than a data-dependent conditional; the discarded (k2>0f0 false) branch
# may transiently be 0/0=NaN at the k=0 mode (ka=kb=0 there) but ifelse always evaluates
# both arguments and simply never returns that one, so no NaN reaches psi_hat.
function compute_psi_tensor!(psi_xx::AbstractArray, psi_yy::AbstractArray,
                              psi_zz::AbstractArray, psi_xy::AbstractArray,
                              psi_xz::AbstractArray, psi_yz::AbstractArray,
                              work_hat::AbstractArray, psi_hat::AbstractArray,
                              field_hat::AbstractArray, k_mag::AbstractArray,
                              kx_3d::AbstractArray, ky_3d::AbstractArray,
                              kz_3d::AbstractArray, k_sq_3d::AbstractArray,
                              R::Float64, norm::Float32, tensor_plan)
    apply_tophat_window!(work_hat, field_hat, k_mag, R)
    for (psi_out, ka, kb) in (
            (psi_xx, kx_3d, kx_3d), (psi_yy, ky_3d, ky_3d), (psi_zz, kz_3d, kz_3d),
            (psi_xy, kx_3d, ky_3d), (psi_xz, kx_3d, kz_3d), (psi_yz, ky_3d, kz_3d))
        @. psi_hat = ifelse(k_sq_3d > 0f0, (ka * kb / k_sq_3d) * work_hat, zero(ComplexF32))
        mul!(psi_out, tensor_plan, psi_hat)
        psi_out .*= norm
    end
    return nothing
end

"""
    compute_esptau_threshold!(thr, psi_xx, psi_yy, psi_zz, psi_xy, psi_xz, psi_yz; beta=0.5, factor=1.0, Dz=1.0)

Per-cell ESP-tau collapse threshold (Castorina, Paranjape, Hahn & Sheth 2016; FRMF's
gamma=0 simplification -- see FRMF_project.md Section 3.5 "ESPtau shear scalar" and
`Barrier.ESPTauBarrier`'s docstring for the derivation):

  B(x) = factor * (Delta_c/Dz + beta*sqrt(3/2) * sqrt(tr[Psibar_ij(x) Psibar_ij(x)]))

where Psibar_ij = Psi_ij - (delta/3) delta_ij is the traceless part of the deformation
tensor (computed from the z=0-extrapolated field passed in) and delta = psi_xx+psi_yy+psi_zz
(trace identity, Section 3.4 -- no separate delta_R array needed). Delta_c = 1.686 is the
fixed EdS constant and `Dz` = D(z) is the linear growth factor at the redshift being
evaluated (default 1.0 = z=0).

**Why `Dz` appears on the Delta_c term only, unlike `compute_delta_ell!`** (fixed
2026-10-10; this is the subtle one). The physical barrier at redshift z is

  B_phys = Delta_c + beta*sqrt(3/2) * tau_phys,   tau_phys = Dz * tau_0

since `tr[Psibar^2]` is built from z=0-extrapolated components and grows linearly. But the
caller compares B against the **z=0** field delta_R, not against the physical field, so the
whole barrier must be converted to z=0 units by dividing by Dz:

  B = B_phys / Dz = Delta_c/Dz + beta*sqrt(3/2) * tau_0

and the `Dz` on the shear term cancels, **because that term is linear (degree 1) in the
field**. A previous version divided only Delta_c by Dz while leaving the shear term at its
physical value `Dz * tau_0`, i.e. the two terms of the same barrier were carried in
different units; the shear term was then too small by a factor Dz (2.0x at z=1.5, 4.7x at
z=5), lowering the barrier and inflating the high-z mass function.

This is exactly the opposite of `compute_delta_ell!`/`compute_delta_ell_e2!`, where the
shape terms go as `x^1.3557` and so are NOT homogeneous of degree 1 -- there the `Dz`
inside genuinely survives the `1/Dz` outside. The 2026-08-24 redshift fix was about that
non-homogeneity, and the same edit was applied here, where it should have been a no-op.
Before the fix the error happened to cancel most of the peak-patch method's own redshift drift, which
made `ESPTauBarrier` look misleadingly well-behaved.

tr[Psibar^2] is clamped to >= 0 before the sqrt to guard against floating-point
round-off in the near-isotropic (spherical) limit, where it should be exactly zero.
"""
function compute_esptau_threshold!(thr::Array{Float32,3},
                                    psi_xx::Array{Float32,3}, psi_yy::Array{Float32,3},
                                    psi_zz::Array{Float32,3}, psi_xy::Array{Float32,3},
                                    psi_xz::Array{Float32,3}, psi_yz::Array{Float32,3};
                                    beta::Float64=0.5, factor::Float64=1.0, Dz::Float64=1.0)
    c   = Float32(beta * sqrt(1.5))
    Δc  = 1.686f0
    Dz32 = Float32(Dz)
    f32  = Float32(factor)
    @inbounds Threads.@threads :static for i in eachindex(thr)
        delta   = psi_xx[i] + psi_yy[i] + psi_zz[i]
        tr_psi2 = psi_xx[i]^2 + psi_yy[i]^2 + psi_zz[i]^2 +
                  2f0 * (psi_xy[i]^2 + psi_xz[i]^2 + psi_yz[i]^2)
        tr_psibar2 = max(tr_psi2 - delta^2 / 3f0, 0f0)
        thr[i] = f32 * (Δc/Dz32 + c * sqrt(tr_psibar2))
    end
end

# GPU path: pure elementwise arithmetic, fuses into a single broadcast kernel -- no
# per-cell branching or eigenvalue solve at all, the simplest of the three barrier
# reductions to run on GPU.
function compute_esptau_threshold!(thr::AbstractArray,
                                    psi_xx::AbstractArray, psi_yy::AbstractArray,
                                    psi_zz::AbstractArray, psi_xy::AbstractArray,
                                    psi_xz::AbstractArray, psi_yz::AbstractArray;
                                    beta::Float64=0.5, factor::Float64=1.0, Dz::Float64=1.0)
    c  = Float32(beta * sqrt(1.5))
    Δc = 1.686f0
    Dz32 = Float32(Dz)
    f32 = Float32(factor)
    @. thr = f32 * (Δc/Dz32 + c * sqrt(max(psi_xx^2 + psi_yy^2 + psi_zz^2 +
                                2f0*(psi_xy^2 + psi_xz^2 + psi_yz^2) -
                                (psi_xx + psi_yy + psi_zz)^2 / 3f0, 0f0)))
end

# O(1) linear interpolation in a linear-x spaced LUT, Float32 throughout.
# x_lo: value at index 1 (pass 0f0 when LUT starts at zero).
@inline function _linx_interp(x_lo::Float32, x_step::Float32, vals::Vector{Float32}, x::Float32)
    j = floor(Int, (x - x_lo) / x_step) + 1
    j = clamp(j, 1, length(vals) - 1)
    t = (x - x_lo) / x_step - Float32(j - 1)
    return vals[j] + t * (vals[j+1] - vals[j])
end

# GPU-compatible Float32 top-hat kernel. Called per-element via broadcast in the GPU path;
# sin/cos are hardware-native on CUDA/ROCm so no LUT is needed.
@inline function _tophat_w32(x::Float32)
    x < 1f-3 ? 1f0 - x*x/10f0 : 3f0*(sin(x) - x*cos(x)) / (x*x*x)
end

"""
    generate_field(N, L, A, cosmo; seed=42, anti=false) -> (delta_hat, norm_factor, k_mag)

Gaussian random density field in Fourier space (ComplexF32, shape N÷2+1 × N × N).

Pipeline:
  η(x) ~ N(0,1) Float32  →  rfft  →  η̂(k) ComplexF32  →  ×√P(k)  →  δ̂(k)

k=0 mode set to zero (zero mean). Apply `norm_factor = N^{3/2}/L^{3/2}` after irfft
to recover δ(x) with Var[δ_R] = σ_R². Also returns k_mag (Float32) to avoid
recomputing it in the caller.

Set `anti=true` to return the paired anti-field −δ̂ (§5B.2).
"""
function generate_field(N::Int, L::Float64, A::Float64, cosmo; seed::Int=42, anti::Bool=false)
    rng = MersenneTwister(seed)
    eta = randn(rng, Float32, N, N, N)
    delta_hat = rfft(eta)                  # ComplexF32, shape (N÷2+1, N, N)
    k_mag, _ = make_k_grid(N, L)          # Float32, shape (N÷2+1, N, N)

    # 1-D linear-k LUT for sqrt(P(k)): 10_000 points over [k_min, sqrt(3)*k_nyq], <1e-4 rel error.
    k_lo_f32   = Float32(2π / L)
    k_hi_f32   = Float32(sqrt(3.0) * (π * N / L))
    k_step_f32 = (k_hi_f32 - k_lo_f32) / 9_999f0
    sqrt_pk_lut = Vector{Float32}(undef, 10_000)
    for j in 1:10_000
        sqrt_pk_lut[j] = Float32(sqrt(power_spectrum(Float64(k_lo_f32 + (j-1) * k_step_f32), A, cosmo)))
    end
    @inbounds Threads.@threads :static for i in 1:length(k_mag)
        k = k_mag[i]   # Float32, no conversion needed
        if k > 0f0
            delta_hat[i] *= _linx_interp(k_lo_f32, k_step_f32, sqrt_pk_lut, k)
        else
            delta_hat[i] = zero(ComplexF32)
        end
    end

    norm_factor = Float32(Float64(N)^1.5 / L^1.5)
    return anti ? (-delta_hat, norm_factor, k_mag) : (delta_hat, norm_factor, k_mag)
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
    # 1-D linear-x LUT for tophat_window(k*R): 10_000 points over [0, sqrt(3)*k_nyq*R].
    # k_mag[end,1,1] = k_nyq from rfftfreq layout (kx_max, ky=0, kz=0).
    k_nyq  = k_mag[end, 1, 1]   # Float32
    x_step = Float32(sqrt(3.0)) * k_nyq * Float32(R) / 9_999f0
    tophat_lut = Vector{Float32}(undef, 10_000)
    tophat_lut[1] = 1.0f0
    for j in 2:10_000
        tophat_lut[j] = Float32(tophat_window(Float64((j-1) * x_step)))
    end
    R_f32 = Float32(R)
    @inbounds Threads.@threads :static for i in 1:length(k_mag)
        work_hat[i] = delta_hat[i] * _linx_interp(0f0, x_step, tophat_lut, k_mag[i] * R_f32)
    end
    mul!(delta_R, irfft_plan, work_hat)   # in-place IFFT: no allocation
    delta_R .*= norm_factor
    return delta_R
end

# GPU path: no LUT; direct _tophat_w32 per element via broadcast fusion into one kernel.
function smooth_field_into!(delta_R::AbstractArray, work_hat::AbstractArray,
                             delta_hat::AbstractArray, k_mag::AbstractArray,
                             R::Float64, N::Int, norm_factor::Float32, irfft_plan)
    R_f32 = Float32(R)
    @. work_hat = delta_hat * _tophat_w32(k_mag * R_f32)
    mul!(delta_R, irfft_plan, work_hat)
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

# Zero-pad rfft output from N³ → (2N)³ grid (band-limited upsampling).
# Per-dimension (source range, destination range, weight) tables shared by _zeropad_rfft and
# _truncate_rfft.
#
# Zero-padding to (2N)^3 is band-limited upsampling, and the Nyquist plane needs care: on the
# N grid a single coefficient stands for BOTH +N/2 and -N/2 (they are indistinguishable at
# integer samples), but on the 2N grid they are separate modes. Sending the whole coefficient
# to one of them leaves the upsampled field complex at the half-integer points, and dropping
# it loses that plane's power outright. The fix is the standard split: half to +N/2 and half
# to -N/2. Dim 1 is the rfft dim, where only +N/2 is stored and the -N/2 half is supplied
# implicitly by Hermitian symmetry, so it just carries the 1/2. Dims 2 and 3 use fftfreq
# order, where index n+1 is -N/2 and the mirror +N/2 slot must be filled explicitly.
#
# _truncate_rfft is the exact inverse: the N-grid Nyquist slot gathers both halves back
# (weight 1 from each of +-N/2 in dims 2/3, weight 2 from the single stored +N/2 in dim 1).
# Verified by round trip in test/runtests.jl -- upsampling then resampling the even points
# returns the original field, and truncate(zeropad(X)) == X, both to Float32 precision.
_ZP_DIM1(N)  = ((1:N÷2, 1:N÷2, 1.0f0), (N÷2+1:N÷2+1, N÷2+1:N÷2+1, 0.5f0))
_ZP_DIM23(N) = ((1:N÷2, 1:N÷2, 1.0f0), (N÷2+2:N, 2N-N÷2+2:2N, 1.0f0),
                (N÷2+1:N÷2+1, N÷2+1:N÷2+1, 0.5f0), (N÷2+1:N÷2+1, 2N-N÷2+1:2N-N÷2+1, 0.5f0))
_TR_DIM1(N)  = ((1:N÷2, 1:N÷2, 1.0f0), (N÷2+1:N÷2+1, N÷2+1:N÷2+1, 2.0f0))
_TR_DIM23(N) = ((1:N÷2, 1:N÷2, 1.0f0), (N÷2+2:N, 2N-N÷2+2:2N, 1.0f0),
                (N÷2+1:N÷2+1, N÷2+1:N÷2+1, 1.0f0), (N÷2+1:N÷2+1, 2N-N÷2+1:2N-N÷2+1, 1.0f0))

function _zeropad_rfft(X::Array{ComplexF32,3}, N::Int)
    M = 2N
    Y = zeros(ComplexF32, N+1, M, M)   # N+1 = M÷2+1 as required by irfft(_, M)
    for (s1, t1, w1) in _ZP_DIM1(N), (s2, t2, w2) in _ZP_DIM23(N), (s3, t3, w3) in _ZP_DIM23(N)
        @views Y[t1, t2, t3] .+= (w1 * w2 * w3) .* X[s1, s2, s3]
    end
    return Y
end

# Truncate rfft output from (2N)³ → N³ grid (reverse of _zeropad_rfft).
function _truncate_rfft(Y::Array{ComplexF32,3}, N::Int)
    X = zeros(ComplexF32, N÷2+1, N, N)
    for (t1, s1, w1) in _TR_DIM1(N), (t2, s2, w2) in _TR_DIM23(N), (t3, s3, w3) in _TR_DIM23(N)
        @views X[t1, t2, t3] .+= (w1 * w2 * w3) .* Y[s1, s2, s3]
    end
    return X
end

"""
    generate_ng_field(N, L, A, cosmo, fNL; seed=42, anti=false, zero_pad=false) -> (delta_hat, norm_factor, k_mag)

Non-Gaussian density field from the local f_NL model (§8.2 of FRMF_project.md).
Returns same shape and signature as `generate_field`; fNL=0 is algebraically identical
to the Gaussian pipeline.

Pipeline:
  1. φ_G(k) = η̂(k) √(P(k)/M(k)²)   [gravitational potential, spectrum P_Φ = P/M²]
  2. Φ_NG(x) = φ_G(x) + f_NL [φ_G²(x) − ⟨φ_G²⟩]   [quadratic correction, real space]
  3. δ̂_NG(k) = M(k) FFT[Φ_NG](k) / norm   [Poisson kernel back to density]

Set `anti=true` to generate the paired anti-field (§5B.2):
  Φ⁻(x) = −φ_G(x) + f_NL [φ_G²(x) − ⟨φ_G²⟩]
Only the linear Gaussian part flips sign; the quadratic correction is unchanged.

Set `zero_pad=true` to zero-pad φ̂_G to a (2N)³ grid before the real-space squaring,
then truncate back. This suppresses aliasing from the φ_G² convolution at the cost of
8× memory and ~8× compute for the NG correction step.
"""
function generate_ng_field(N::Int, L::Float64, A::Float64, cosmo, fNL::Float64;
                            seed::Int=42, anti::Bool=false, zero_pad::Bool=false)
    rng = MersenneTwister(seed)
    eta = randn(rng, Float32, N, N, N)
    eta_hat = rfft(eta)
    k_mag, _ = make_k_grid(N, L)
    norm_factor = Float32(Float64(N)^1.5 / L^1.5)

    # Step 1: φ̂_G with spectrum P_Φ = P(k)/M(k)²; 1-D linear-k LUT for the amplitude.
    k_lo_f32   = Float32(2π / L)
    k_hi_f32   = Float32(sqrt(3.0) * (π * N / L))
    k_step_f32 = (k_hi_f32 - k_lo_f32) / 9_999f0
    sqrt_pphi_lut = Vector{Float32}(undef, 10_000)
    for j in 1:10_000
        k = Float64(k_lo_f32 + (j-1) * k_step_f32)
        Mk = poisson_kernel(k, cosmo)
        sqrt_pphi_lut[j] = Float32(sqrt(power_spectrum(k, A, cosmo) / Mk^2))
    end
    phi_hat = similar(eta_hat)
    @inbounds Threads.@threads :static for i in 1:length(k_mag)
        k = k_mag[i]   # Float32, no conversion needed
        if k == 0f0
            phi_hat[i] = zero(ComplexF32)
        else
            phi_hat[i] = eta_hat[i] * _linx_interp(k_lo_f32, k_step_f32, sqrt_pphi_lut, k)
        end
    end

    # Step 2: real-space φ_G and local f_NL correction.
    # anti=true flips only the linear part (§5B.2): Φ⁻ = −φ_G + f_NL(φ_G² − ⟨φ_G²⟩)
    # zero_pad=true: pad to (2N)³ before squaring to suppress aliasing from φ_G²;
    # norm is 8×norm_factor because irfft on 2N grid divides by (2N)³ = 8N³.
    if zero_pad
        phi_G = irfft(_zeropad_rfft(phi_hat, N), 2N) .* Float32(8.0 * Float64(N)^1.5 / L^1.5)
        phi_G_sq_mean = Float32(sum(x -> Float64(x)^2, phi_G) / length(phi_G))
        linear = anti ? -phi_G : phi_G
        Phi_NG_hat_N = _truncate_rfft(rfft(linear .+ Float32(fNL) .* (phi_G .^ 2 .- phi_G_sq_mean)), N)
        norm_step3 = 8f0 * norm_factor
    else
        # Two-step irfft+scale, eta reuse, and in-place flip/add — same as generate_fk_field.
        phi_G = irfft(phi_hat, N)
        phi_G .*= norm_factor
        phi_G_sq_mean = Float32(sum(x -> Float64(x)^2, phi_G) / length(phi_G))
        eta .= phi_G .* phi_G
        eta .-= phi_G_sq_mean
        eta .*= Float32(fNL)
        if anti; phi_G .*= -1f0; end
        phi_G .+= eta
        Phi_NG_hat_N = rfft(phi_G)
        norm_step3 = norm_factor
    end

    # Step 3: apply Poisson kernel to get δ̂_NG in "internal" units
    delta_hat = similar(phi_hat)
    @inbounds Threads.@threads :static for i in 1:length(k_mag)
        k = Float64(k_mag[i])
        if k == 0.0
            delta_hat[i] = zero(ComplexF32)
        else
            delta_hat[i] = Float32(poisson_kernel(k, cosmo)) * Phi_NG_hat_N[i] / norm_step3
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
    n  = length(delta_R)
    m2 = 0.0
    m3 = 0.0
    @tturbo for i in 1:n
        xi = Float64(delta_R[i])
        m2 += xi * xi
        m3 += xi * xi * xi
    end
    return (m3 / n) / (m2 / n)^2
end

# GPU path for measure_skewness: two mapreduce passes, accumulate Float32 on GPU.
function measure_skewness(delta_R::AbstractArray)
    n  = length(delta_R)
    m2 = Float64(mapreduce(x -> x*x,   +, delta_R; init=zero(eltype(delta_R)))) / n
    m3 = Float64(mapreduce(x -> x*x*x, +, delta_R; init=zero(eltype(delta_R)))) / n
    return m3 / m2^2
end

"""
    measure_rms(delta_R) -> Float64

RMS of the real-space density field: sqrt(⟨δ²⟩). Used as a proxy for σ_M measured
directly from the smoothed grid.
"""
function measure_rms(delta_R::Array{Float32,3})
    n  = length(delta_R)
    m2 = 0.0
    @tturbo for i in 1:n
        xi = Float64(delta_R[i])
        m2 += xi * xi
    end
    return sqrt(m2 / n)
end

# GPU path for measure_rms.
function measure_rms(delta_R::AbstractArray)
    return sqrt(Float64(mapreduce(x -> x*x, +, delta_R; init=zero(eltype(delta_R)))) /
                length(delta_R))
end

"""
    exceedance_fraction(delta_R, threshold) -> Float64

Fraction of grid cells with δ_R(x) > threshold.
"""
function exceedance_fraction(delta_R::Array{Float32,3}, threshold::Float64)
    thr = Float32(threshold)
    n   = length(delta_R)
    count = 0
    @tturbo for i in 1:n
        count += delta_R[i] > thr
    end
    return count / n
end

# GPU path for exceedance_fraction.
function exceedance_fraction(delta_R::AbstractArray, threshold::Float64)
    thr = Float32(threshold)
    return Float64(mapreduce(x -> x > thr ? 1 : 0, +, delta_R; init=0)) / length(delta_R)
end

"""
    exceedance_fraction(delta_R, barrier) -> Float64

Fraction of grid cells with δ_R(x) > barrier(x), for a per-cell threshold array.
"""
function exceedance_fraction(delta_R::Array{Float32,3}, barrier::Array{Float32,3})
    n     = length(delta_R)
    count = 0
    @tturbo for i in 1:n
        count += delta_R[i] > barrier[i]
    end
    return count / n
end

# GPU path for per-cell exceedance_fraction.
function exceedance_fraction(delta_R::AbstractArray, barrier::AbstractArray)
    return Float64(mapreduce((x, b) -> x > b ? 1 : 0, +, delta_R, barrier; init=0)) /
           length(delta_R)
end

"""
    st_barrier(s) -> Float64

Sheth-Tormen moving barrier height at variance s = σ_R².
B_ST(s) = Δ_c √a [1 + b (s / (a Δ_c²))^c], with a=0.707, b=0.485, c=0.615.
"""
function st_barrier(s::Float64)
    Δc = 1.686
    a, b, c = 0.707, 0.485, 0.615
    return Δc * sqrt(a) * (1.0 + b * (s / (a * Δc^2))^c)
end

"""
    st_barrier_z(s, Dz) -> Float64

Sheth-Tormen moving barrier at variance s = σ_R² and growth factor Dz, evaluated at
δ_c(z) = Δ_c/D(z):

  B_ST(s, z) = √a δ_c(z) [1 + b (s / (a δ_c(z)²))^c]

NOT the same as `st_barrier(s)/Dz`: δ_c appears inside the bracket, so rescaling the whole
z=0 expression also rescales that term and leaves the barrier too high at z > 0 (1.7× at
z=5). This form is what passes the growth-consistency test — n(M) at z with σ₈ must equal
n(M) at z=0 with σ₈→σ₈D(z) — which `st_barrier(s)/Dz` fails.
"""
function st_barrier_z(s::Float64, Dz::Float64)
    Δc = 1.686 / Dz
    a, b, c = 0.707, 0.485, 0.615
    return Δc * sqrt(a) * (1.0 + b * (s / (a * Δc^2))^c)
end

"""
    shore_update_barrier!(shore, delta_R, barrier) -> Int

Like shore_update! but with a per-cell barrier array instead of a scalar threshold.
Returns the number of newly claimed cells.
"""
function shore_update_barrier!(shore::Array{Bool,3}, delta_R::Array{Float32,3},
                                barrier::Array{Float32,3})
    count = 0
    @inbounds for i in eachindex(delta_R)
        newly = (!shore[i]) & (delta_R[i] > barrier[i])
        shore[i] = shore[i] | newly
        count += newly
    end
    return count
end

"""
    shore_update_barrier!(shore, delta_R, barrier, scale) -> Int

Like `shore_update_barrier!` but multiplies the barrier by a uniform `scale` factor
before comparison (e.g. `scale = 1/D(z)` to apply redshift). Avoids allocating a
scaled copy of the barrier array for each redshift.
"""
function shore_update_barrier!(shore::Array{Bool,3}, delta_R::Array{Float32,3},
                                barrier::Array{Float32,3}, scale::Float32)
    count = 0
    @inbounds for i in eachindex(delta_R)
        newly = (!shore[i]) & (delta_R[i] > barrier[i] * scale)
        shore[i] = shore[i] | newly
        count += newly
    end
    return count
end

"""
    shore_update!(shore, delta_R, threshold) -> Int

For each cell i: if delta_R[i] > threshold and shore[i] is false, set shore[i] = true.
Returns the number of newly claimed cells (first upcrossings at this radius).
Called in the shoreline loop in compute_shoreline, processing R from large to small.
"""
function shore_update!(shore::Array{Bool,3}, delta_R::Array{Float32,3}, threshold::Float32)
    count = 0
    @inbounds for i in eachindex(delta_R)
        newly = (!shore[i]) & (delta_R[i] > threshold)
        shore[i] = shore[i] | newly
        count += newly
    end
    return count
end

"""
    generate_fk_field(N, L, A, cosmo, F; seed=42, anti=false, zero_pad=false) -> (delta_hat, norm_factor, k_mag)

Non-Gaussian density field for scale-dependent f_NL(k) = F(k).
F is any callable k -> Float64 (k in h Mpc⁻¹); use `make_fnl_tanh` for the Baldi tanh model.

Pipeline (Phase 4 / Phase 5):
  1. phi_G(x): Gaussian potential with spectrum P_phi = P(k)/M(k)^2
  2. phi_G2_hat(k) = FFT[phi_G^2(x)]
  3. phi_corr_hat(k) = F(k) * phi_G2_hat(k)   [k=0 zeroed]
  4. phi_corr(x) = IFFT[phi_corr_hat] - mean(phi_corr)
  5. Phi_NG(x) = (+/-)phi_G(x) + phi_corr(x)  [anti=true flips phi_G only]
  6. delta_hat(k) = M(k) * FFT[Phi_NG](k) / norm_factor

For constant F(k) = fNL this is algebraically equivalent to generate_ng_field.

Set `zero_pad=true` to zero-pad φ̂_G to a (2N)³ grid before the real-space squaring, then
truncate back — the same aliasing control `generate_ng_field` offers, at 8× memory and ~8×
compute for the NG correction step. φ_G² has support out to 2k_Nyq, so on the bare N grid
that excess folds back onto resolved modes; padding gives φ_G² a grid that represents it
exactly. Only step 2 needs padding: the linear φ_G is band-limited to the N grid by
construction, so it carries no aliasing of its own. F(k) is applied after truncation, which
is exact — zero-padding leaves the box size (and hence every retained mode's k) unchanged.

Memory: the padded step holds several (2N)³ arrays, ~60 GiB at N=768 and ~128 GiB at
N=1024 — the latter does not fit in 124 GB.
"""
function generate_fk_field(N::Int, L::Float64, A::Float64, cosmo, F;
                            seed::Int=42, anti::Bool=false, zero_pad::Bool=false)
    rng = MersenneTwister(seed)
    eta = randn(rng, Float32, N, N, N)
    eta_hat = rfft(eta)
    k_mag, _ = make_k_grid(N, L)
    norm_factor = Float32(Float64(N)^1.5 / L^1.5)

    # Step 1: phi_hat_G with spectrum P_phi = P(k)/M(k)^2; 1-D linear-k LUT for the amplitude.
    k_lo_f32   = Float32(2π / L)
    k_hi_f32   = Float32(sqrt(3.0) * (π * N / L))
    k_step_f32 = (k_hi_f32 - k_lo_f32) / 9_999f0
    sqrt_pphi_lut = Vector{Float32}(undef, 10_000)
    for j in 1:10_000
        k = Float64(k_lo_f32 + (j-1) * k_step_f32)
        Mk = poisson_kernel(k, cosmo)
        sqrt_pphi_lut[j] = Float32(sqrt(power_spectrum(k, A, cosmo) / Mk^2))
    end
    phi_hat = similar(eta_hat)
    @inbounds Threads.@threads :static for i in 1:length(k_mag)
        k = k_mag[i]   # Float32, no conversion needed
        if k == 0f0
            phi_hat[i] = zero(ComplexF32)
        else
            phi_hat[i] = eta_hat[i] * _linx_interp(k_lo_f32, k_step_f32, sqrt_pphi_lut, k)
        end
    end

    # Step 2: phi_G in real space (two-step avoids a broadcast temporary)
    phi_G = irfft(phi_hat, N)
    phi_G .*= norm_factor

    # Step 3/4: phi_corr_hat(k) = F(k) * FFT[phi_G^2], then IFFT and subtract mean.
    if zero_pad
        # Square on a (2N)^3 grid, where phi_G^2 is represented exactly, then truncate back.
        # irfft on the 2N grid divides by (2N)^3 = 8N^3, hence the 8*norm_factor; the matching
        # rfft sums over 8x as many points, hence the /8 on the way back to N-grid convention
        # (same bookkeeping as generate_ng_field's padded branch).
        phi_G_pad = irfft(_zeropad_rfft(phi_hat, N), 2N)
        phi_G_pad .*= 8f0 * norm_factor
        phi_G_pad .= phi_G_pad .* phi_G_pad
        phi_corr_hat = _truncate_rfft(rfft(phi_G_pad), N)
        phi_corr_hat ./= 8f0
        phi_G_pad = nothing          # free ~2 x (2N)^3 before the N-grid work resumes
        GC.gc()
    else
        # eta (N^3 Float32) is no longer needed after rfft(eta) above; reuse as squaring buffer.
        eta .= phi_G .* phi_G
        phi_corr_hat = rfft(eta)
    end
    @inbounds Threads.@threads :static for i in 1:length(k_mag)
        k = Float64(k_mag[i])
        phi_corr_hat[i] = k == 0.0 ? zero(ComplexF32) :
                          Float32(F(k)) * phi_corr_hat[i]
    end
    phi_corr = irfft(phi_corr_hat, N)
    phi_corr_mean = Float32(sum(x -> Float64(x), phi_corr) / length(phi_corr))
    phi_corr .-= phi_corr_mean

    # Step 5/6: Phi_NG = (+/-)phi_G + phi_corr; apply Poisson kernel.
    # Flip and add in-place — no extra copies needed.
    if anti; phi_G .*= -1f0; end
    phi_G .+= phi_corr
    Phi_NG_hat = rfft(phi_G)

    delta_hat = similar(phi_hat)
    @inbounds Threads.@threads :static for i in 1:length(k_mag)
        k = Float64(k_mag[i])
        delta_hat[i] = k == 0.0 ? zero(ComplexF32) :
                       Float32(poisson_kernel(k, cosmo)) * Phi_NG_hat[i] / norm_factor
    end

    return delta_hat, norm_factor, k_mag
end

end # module
