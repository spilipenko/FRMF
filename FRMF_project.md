# FRMF — Physics and Mathematics Reference

This document is the complete physics and mathematics specification of FRMF (Field
Realization of Mass Function), reflecting the current implementation. It is self-contained:
every formula, step-by-step algorithm, note and caveat, and the test strategy. Where a
quantity or algorithm is implemented in code, the implementing function and module are cited
inline.

## Overview

FRMF measures the halo mass function $n(M,z)$ from realizations of the linear density field
on an $N^3$ grid. There are **three mass-function methods** (one interface, compatible with
any barrier):

| method | entry point | ensemble | factor | § |
|---|---|---|---|---|
| exceedance | `compute_exceedance` | all cells | $\times 2$ (Press–Schechter) | §7.3 |
| shoreline | `compute_shoreline` | all cells | none | §7.4 |
| peak-patch (peak-radius) | `compute_pp` | local maxima | none | §7.5 |

and **six collapse barriers** (the collapse criterion applied at each smoothing scale):

| barrier | criterion | § |
|---|---|---|
| `ConstantBarrier` | fixed $\delta_c = 1.686$ | §5.2 |
| `STBarrier` | Sheth–Tormen moving barrier | §5.3 |
| `DiffusingBarrier` | Maggiore–Riotto stochastic barrier | §5.4 |
| `DeformationBarrier` | Sandvik ellipsoidal (eigenvalues) | §5.5 |
| `ESPTauBarrier` | trace-free shear scalar | §5.6 |
| `ODETableBarrier` | BM96 ODE table $T(u,s)$ | §5.7 |

Supporting material: the deformation tensor and its eigenvalues (§4); the BM96
ellipsoidal-collapse ODE behind `ODETableBarrier` (§6); Gaussian and non-Gaussian field
generation (§8); the analytical non-Gaussian reference ratios (§9); the analytical mass
functions (§10); and N-body initial conditions (§11). Cross-cutting notes and caveats are
collected in §12, the test strategy in §13, and the notation in Appendix A.

## 1. Cosmological Background

### 1.1 Parameters

FRMF uses Planck 2015 parameters, chosen to be consistent with Baldi et al. (2024)
(implemented by `planck2015` in `Cosmology.jl`):

| Symbol | Value | Description |
|--------|-------|-------------|
| $\Omega_m$ | 0.3175 | Matter density parameter |
| $\Omega_\Lambda$ | $1 - \Omega_m = 0.6825$ | Dark-energy (cosmological-constant) density parameter |
| $\Omega_b$ | 0.049 | Baryon density parameter |
| $h$ | 0.6711 | Dimensionless Hubble constant ($H_0 = 100h$ km s⁻¹ Mpc⁻¹) |
| $n_s$ | 0.9624 | Primordial scalar spectral index |
| $\sigma_8$ | 0.834 | RMS linear density fluctuation in spheres of $8\,h^{-1}$ Mpc |
| $\Delta_c$ | 1.686 | Spherical-collapse threshold (EdS value, §3.2) |

The flat-$\Lambda$CDM assumption is made throughout ($\Omega_\Lambda = 1 - \Omega_m$, no
curvature). The parameter set is held in the immutable struct `CosmologyParams` (fields
`Omega_m`, `Omega_b`, `h`, `n_s`, `sigma8`, `Delta_c`, plus an optional `pk_table`, §2.3);
the 6-argument positional constructor remains available. Unless stated otherwise, **all
distances are in $h^{-1}$ Mpc and all masses in $h^{-1}\,M_\odot$**.

### 1.2 Background densities

The critical density is

$$\rho_c = \frac{3H_0^2}{8\pi G},$$

and the mean comoving matter density is

$$\bar\rho_m = \Omega_m \rho_c .$$

Numerically, with $H_0 = 100h$ km s⁻¹ Mpc⁻¹ and $G = 4.302\times10^{-3}$
pc $M_\odot^{-1}$ (km/s)² (reference-only constant for the conversion):

$$\bar\rho_m \approx 2.775\times10^{11}\,\Omega_m\,h^2 \quad [M_\odot/\mathrm{Mpc}^3].$$

In FRMF's simulation units ($h^{-1}$ Mpc, $h^{-1}\,M_\odot$) this becomes a value that is
independent of $h$:

$$\bar\rho_m = 2.775\times10^{11}\,\Omega_m \quad [(h^{-1}M_\odot)/(h^{-1}\mathrm{Mpc})^3].$$

Implemented by `rho_bar_m` in `Cosmology.jl`, which returns `2.775e11 * Omega_m` (the
simulation-unit value; the $h^2$ factor is absorbed by the unit conversion). This is the
density that enters the mass–radius relation used to convert a smoothing scale $R$ to a halo
mass (§5).

### 1.3 Hubble function

The dimensionless Hubble function for flat $\Lambda$CDM is

$$E(a) \equiv \frac{H(a)}{H_0} = \sqrt{\frac{\Omega_m}{a^3} + \Omega_\Lambda}, \qquad a = \frac{1}{1+z},$$

with $\Omega_\Lambda = 1 - \Omega_m$. Implemented by `hubble_E` in `Cosmology.jl` (it computes
`sqrt(Omega_m/a^3 + 1 - Omega_m)`). This is the input to the linear growth factor (§3.1).

---

## 2. Linear Power Spectrum

### 2.1 BBKS transfer function

The Bardeen–Bond–Kaiser–Szalay (1986) CDM transfer function is implemented by
`transfer_function` in `PowerSpectrum.jl`. With $k$ in Mpc⁻¹,

$$q \equiv \frac{k}{\Omega_m h^2 \;\mathrm{Mpc}^{-1}} ,$$

$$T(k) = \frac{\ln(1 + 2.34q)}{2.34q}\,\Bigl[1 + 3.89q + (16.1q)^2 + (5.46q)^3 + (6.71q)^4\Bigr]^{-1/4} .$$

In the limit $q\to0$, $T\to1$ (since $\ln(1+x)/x \to 1$ as $x\to0$). The implementation sets
$x = 2.34q$ and evaluates the leading factor as $\ln(1+x)/x$, falling back to the Taylor
expansion $1 - x/2 + x^2/6$ for $x < 10^{-4}$ to avoid the $0/0$ cancellation.

**Unit note:** $q$ requires $k$ in Mpc⁻¹. Since FRMF works in $h$ Mpc⁻¹, the code substitutes
$k \to kh$, giving

$$q = \frac{kh}{\Omega_m h^2} = \frac{k}{\Omega_m h},$$

which is exactly `q = (k*h) / (Omega_m * h^2)` in the code.

### 2.2 Linear matter power spectrum at $z = 0$

$$P(k) = A\, k^{n_s}\, T^2(k),$$

where $A$ is the normalization amplitude fixed by $\sigma_8$ (§2.5). Here $k$ is in
$h$ Mpc⁻¹ and $P(k)$ is in $(h^{-1}\,\mathrm{Mpc})^3$. Implemented by
`power_spectrum_unnorm` (the $A=1$ prefactor form) and `power_spectrum` (which applies $A$),
both in `PowerSpectrum.jl`.

### 2.3 Tabulated power spectrum

As an alternative to the analytic BBKS transfer function, FRMF can use a tabulated linear
power spectrum $P(k)$ (e.g. `results/Planck_z99.dat`, the spectrum the N-body simulations
use). This is switched on by attaching a table to the cosmology:

```julia
cosmo = with_pk_table(planck2015(), load_pk_table("results/Planck_z99.dat"))
```

`with_pk_table` lives in `Cosmology.jl`; `PkTable`, `load_pk_table`, and `save_pk_table` live
in `PowerSpectrum.jl`. Because every spectrum consumer routes through
`power_spectrum_unnorm`, this one call switches `sigma_R`, `normalize_amplitude`, field
generation, and `poisson_kernel` together.

**File format.** The first line is a comment carrying three numbers — the number of data rows,
the low-$k$ (primordial) spectral index, and the high-$k$ power index — e.g.

```
#  928 0.961 -3.0
```

followed by two columns `k  P(k)` with $k$ in $h$ Mpc⁻¹ and $P$ in $(h^{-1}\,\mathrm{Mpc})^3$.
Rows must be ascending in $k$, and both columns must be strictly positive (interpolation is
log-log). `save_pk_table` writes the same format, which is how the implementation is tested
(round-tripping the analytic BBKS spectrum and comparing the two pipelines: in-range $P(k)$ to
$3\times10^{-5}$, $\sigma_R$ to $5\times10^{-6}$).

**Interpolation and extrapolation.** Within the table the spectrum is interpolated linearly in
$\ln k$–$\ln P$. Outside the tabulated range it is continued as a power law anchored to the
nearest endpoint:

- $k < k_{\mathrm{first}}$: $P \propto k^{n_{\mathrm{s,prim}}}$ (the primordial spectrum; $T(k)\to \mathrm{const}$),
- $k > k_{\mathrm{last}}$: $P \propto k^{n_{\mathrm{high}}}$.

Both indices come from the file header, not from `CosmologyParams`, since they describe the
table itself. `transfer_function` derives $T$ from the table as $T(k)=\sqrt{P(k)/(C k^{n_{\mathrm{s,prim}}})}$
with $C$ anchored at the first row so that $T\to1$ below the table.

**Only the shape is used.** `normalize_amplitude` rescales the amplitude to $\sigma_8$ (§2.5)
regardless of the table's own normalization, so the absolute amplitude — and hence the redshift
at which the table was evaluated — is irrelevant. This is why a $z=99$ table is a valid input
for a $z=0$ spectrum: linear growth is scale-independent, so it rescales $P(k)$ uniformly and
is absorbed by the $\sigma_8$ normalization.

**Units of `Planck_z99.dat` (verified, not assumed).** The table is in FRMF's native units,
$k$ in $h$ Mpc⁻¹ and $P$ in $(h^{-1}\,\mathrm{Mpc})^3$; no conversion is applied. A factor-of-$h$
error here corrupts everything silently, so the units were verified three independent ways:

1. BAO spacing in $P(k)$ is $2\pi/r_s = 0.0624\,h$ Mpc⁻¹ (measured 0.0640, ratio 1.026);
   read as Mpc⁻¹ it would be off by 53%.
2. The turnover at $k = 0.0165$ matches the expected Planck peak ($\sim$0.016–0.017 $h$ Mpc⁻¹,
   $k_{\mathrm{eq}} = 0.0159$). BBKS is useless as a peak reference here — its own turnover sits
   at $0.0206\,h$ Mpc⁻¹.
3. The file's amplitude, grown from $z=99$, gives $\sigma_8(z=0) = 0.8417$ against Planck's
   0.834; the Mpc⁻¹ reading would give 0.6301.

**$\sigma_8$ caveat.** The $0.8417$-vs-$0.834$ gap is 0.9%, which propagates to $\sim$3% in
$n(M)$ at $10^{13}\,h^{-1}M_\odot$ and $\sim$10% at $10^{14}\,h^{-1}M_\odot$ — comparable to
the discrepancies usually under investigation. Whichever normalization the IC code used is the
one FRMF comparison runs must adopt; measure it rather than assume it.

### 2.4 Top-hat window function

The spherical top-hat filter in Fourier space is

$$W(x) = \frac{3(\sin x - x\cos x)}{x^3}, \qquad x \equiv kR,$$

implemented by `tophat_window` in `PowerSpectrum.jl`. Near $x=0$ the code uses the Taylor
expansion

$$W(x) = 1 - \frac{x^2}{10} + \frac{x^4}{280} - \cdots$$

for $|x| < 10^{-3}$, to avoid numerical cancellation.

### 2.5 Variance $\sigma_R$ and normalization

The variance of the linear density field smoothed on comoving radius $R$ is

$$\sigma_R^2 = \frac{1}{2\pi^2}\int_0^\infty k^2\, dk\; P(k)\, W^2(kR).$$

It is evaluated numerically in log-$k$ coordinates. With $u = \ln k$ (so $dk = k\,du$),

$$\sigma_R^2 = \frac{1}{2\pi^2}\int e^{3u}\, P(e^u)\, W^2(e^u R)\, du .$$

Implemented by `sigma_R` in `PowerSpectrum.jl`, which integrates $u$ from $\ln(10^{-5})$ to
$\ln(10^{3})$ (covering all relevant modes for the scales FRMF uses). The normalization
amplitude is fixed by requiring $\sigma_{R=8} = \sigma_8$ at $R = 8\,h^{-1}$ Mpc:

$$A = \frac{\sigma_8^2}{\sigma_{R=8}^2\big|_{A=1}},$$

implemented by `normalize_amplitude` in `PowerSpectrum.jl` (it evaluates
`sigma_R(8.0, 1.0, cosmo)` once and returns `(sigma8 / sigma_unnorm)^2`).

### 2.6 Box-mode variance $\sigma_R$

The variance of §2.5 uses the full continuum spectrum. The discrete FRMF field, however,
contains only the modes present in a finite box, $k \in [k_{\mathrm{min}}, k_{\mathrm{Nyq}}]$
with $k_{\mathrm{min}} = 2\pi/L$ and $k_{\mathrm{Nyq}} = \pi N/L$. The corresponding box-limited
variance is

$$\sigma_{R,\mathrm{box}}^2 = \frac{1}{2\pi^2}\int_{k_{\mathrm{min}}}^{k_{\mathrm{Nyq}}} k^2\, dk\; P(k)\, W^2(kR),$$

implemented by `sigma_R_box` in `PowerSpectrum.jl` (the same log-$k$ integrand as `sigma_R`,
integrated over `[k_min, k_max]`). This is the variance the discrete FRMF field actually has;
comparing FRMF against the analytical mass function with this $\sigma$ rather than the
continuum $\sigma_R$ removes the finite-box (IR) and UV-cutoff biases and isolates purely
statistical noise.

---

## 3. Growth Factor and Collapse Threshold

### 3.1 Linear growth factor

The growing-mode solution of the linear growth equation in a flat $\Lambda$CDM universe
(Heath 1977) is

$$D(a) = H(a)\int_0^a \frac{da'}{[a' H(a')]^3 / H_0^3} = E(a)\int_0^a \frac{da'}{[a' E(a')]^3},$$

using $E(a) = H(a)/H_0$ from §1.3. The result is normalized so that $D(z=0)=1$ (compute
$D_0 = D(a{=}1)$ and divide). Implemented by `growth_factor` in `GrowthFactor.jl`, which takes
$z$ and maps $a = 1/(1+z)$.

**Numerically stable form.** The integrand $[a'E(a')]^{-3}$ diverges as $a'\to0$ (though it is
integrable). To avoid the cusp, the implementation uses the equivalent decomposition

$$D(a) = \sqrt{\Omega_\Lambda a^3 + \Omega_m}\; a^{-3/2} \int_0^a \frac{a'^{3/2}\, da'}{(\Omega_\Lambda a'^3 + \Omega_m)^{3/2}},$$

whose integrand tends to $a'^{3/2}/\Omega_m^{3/2} \to 0$ as $a'\to0$ (no cusp). The code
evaluates $D$ twice — once at $a=1$ (the denominator) and once at the target $a$ — with
`quadgk(integrand, 0.0, a; rtol=1e-8)`, and returns the ratio.

### 3.2 Linear collapse threshold

Spherical collapse in an Einstein–de Sitter universe gives the critical linear overdensity

$$\Delta_c = 1.686 .$$

The linearly extrapolated threshold at redshift $z$ is

$$\delta_c(z) = \frac{\Delta_c}{D(z)},$$

with $D(z)$ normalized to $D(z=0)=1$ (§3.1). Implemented by `delta_c` in `GrowthFactor.jl`,
which returns `cosmo.Delta_c / growth_factor(z, cosmo)`; $\delta_c(z)$ enters every mass-function
calculation as the collapse barrier. The $\Lambda$CDM correction to $\Delta_c$ is small
($<1\%$ for $z<2$) and is conventionally absorbed into simulation-calibrated fudge factors;
FRMF uses the EdS value $\Delta_c = 1.686$ throughout.

---

## 4. Deformation tensor and eigenvalues (`GridField.jl`)

The density-only collapse criterion $\delta_R(\mathbf{x}) > \delta_c$ treats every proto-halo as spherically symmetric. Real proto-halos are triaxial ellipsoids whose three principal axes collapse at different times depending on the local tidal field. The deformation tensor $\Psi_{ij}$ (defined below; §4) encodes this anisotropy, and its eigenvalues feed every per-cell barrier in §5. This section fixes the definition and the numerical construction of $\Psi_{ij}$ and its eigenvalues; the three eigenvalue-based barriers that consume it are described in §5.5–§5.7.

### 4.1 Definition and Fourier construction

In the Zel'dovich approximation the linear displacement field obeys $\hat\Psi_i(\mathbf{k}) = -ik_i/k^2\,\hat\delta(\mathbf{k})$; the deformation tensor is its Lagrangian Jacobian, projected onto the top-hat-smoothed density field. In Fourier space,

$$\hat\Psi_{ij}(\mathbf{k}) = \frac{k_i k_j}{k^2}\,\hat\delta_R(\mathbf{k}), \qquad k \neq 0, \qquad \hat\Psi_{ij}(\mathbf{0}) = 0,$$

with $\hat\delta_R(\mathbf{k}) = \hat\delta(\mathbf{k})\,W(kR)$ the top-hat-filtered field. The six independent real-space components follow by inverse FFT:

$$\Psi_{ij}(\mathbf{x}) = \mathrm{IFFT}\!\left[\frac{k_i k_j}{k^2}\,\hat\delta_R(\mathbf{k})\right].$$

Because the matrix is symmetric, only six components are needed:

| Component | Fourier projection factor |
|-----------|--------------------------|
| $\Psi_{xx}$ | $k_x^2 / k^2$ |
| $\Psi_{yy}$ | $k_y^2 / k^2$ |
| $\Psi_{zz}$ | $k_z^2 / k^2$ |
| $\Psi_{xy}$ | $k_x k_y / k^2$ |
| $\Psi_{xz}$ | $k_x k_z / k^2$ |
| $\Psi_{yz}$ | $k_y k_z / k^2$ |

**Implementation** (`compute_psi_tensor!` in `GridField.jl`): after `apply_tophat_window!` restores $\hat\delta_R(\mathbf{k})$ in a scratch buffer, each of the six components is formed by projecting $\hat\delta_R$ with the corresponding $k_i k_j/k^2$ factor and taking one `irfft`, for six FFTs per smoothing scale. The $k = 0$ mode is zeroed by a guarded division (`k_sq > 0`); on the GPU path the guard uses a branchless `ifelse` so no $0/0$ NaN can reach the output (the discarded branch is computed but never returned). `make_k_grids` builds the three component wavenumber grids $k_x, k_y, k_z$ (each of Fourier shape $N/2+1 \times N \times N$, matching Julia's `rfft` layout), from which both $k^2$ and the six projection factors are assembled; `make_k_grid` is the reduced variant returning only $|\mathbf{k}|$ and the Nyquist wavenumber $k_\mathrm{Nyq} = \pi N/L$.

### 4.2 Trace identity and ascending eigenvalues

Summing the diagonal projections, $k_x^2 + k_y^2 + k_z^2 = k^2$ gives the trace identity

$$\Psi_{xx}(\mathbf{x}) + \Psi_{yy}(\mathbf{x}) + \Psi_{zz}(\mathbf{x}) = \delta_R(\mathbf{x}).$$

The eigenvalues of the symmetric $3\times 3$ matrix $[\Psi_{ij}(\mathbf{x})]$, ordered **ascending** $\lambda_1 \le \lambda_2 \le \lambda_3$, therefore satisfy

$$\lambda_1 + \lambda_2 + \lambda_3 = \delta_R(\mathbf{x}).$$

Positive eigenvalues mark collapsing axes, negative ones expanding axes. A spherical overdensity has $\lambda_1 = \lambda_2 = \lambda_3 = \delta_R/3$. (This is §4's deformation-tensor definition and trace identity; the same section discusses the distinct density Hessian $H_{ij}(\mathbf{x}) = \partial_i\partial_j\delta_R = \mathrm{IFFT}[-k_i k_j \hat\delta_R]$, which carries **no** $1/k^2$ factor and has trace $\nabla^2\delta_R$. The Hessian is not used by any barrier in §5 — it is needed only for peak-finding in the peak-patch method, deferred to §7.)

### 4.3 The symmetric $3\times 3$ eigenvalue solve

`symmetric3x3_eigenvalues` (`GridField.jl`) returns $\lambda_1 \le \lambda_2 \le \lambda_3$ for a real symmetric matrix via the standard Cardano/trigonometric form — no LAPACK, no heap allocation, and fully inline (it is called once per cell per barrier step):

1. **Trace shift.** $q = \mathrm{tr}\,A/3$, and form the traceless matrix $B = A - qI$ with entries $b_{ij} = a_{ij} - q\,\delta_{ij}$.
2. **Half-Frobenius norm.** $p^2 = \frac{1}{6}\left[b_{11}^2 + b_{22}^2 + b_{33}^2 + 2(a_{12}^2 + a_{13}^2 + a_{23}^2)\right]$, $p = \sqrt{p^2}$. For a symmetric $3\times 3$ matrix the three eigenvalues are $q + \mu_k$ where the $\mu_k$ are the eigenvalues of $B$.
3. **Near-diagonal shortcut.** If $p < 10^{-10}\,(|a_{11}|+|a_{22}|+|a_{33}|+10^{-30})$ the matrix is effectively diagonal: sort the diagonal entries directly and return.
4. **Angle and eigenvalues.** With the (sign-adjusted) determinant invariant $r = \det B/(2p^3)$, clamped to $[-1,1]$ against rounding, the three roots of the traceless matrix $B/p$ are $2\cos\varphi$, $2\cos(\varphi + 2\pi/3)$, $2\cos(\varphi + 4\pi/3)$ with $\varphi = \tfrac13\arccos r$. Hence

   $$\lambda_a = q + 2p\cos\varphi, \quad \lambda_b = q + 2p\cos\!\big(\varphi + \tfrac{2\pi}{3}\big), \quad \lambda_c = q + 2p\cos\!\big(\varphi + \tfrac{4\pi}{3}\big).$$

5. **Ordering.** $\lambda_1 = \min\{\lambda_a,\lambda_b,\lambda_c\}$, $\lambda_3 = \max\{\lambda_a,\lambda_b,\lambda_c\}$, and $\lambda_2$ is recovered from the trace identity $\lambda_2 = \mathrm{tr}\,A - \lambda_1 - \lambda_3$ for numerical stability rather than by comparing.

**Precision.** The routine is generic over `T <: AbstractFloat` with all constants `T`-typed, so a `Float32` call stays in `Float32` throughout (no silent promotion from a bare literal like `3.0`). The CPU reduction path converts to `Float64` before calling (maximum accuracy at negligible CPU cost); the GPU broadcast path runs `Float32` throughout. The two are cross-validated in the test suite to a worst-case relative error below $2\times10^{-5}$ in the downstream $\delta_\mathrm{ell}$ over tens of thousands of realistic and near-degenerate (adversarial) matrices, so the `Float32` solve is not a precision regression in practice. All constants are typed and the function is pure/allocation-free, which is what lets it broadcast on GPU inside `compute_delta_ell!`'s per-cell reduction.

## 5. Collapse barriers (`Barrier.jl`)

### 5.1 The `AbstractBarrier` interface

Every collapse barrier is a subtype of `AbstractBarrier` implementing five methods. This section gives the interface contract; each barrier's own collapse formula, parameters, and redshift treatment follow in §5.2–§5.7.

- `setup!(b, N, L, sigma_arr; to_device=identity)` — allocate scratch arrays and precompute static data (e.g. the $k$-grids and the `irfft` plan). Called once per exceedance/shoreline/peak-patch run, after `sigma_arr` (the $\sigma_R$ values at each smoothing scale) is known. `to_device` is the array constructor used by the calling method for the field pipeline (default `identity` = CPU); barriers with GPU-capable scratch state (`DeformationBarrier`, `ODETableBarrier`, `ESPTauBarrier`) allocate through it so `compute_step!` runs on device.
- `reset!(b, r, seed)` — reset per-realization mutable state (RNG, barrier array). Called at the start of each field pass.
- `compute_step!(b, field, k_mag, norm, i, sigma_arr, R)` — the per-$R$ step, shared across all redshifts being evaluated at that $R$ (the caller may loop over several $z$ per $R$ without recomputing it).
- `compute_threshold!(b, i, sigma_arr, R, Dz)` — called once per $(R,z)$ pair when `compute_step!` returns `nothing`; returns the actual per-cell threshold at that redshift with all redshift scaling already folded in. No default method is provided; it is invoked only after a `nothing` return.
- `barrier_name(b)` — human-readable label for logging.

**Two return conventions.** The distinction is whether the threshold is a *homogeneous (degree-1)* function of the underlying $z=0$ field:

- **Homogeneous — `Float32` or `AbstractArray{Float32,3}` return.** A threshold satisfying $\mathrm{threshold}(z) = \mathrm{threshold}(z{=}0)/D(z)$ *exactly* can be computed at $z=0$ and rescaled by the caller as a uniform $1/D(z)$ factor — a scalar via `shore_update!(shore, delta_R, thr/Dz)`, an array via the 4-argument `shore_update_barrier!(shore, delta_R, thr, 1/Dz)` (which avoids allocating a scaled copy per $z$). `ConstantBarrier` (§5.2) is the pure case.
- **`nothing` return.** When $D(z)$ enters the formula *nonlinearly* (a fractional power of a field combination, or a $\delta_c$ sitting inside a bracket), a uniform post-hoc $1/D(z)$ is *not* equivalent to evaluating the barrier at the physical field value at redshift $z$. `compute_step!` then performs only the $R$-dependent, $z$-independent work (for the tensor barriers, the six-FFT $\Psi_{ij}$ computation cached in the barrier's own scratch arrays) and returns `nothing`; `compute_threshold!` must be called once per $(R,z)$ to fold $D(z)$ into the nonlinear reduction itself. This applies to `STBarrier` (§5.3), `DiffusingBarrier` (§5.4), `DeformationBarrier` (§5.5), `ESPTauBarrier` (§5.6), and `ODETableBarrier` (§5.7).

`compute_threshold!` returns a reference to the barrier's own scratch array (e.g. `dell_arr`), overwritten on the next call — consume the result before calling again, or `copy()` it if a snapshot across calls is needed.

### 5.2 `ConstantBarrier()`

The Press–Schechter fixed threshold,

$$B = \delta_c = \Delta_c = 1.686,$$

uniform across scales and cells. This is the only barrier that is genuinely homogeneous: `compute_step!` returns `Float32(1.686)`, and the caller applies the $1/D(z)$ factor itself. Implemented: `Barrier.ConstantBarrier`, `barrier_name = "constant"`.

### 5.3 `STBarrier()`

The Sheth–Tormen moving barrier (Sheth, Mo & Tormen 2001; Sheth & Tormen 2002). The threshold rises with variance $s = \sigma_R^2$ — less massive (higher-$s$) halos require a higher overdensity to collapse against the restoring tidal force of their surroundings:

$$B_\mathrm{ST}(s) = \Delta_c\sqrt{a}\left[1 + b\left(\frac{s}{a\Delta_c^2}\right)^c\right], \qquad a = 0.707,\ b = 0.485,\ c = 0.615.$$

The factor $\sqrt{a}$ sets the large-mass ($s \to 0$) limit to $\sqrt{a}\,\Delta_c \approx 0.841\,\Delta_c$. The barrier is scale-dependent but spatially uniform: the same threshold applies to every cell at a given $R$.

**Redshift form.** Because $\delta_c$ appears *inside* the bracket, the correct barrier at redshift $z$ substitutes $\delta_c \to \delta_c(z) = \Delta_c/D(z)$ **throughout** (`st_barrier_z` in `GridField.jl`):

$$B_\mathrm{ST}(s, z) = \sqrt{a}\,\delta_c(z)\left[1 + b\left(\frac{s}{a\,\delta_c(z)^2}\right)^c\right], \qquad \delta_c(z) = \frac{\Delta_c}{D(z)}.$$

This is **not** the same as `st_barrier(s)/Dz`: rescaling the whole $z=0$ expression also rescales the bracket term, leaving the barrier up to $1.7\times$ too high at $z=5$ (and exact only at $z=0$). The $z$-inside form is what passes the growth-consistency test — $n(M)$ at $z$ with $\sigma_8$ equals $n(M)$ at $z=0$ with $\sigma_8 \to \sigma_8 D(z)$ — which `st_barrier(s)/Dz` fails. Accordingly `STBarrier`'s `compute_step!` returns `nothing` and `compute_threshold!` evaluates `st_barrier_z(sigma_arr[i]^2, Dz)`. Implemented: `Barrier.STBarrier`, `GridField.st_barrier`, `GridField.st_barrier_z`.

### 5.4 `DiffusingBarrier(D_B=0.41)`

A stochastic barrier modeling the scatter in each proto-halo's collapse threshold (Maggiore & Riotto 2010, Paper II). The barrier performs a per-cell random walk in variance space: at each $R$ step (decreasing $R$, increasing $s = \sigma_R^2$),

$$B[\mathbf{x}] \;\mathrel{+}= \sqrt{2 D_B\,\Delta s}\;\mathcal{N}(0,1), \qquad \Delta s = \sigma_{R_{i-1}}^2 - \sigma_{R_i}^2 > 0,$$

with i.i.d. standard normal draws per cell. The mean of the barrier is the collapse threshold, and only the mean carries the redshift:

$$B(\mathbf{x}, z) = \delta_c(z) + \mathrm{walk}(\mathbf{x}), \qquad \delta_c(z) = \frac{\Delta_c}{D(z)}.$$

The walk is an increment in variance space, measured in the same $z=0$ units as $\sigma_R$, so dividing it by $D(z)$ as well would inflate the per-cell scatter by $1/D$ (a factor $4.8$ at $z=5$) and manufacture spurious early upcrossings in the low tail. Hence `compute_step!` performs the walk step ($z$-independent) and returns `nothing`; `compute_threshold!` adds $\delta_c(z)$. The calibrated value $D_B = 0.41$ matches the Sheth–Tormen $a$ via $a = 1/(1+D_B) = 0.707$. Implemented: `Barrier.DiffusingBarrier`.

**Critical caveat — per-cell barrier noise dilutes the PNG signal by $a^{7/2}$ in the exponent.** When cell $\mathbf{x}$ compares $\delta_R(\mathbf{x})$ against its own independent $B[\mathbf{x}]$, the crossing variable is $Y[\mathbf{x}] = \delta_R(\mathbf{x}) - B[\mathbf{x}]$, with $B[\mathbf{x}]$ Gaussian and independent of $\delta_R$. Then

$$\sigma_Y^2 = \sigma_R^2(1 + D_B) = \sigma_R^2/a \;\Rightarrow\; \nu_Y = \sqrt{a}\,\nu, \qquad \langle Y^3\rangle = \langle \delta_R^3\rangle, \qquad S_3^Y = \frac{\langle Y^3\rangle}{\sigma_Y^4} = a^2 S_3,$$

so the non-Gaussian HMF exponent becomes

$$\frac{\nu_Y^3 S_3^Y}{6} = \frac{(\sqrt{a}\,\nu)^3 \cdot a^2 S_3}{6} = \frac{a^{7/2}\,\nu^3 S_3}{6}.$$

For $D_B = 0.41$ ($a = 0.707$), $a^{7/2} \approx 0.25$: the NG exponential is suppressed by a factor of $4$ *in the exponent* relative to a constant-barrier method — a ratio $e^{-X}$ becomes $e^{-X/4}$, near unity whenever $X \lesssim 1$. As $D_B \to 0$ ($a \to 1$), $a^{7/2} \to 1$ and the diffusing barrier recovers the constant barrier. This barrier is therefore useful for testing the Gaussian HMF but **not recommended for $n_\mathrm{NG}/n_G$**.

### 5.5 `DeformationBarrier(factor=1.0)`

Per-cell ellipsoidal-collapse threshold from the local deformation-tensor eigenvalues (Sandvik et al. 2006; cited in Maggiore & Riotto 2010 Paper II eq. 15):

$$\delta_\mathrm{ell}(\lambda_1,\lambda_2,\lambda_3) = \delta_c\left[1 + 0.2809\,(\lambda_2-\lambda_1)^{1.3557} + 0.070\,(2\lambda_3-\lambda_2-\lambda_1)^{1.41205}\right],$$

with $\lambda_1 \le \lambda_2 \le \lambda_3$ the ascending eigenvalues of $\Psi_{ij}$ computed from the $z=0$-extrapolated field, and $\delta_c = 1.686 \cdot \mathrm{factor}$. Both correction terms are non-negative in ascending order: $(\lambda_2-\lambda_1) \ge 0$ is the oblate component, and $2\lambda_3-\lambda_2-\lambda_1 = (\lambda_3-\lambda_1)+(\lambda_3-\lambda_2) \ge 0$ is the prolate component. The spherical limit $\lambda_1=\lambda_2=\lambda_3=\delta_R/3$ gives $\delta_\mathrm{ell} = \delta_c$ exactly (both corrections vanish), independent of the common eigenvalue's magnitude. `factor` is a clean amplitude rescaling of the spherical threshold ($\delta_c = 1.686\,\mathrm{factor}$), passed through to `compute_delta_ell!` every step. Implemented: `Barrier.DeformationBarrier` (six-FFT tensor via `GridField.compute_psi_tensor!`, reduction via `GridField.compute_delta_ell!`).

**Redshift correction (the $D(z)$-folded-into-shape-terms form).** The physical value of the eigenvalue differences at redshift $z$ is $D(z)$ times their $z=0$-extrapolated value, and the ellipsoidal-collapse threshold — a fixed function of the *physical* shape at the epoch being probed, by EdS self-similarity — must be evaluated at that physical value. The correct collapse condition is

$$\delta_R(\mathbf{x}) > \frac{\delta_c}{D(z)}\left[1 + 0.2809\big(D(z)(\lambda_2-\lambda_1)\big)^{1.3557} + 0.070\big(D(z)(2\lambda_3-\lambda_2-\lambda_1)\big)^{1.41205}\right].$$

**Wrong vs. correct.** Dividing the *whole* bracket uniformly by $D(z)$,

$$\delta_R(\mathbf{x}) > \frac{\delta_c}{D(z)}\left[1 + 0.2809(\lambda_2-\lambda_1)^{1.3557} + 0.070(2\lambda_3-\lambda_2-\lambda_1)^{1.41205}\right] \quad \text{(WRONG)},$$

is exact at $z=0$ but wrong at any other $z$, because $x \mapsto x^{1.3557}$ is not homogeneous of degree 1. Concretely the wrong form inflates the shape correction by $D(z)^{-\alpha_2}$ instead of the correct $D(z)^{+(\alpha_2-1)}$, oversuppressing the mass function at higher $z$ (a spurious factor $\sim D(z)^{-1.71} \approx 3\times$ at $z=1.45$, Planck2015). This was a real bug (silently inflating the barrier at $z>0$, worse at higher $z$) fixed by moving $D(z)$ inside the fractional powers — see `compute_delta_ell!`'s docstring. The oblate/prolate arguments are clamped to $\ge 0$ before the fractional-power exponentiation: they are $\ge 0$ in exact arithmetic but roundoff can push one slightly negative in near-degenerate cells, and a non-integer power of a negative real throws a `DomainError`.

### 5.6 `ESPTauBarrier(beta=0.5)`

Per-cell shear barrier (Castorina, Paranjape, Hahn & Sheth 2016), using the ESP$\tau$ scalar built from the **traceless** part of the deformation tensor,

$$\bar\Psi_{ij}(\mathbf{x}) = \Psi_{ij}(\mathbf{x}) - \tfrac13\delta_{ij}\,\delta_R(\mathbf{x}), \qquad B(\mathbf{x}) = \frac{\Delta_c}{D(z)} + \beta\sqrt{\tfrac32}\;\sqrt{\mathrm{tr}\big[\bar\Psi_{ij}(\mathbf{x})\,\bar\Psi_{ij}(\mathbf{x})\big]}.$$

**The $\gamma = 0$ simplification.** The full literature form is $B = \delta_c + \tilde\beta\,\sigma_{0T}\,\tau$ with $\tilde\beta = \beta\sqrt{(1-\gamma^2)/5}$, where $\tau = \sqrt{15/2}\,\sqrt{\mathrm{tr}\,\bar\Psi^2}/\sigma_{0T}$ (normalized $\chi(5)$-distributed for a Gaussian field) and $\gamma$ is the cross-correlation between the top-hat tidal tensor and a second, Gaussian-filtered shape tensor used in the full peak-conditioned construction. FRMF's adopted form does not build that second tensor or its eigenbasis — equivalent to $\gamma = 0$, so $\tilde\beta = \beta/\sqrt5$ — and $\sigma_{0T}$ then cancels algebraically ($\langle\mathrm{tr}\,\bar\Psi^2\rangle = \tfrac23\sigma_{0T}^2$ for a Gaussian field), leaving the threshold dependent only on the physical (un-normalized) shear invariant. No eigenvalue decomposition is needed — only $\mathrm{tr}\,\bar\Psi^2$, a quadratic form in the six $\Psi_{ij}$ components already in memory. Implemented: `Barrier.ESPTauBarrier` (reduction `GridField.compute_esptau_threshold!`); $\mathrm{tr}\,\bar\Psi^2$ is clamped to $\ge 0$ before the square root to guard against roundoff in the near-spherical limit.

**The linear shear term carries no $D(z)$ (it cancels).** This is the subtle one, and the opposite of §5.5. The physical barrier at redshift $z$ is $B_\mathrm{phys} = \Delta_c + \beta\sqrt{3/2}\,\tau_\mathrm{phys}$ with $\tau_\mathrm{phys} = D(z)\,\tau_0$ (the shear invariant is built from $z=0$-extrapolated components and grows linearly). But the caller compares $B$ against the **$z=0$** field $\delta_R$, so the whole barrier must be converted to $z=0$ units by dividing by $D(z)$:

$$B = \frac{B_\mathrm{phys}}{D(z)} = \frac{\Delta_c}{D(z)} + \beta\sqrt{\tfrac32}\;\tau_0.$$

Because the shear term is *linear (degree 1)* in the field, the $D(z)$ on it cancels the $1/D(z)$ outside — unlike §5.5's $x^{1.3557}$ terms, which are not homogeneous of degree 1 and so genuinely retain a $D(z)$ inside. A previous version divided only $\Delta_c$ by $D(z)$ while leaving the shear term at its physical value $D(z)\tau_0$, carrying the two terms of one barrier in different units; the shear term was then too small by $D(z)$ ($2\times$ at $z=1.5$, $4.7\times$ at $z=5$), lowering the barrier and inflating the high-$z$ mass function. (Before the fix, that error happened to cancel most of the method's own redshift drift, making it look misleadingly well-behaved in the drift tests.)

### 5.7 `ODETableBarrier(factor=1.0)`

Per-cell threshold read from the closed-form fit `t_e2_fit` to the BM96 ODE table $T(u,s)$ (§6.8), replacing `DeformationBarrier`'s Sandvik polynomial (which §6.8 finds less accurate against the same table):

$$\delta_\mathrm{ell} = \delta_c\,T_\mathrm{fit}(u, s), \qquad u = \frac{\lambda_2-\lambda_1}{\delta_c}, \qquad s = \frac{2\lambda_3-\lambda_2-\lambda_1}{\delta_c},$$

with $\lambda_1 \le \lambda_2 \le \lambda_3$ the ascending eigenvalues of $\Psi_{ij}$ and $\delta_c = 1.686$. The redshift-dependent condition is (see §6.7 for the derivation, and §5.5 for why $D(z)$ multiplies the shape terms rather than only dividing the output)

$$\delta_R(\mathbf{x}) > \frac{\delta_c}{D(z)}\,T_\mathrm{fit}\!\left(\frac{D(z)(\lambda_2-\lambda_1)}{\delta_c},\;\frac{D(z)(2\lambda_3-\lambda_2-\lambda_1)}{\delta_c}\right).$$

Structurally identical to `DeformationBarrier` (same six-FFT tensor computation via `compute_psi_tensor!`, same `Threads.@threads`/broadcast CPU–GPU split) — only the per-cell reduction differs. Implemented: `Barrier.ODETableBarrier` (reduction `GridField.compute_delta_ell_e2!`, fit `EllipsoidalCollapse.t_e2_fit`).

**`factor` is a pure barrier-height multiplier.** The barrier is evaluated as $B = \mathrm{factor}\cdot(\Delta_c/D)\cdot T(u,s)$, with $u,s$ **always normalized by the physical** $\Delta_c = 1.686$ — *not* by `factor`·$\Delta_c$. An earlier implementation applied `factor` by substituting $\Delta_c \to \mathrm{factor}\cdot\Delta_c$ everywhere, which also rescaled $u$ and $s$ and so queried the table at a *different shape* than the cell actually has; since $T$ grows with $u,s$, that partly cancelled the prefactor, leaving `factor=0.84` worth only $0.862$ at $z=5$ and $0.940$ at $z=0$ — a redshift-dependent net effect (because $u,s$ carry $D(z)$) that conflates a calibration choice with the ellipsoid's geometry. The Sheth–Mo–Tormen calibration this factor represents is an amplitude rescale of the whole barrier (their $\sqrt{a}$ with $a=0.707$, i.e. $0.8408$), so the amplitude is where it belongs. This makes `ODETableBarrier(f)` and `DeformationBarrier(f)` mean the same thing; `factor=1.0` is unaffected either way.

## 6. Ellipsoidal collapse (Bond & Myers 1996) (`EllipsoidalCollapse.jl`)

This section specifies the homogeneous-ellipsoid collapse dynamics of Bond & Myers (1996, "BM96"), Appendix A, which is the physics behind `ODETableBarrier` (§5.7): the ODE whose numerical solutions are tabulated into $T(u,s)$ (§6.7) and then approximated in closed form by `t_e2_fit` (§6.8).

### 6.1 State vector and master equation

The three principal-axis scale factors $a_i(t)$ ($X_i(t) = a_i(t)\,r_i$, with $r_i = R_\mathrm{pk}$ at the patch boundary) evolve together with the background scale factor $\bar a(t)$. BM96 eq. (A13a), generalized to flat $\Lambda$CDM (curvature does not enter explicitly — see §6.6 caveats):

$$\frac{d^2 a_i}{dt^2} = H_0^2\Omega_\Lambda\, a_i \;-\; \frac{3H_0^2\Omega_m}{2\bar a^3}\,a_i\left[\frac13 + \frac{\delta_\mathrm{nr}}{3} + \frac{b_i'}{2}\delta_\mathrm{nr} + \lambda'_{\mathrm{ext},i}(t)\right], \qquad i = 1,2,3,$$

closed by the background Friedmann equation (so no separate lookup of $\bar a(t)$ is needed during integration):

$$\frac{d\bar a}{dt} = \bar a\,H_0\,E(\bar a), \qquad E(\bar a) = \sqrt{\Omega_m/\bar a^3 + \Omega_\Lambda}.$$

The nonlinear density contrast is

$$\delta_\mathrm{nr}(t) = \frac{\bar a(t)^3}{a_1(t)\,a_2(t)\,a_3(t)} - 1.$$

The state vector is the seven first-order variables $\big(\bar a,\ a_1,\dot a_1,\ a_2,\dot a_2,\ a_3,\dot a_3\big)$, integrated in $H_0 = 1$ units (time unit $H_0^{-1}$, so all quantities are $O(1)$). Axis numbering follows BM96: axis 1 is the smallest eigenvalue $\lambda_1$ — the last to freeze, hence the collapse/virialization indicator. Implemented: `ellipsoid_rhs!`, `ellipsoid_freeze_abar`, `build_growth_spline` (the growth spline reused at every ODE step).

### 6.2 Ellipsoid self-energy integrals $b_i$

The anisotropic force on axis $i$ from the ellipsoid's own instantaneous mass distribution requires (BM96 eq. 2.23)

$$b_i'(t) = b_i(t) - \frac23, \qquad b_i(t) = a_1a_2a_3\int_0^\infty \frac{d\tau}{[a_i^2+\tau]\,\prod_{n=1}^3 [a_n^2+\tau]^{1/2}}.$$

Writing $\{j,k,l\}=\{1,2,3\}$, the denominator is $(a_j^2+\tau)^{3/2}(a_k^2+\tau)^{1/2}(a_l^2+\tau)^{1/2}$ — exactly Carlson's degenerate elliptic integral $R_D$:

$$b_j(t) = \frac{2}{3}\,a_1a_2a_3\;R_D\!\big(a_k^2,\,a_l^2,\,a_j^2\big), \qquad R_D(x,y,z) = \frac32\int_0^\infty \frac{d\tau}{\sqrt{(\tau+x)(\tau+y)}\;(\tau+z)^{3/2}}.$$

At the spherical point $a_1=a_2=a_3$, $b_i = 2/3$ (so $b_i' = 0$) and the asphericity correction vanishes. **The identity $\sum_i b_i = 2$ holds exactly for any $(a_1,a_2,a_3)$** (equivalently $\sum_i b_i' = 0$) and is used as a unit test of the $R_D$ implementation. Implemented: `carlson_rd` (duplication algorithm; iterates the duplication step until the arguments are numerically equal, then uses the exact leading term $R_D(a,a,a) = a^{-3/2}$), `b_axis`.

### 6.3 External tidal field: linear approximation (adopted)

BM96 give two approximations for $\lambda'_{\mathrm{ext},i}(t)$ (eq. A13b,c); they agree closely once the ellipsoid is well inside collapse. FRMF adopts the **linear approximation**, which reuses the already-tabulated growth factor rather than sourcing the tide from the ellipsoid's instantaneous shape:

$$\lambda'_{\mathrm{ext},i}(t) = \lambda'_{vi}(t_0)\,\frac{D(\bar a(t))}{D(\bar a(t_0))}, \qquad \lambda'_{vi} \equiv \lambda_{vi} - \frac{F_\mathrm{pk}}{3},$$

i.e. the traceless part of the initial strain scales with $D(\bar a)$ — no separate ODE for the tide. $D(\bar a)$ is interpolated from a spline fit to the growth factor (`build_growth_spline`) rather than re-integrated at every step. **Do not drop this term**: BM96's own isolated-ellipsoid test (no tide, Fig. 14b) fails to reproduce linear theory at early times — the self-consistent external tide is required to recover the Zel'dovich approximation.

### 6.4 Eigenvalues from shape and amplitude

Given the linear trace $F_\mathrm{pk}$ and shape parameters $e_v \ge 0$, $-e_v \le p_v \le e_v$ (BM96 eq. 2.20b–d):

$$\lambda_3 = \frac{F_\mathrm{pk}}{3}(1+3e_v+p_v), \qquad \lambda_2 = \frac{F_\mathrm{pk}}{3}(1-2p_v), \qquad \lambda_1 = \frac{F_\mathrm{pk}}{3}(1-3e_v+p_v).$$

In terms of the Sandvik shape variables $v = \lambda_2-\lambda_1$, $w = 2\lambda_3-\lambda_2-\lambda_1$ (§4, §5.5):

$$v = F_\mathrm{pk}(e_v - p_v), \qquad w = F_\mathrm{pk}(3e_v + p_v) \quad\Longleftrightarrow\quad e_v = \frac{v+w}{4F_\mathrm{pk}}, \quad p_v = \frac{w-3v}{4F_\mathrm{pk}}.$$

Implementations: `ev_pv_from_grid` (shape recovery at a $(u,s)$ grid point, $(u,s)$ scale-invariant ratios independent of the trace convention).

### 6.5 Zel'dovich initial conditions

Set up at $\bar a(t_0) = a_i^\mathrm{start}$ deep in the linear regime (BM96 use $z_\mathrm{start} = 40$; verify insensitivity to starting earlier — BM96 note it holds provided the external tide is included):

$$a_i(t_0) = \bar a(t_0)\big[1 - \lambda_{vi}(t_0)\big], \qquad \dot a_i(t_0) = H(t_0)\,a_i(t_0) - \bar a(t_0)\,H_D(t_0)\,\lambda_{vi}(t_0),$$

with $H(t_0) = H_0 E(\bar a(t_0))$ and $H_D(t_0) = \dot D/D\big|_{t_0} = H(t_0)\,d\ln D/d\ln a\big|_{\bar a(t_0)}$, obtained by differentiating the same $D(a)$ spline used for the external tide.

### 6.6 Freeze-out and the virialization criterion

For each axis independently, once $\dot a_i < 0$ (infall) **and** $a_i(t)$ reaches $a_i = f_r\,\bar a(t)$, freeze it: hold $a_i$ fixed at that value for all later times. Adopt $f_r = 0.18$ (BM96 §2.1.3; reproduces the standard spherical virial density contrast). "Virialization" — the collapse indicator — is the freeze-out of the **last** axis, $\lambda_1$ (smallest eigenvalue), i.e. axis 1 in BM96's numbering; the collapse scale factor $\bar a_c$ is recorded at that moment. Implemented via a `VectorContinuousCallback` in `ellipsoid_freeze_abar`, with `terminate!` fired when axis 1 freezes (or `abar_max`/`tspan_max` is reached, whichever first).

**Freeze-out undershoot caveat.** The discrete $f_r$ freeze-out is an approximation to the true (singularity) collapse, and it *undershoots* the spherical threshold: BM96 (1996) Appendix A state directly that $f_r = 0.18$ gives a linear threshold of **1.61, not 1.69** ("a 5% rise in the virialization redshift"). This implementation reproduces $\approx 1.604$ for the equivalent EdS setup — matching BM96's own quoted number to within 0.4%. So the *raw* spherical ODE result is $\approx 1.60$, not $\Delta_c = 1.686$; the correct target for a spherical sanity check is BM96's $\approx 1.61$, and a large deviation from $\approx 1.61$ (not from $1.686$) indicates a bug. The continuum, no-truncation spherical-collapse limit is exactly $\Delta_c = 1.686$ (verified via the closed-form Kepler/cycloid reduction); the $\sim 5\%$ gap is entirely the freeze-out truncation, and it is what §6.7's spherical renormalization removes.

**Negative-$\lambda$ caveat.** A negative $\lambda_{vi}$ does *not* mean that axis never collapses: for $e_v > 0.33$, $\lambda_{vi}$ can be negative for the 1-axis, yet full collapse (all three axes freezing) can still occur, driven by nonlinear internal tides once the 3-axis has collapsed. An implementation that short-circuits "no collapse" for $\lambda_{vi} < 0$ would be wrong.

**Other BM96 caveats relevant here.** (i) Freeze-out sensitivity grows with ellipticity ($\sim 1\%$ at $e_v = 0.1$ to $4$–$5\%$ at $e_v = 0.3$ for $f_r$ varied $0.177 \to 0.1$, and $10$–$20\%$ at $f_r = 0.01$); BM96 characterize this only up to $e_v \sim 0.3$–$0.4$, while FRMF cells reach up to $e_v \approx 0.46$–$0.5$ at collapse. (ii) The starting redshift must be high enough for the Zel'dovich ICs to be accurate; verify by re-running a subset of table points at higher $z_\mathrm{start}$. (iii) The homogeneous-ellipsoid / tensor-virial approximation is itself approximate — it captures volume-averaged interior dynamics and cannot capture misalignment between internal shear and external tide. (iv) Curvature and $\Lambda$ enter only through the background $H(\bar a)$; only nonrelativistic matter sources the internal (Poisson) term, while vacuum energy contributes only the uniform, shape-independent $H_0^2\Omega_\Lambda a_i$ acceleration. (v) `tspan_max` matters: shapes near the true critical threshold take arbitrarily long to freeze ("critical slowing down"), so a `NaN` from hitting `tspan_max` does *not* mean "does not collapse" — increase `tspan_max` for large-`abar_max` scans rather than misreading it.

### 6.7 The $T(u,s)$ table build

The physical eigenvalues at redshift $z$ are $D(z)\,\lambda_i^\mathrm{lin}$, so the collapse threshold is tabulated as a function of the *physical* shape variables:

$$T(u,s) \equiv \frac{\delta_\mathrm{coll}^\mathrm{phys}(u\delta_c,\, s\delta_c)}{\delta_c}, \qquad u \equiv \frac{v_\mathrm{phys}}{\delta_c} = \frac{D(z)\,v}{\delta_c}, \qquad s \equiv \frac{w_\mathrm{phys}}{\delta_c} = \frac{D(z)\,w}{\delta_c}.$$

$T(u,s)$ is computed once at $z=0$ ($D=1$) and is universal (independent of $\sigma_R$ and $z$). The FRMF collapse criterion at redshift $z$ is

$$\delta_R(\mathbf{x}) > \frac{\delta_c}{D(z)}\;T\!\left(\frac{D(z)\,v_R(\mathbf{x})}{\delta_c},\;\frac{D(z)\,w_R(\mathbf{x})}{\delta_c}\right),$$

which reduces at $z=0$ to $\delta_R > \delta_c\,T(v/\delta_c, w/\delta_c)$ with $T(0,0) = 1$.

**One table entry by bisection** (`bisect_delta_coll`, `table_trial_collapsed`): for a trial trace $\delta$ and fixed $(u,s)$, recover the shape via $e_v = (u+s)\delta_c/(4\delta)$, $p_v = (s-3u)\delta_c/(4\delta)$ (`ev_pv_from_grid`), set the *actual* initial trace $F_\mathrm{pk}(t_0) = \delta \cdot D(\bar a(t_0))/D(1)$ so that the linearly-extrapolated-to-$\bar a=1$ trace equals $\delta$, integrate the ODE to $\bar a = 1$, and check whether axis 1 has frozen by $\bar a = 1$. Bisect on $\delta$ to find the smallest trace $\delta_\mathrm{coll}(u,s)$ that collapses by $\bar a=1$, then $T(u,s) = \delta_\mathrm{coll}(u,s)/\delta_c$. **One full ODE re-integration is needed per bisection step** — the nonlinear $b_i$ feedback precludes any linear rescaling of a single reference run. `build_collapse_table` loops this over the $(u,s)$ grid in parallel (`Threads.@threads`), sharing one read-only growth spline; `save_collapse_table`/`load_collapse_table` persist the result to HDF5.

**Lower-bracket expansion caveat.** $\delta_\mathrm{lo} = \Delta_c = 1.686$ is **not** a safe lower bracket bound and must be verified, not assumed. Because of the §6.6 freeze-out undershoot, $\Delta_c$ itself is typically already inside the collapsed region for the spherical point, so bisecting $[\Delta_c, 8\Delta_c]$ without checking would converge to the fixed lower bound regardless of the true threshold. `bisect_delta_coll` therefore tests $\delta_\mathrm{lo}$ and, if it is already collapsed, halves it repeatedly (up to `max_expand` times) until a non-collapsed point is found before bisecting normally. Points that do not collapse even by $8\Delta_c$ are marked $T = \infty$; empirically the production table has 0% $T = \infty$ over $u\in[0,4], s\in[0,8]$ — a feature of the $(u,s)$ parametrization: as the bisection raises the trial trace, the implied shape $e_v = (u+s)\delta_c/(4\delta)$ shrinks, so more elongated $(u,s)$ points resolve to a larger critical trace at a correspondingly milder shape, and the shape at the resolved threshold never exceeds $e_v \approx 0.46$.

**Spherical renormalization (required, not automatic).** A *raw* table does **not** satisfy $T(0,0) = 1$: it comes out to $\approx 0.95$ (raw $\delta_\mathrm{coll}(0,0) \approx 1.60$), the §6.6 freeze-out undershoot. Since every other barrier (`ConstantBarrier`, the Sandvik polynomial) is anchored to $\Delta_c = 1.686$ at sphericity by construction, using the raw table would give `ODETableBarrier` a spurious $\sim 5\%$ "easier to collapse" bias even for perfectly round cells. `build_collapse_table`'s `normalize_spherical=true` default divides the whole table by its own raw spherical value — computed independently via `bisect_delta_coll(0,0,…)`, not assumed to be `T[1,1]` — so the returned table has $T(0,0) = 1$ exactly. Set `normalize_spherical=false` only to inspect the raw, un-renormalized output.

**Suggested coverage** ($\sim 4\sigma$ of the Doroshkevich distribution of $(v,w)$): $u \in [0,4]$, $s \in [0,8]$, $100\times 200$ points.

### 6.8 The `t_e2_fit` closed form and accuracy

`t_e2_fit` is a fast, branch-free closed-form approximation to the spherically-renormalized $T(u,s)$, fitted to the production table ($100\times 200$, $u\in[0,4]$, $s\in[0,8]$, Planck2015, $z_\mathrm{start}=40$, $f_r=0.18$) by nonlinear least squares with the core region $u+s \le 1.6$ upweighted $50\times$:

$$T_\mathrm{fit}(u,s) = 1 + c_1 u^{e_1} + c_2 s^{e_2} + c_3 u^{e_3} s^{e_4} + c_4 u^{e_3} s^{e_2} + c_5 u^{e_5},$$

with the nine fitted parameters (Levenberg–Marquardt, finite-difference Jacobian):

| param | value | param | value |
|-------|-------|-------|-------|
| $c_1$ | $0.48911847601825$ | $e_1$ | $1.318268877876741$ |
| $c_2$ | $0.15227896612482814$ | $e_2$ | $1.3323232922325796$ |
| $c_3$ | $0.07993528609615337$ | $e_3$ | $0.8373522082193352$ |
| $e_4$ | $0.8951133900103282$ | $c_4$ | $-0.027425105217676313$ |
| $c_5$ | $0.01603996330956442$ | $e_5$ | $0.2$ (fixed, not fit) |

The additive constant is fixed to exactly $1$ (not fit), because $T(0,0)=1$ is a hard physical constraint. The $u^{e_5}$ exponent is likewise fixed: letting it float converged to $\sim 10^{-14}$, which is degenerate — $0^{\mathrm{tiny}} = 0$ while $x^{\mathrm{tiny}} \approx 1$ for any $x>0$, so the fitted function jumped discontinuously right at $u=0$ (correct at the anchor, $\sim 0.8\%$ high everywhere else however close to $u=0$). Accuracy against the renormalized table: mean $0.33\%$, max $1.25\%$ over the full domain; mean $0.37\%$, max $1.23\%$ over the typical-peak core $u+s \le 1.6$; exact ($0.0000\%$) at the origin by construction; cross-checked against 17 independent off-grid points (mean $0.37\%$, max $0.96\%$) with no sign of overfitting. Implemented: `t_e2_fit` (`_t_e2_fit_scalar` core, generic over `Float64`/`Float32`); `u,s` are clamped to $\ge 0$ before the fractional powers for the same roundoff reason as §5.5.

**Sandvik / SMT accuracy comparison.** Against the production table, evaluated the way production actually uses each barrier (directly on a cell's $(u,s)$, no self-consistent trace solving):

- **Sandvik** (`sandvik_delta_cc`, the `DeformationBarrier` formula): mean $\approx 2\%$, max $\approx 8\%$ in the core typical-peak region ($u+s \le 1.6$), essentially **zero signed bias** (mean signed error $+0.07\%$) — scatter, not a systematic overestimate; mean $5.3\%$, max $16\%$ over the full domain (rare, highly elongated shapes).
- **`t_e2_fit`**: mean $0.3$–$0.4\%$, max $\sim 1.3\%$ in both regions (it was fitted directly to this table).
- **SMT eq. (3)** (`smt_delta_cc`): solver-validation only, **not** used in production. It is an *implicit*, self-consistent closed form, $\delta_{cc}/\delta_{sc} = 1 + \beta[5(e_v^2 \pm p_v^2)\,(\delta_{cc}/\delta_{sc})^2]^\gamma$ with $\beta = 0.47$, $\gamma = 0.615$, valid only for modest ellipticities: the super-linear equation ($2\gamma = 1.23 > 1$) has no finite root at all beyond a critical ellipticity ($e_v \approx 0.5$–$0.7$ depending on $p_v$), and even inside SMT's own tested range it disagrees with the ODE by up to $\sim 17$–$22\%$ at $p_v = -0.25$. It is used solely for the §6.6 solver-validation check (`ellipsoid_delta_cc_ode`, `eds_cosmology`).

A fixed-shape, self-consistent-solve comparison (as SMT requires) is the fair *comparison* methodology for SMT, but does **not** match how Sandvik and `t_e2_fit` are evaluated in production; the direct-$(u,s)$ numbers above are the ones to quote for those two. Conclusion: `ODETableBarrier`'s table/fit is measurably but modestly more accurate than Sandvik in the core ($\sim 0.3\%$ vs $\sim 2\%$ mean), the gap growing toward the tail of the domain where the table lookup is the more clearly justified choice.

---

## 7. The three mass-function methods (MassFunction.jl, PeakPatch.jl)

FRMF measures the halo mass function from realizations of the linear density field on an
$N^3$ grid. There are **three** mass-function methods, all sharing a common interface and all
compatible with any of the six barriers (see the `Barrier` module):

| method | function | ensemble | factor | correct for |
|---|---|---|---|---|
| exceedance | `compute_exceedance` | all cells | ×2 (Press–Schechter) | Gaussian only (exact for a constant barrier) |
| shoreline | `compute_shoreline` | all cells | none | Gaussian *and* non-Gaussian |
| peak-patch (peak-radius) | `compute_pp` | local maxima | none | Gaussian *and* non-Gaussian |

The first two differ only in *how cells are counted* and are implemented together in
`src/MassFunction.jl` (a single `_compute_mf` dispatch on `method`); the third lives in
`src/PeakPatch.jl`. All three evaluate the mass function on a common log-uniform
mass–radius grid (§7.1) and share the same keyword/return interface (§7.2).

---

### 7.1 Mass–radius relation and the evaluation grid

A sphere of comoving radius $R$ (in $h^{-1}$ Mpc) encloses mean mass (in $h^{-1}$ M⊙)

$$M = \frac{4}{3}\pi\,\bar\rho_m\,R^3,
\qquad
R(M) = \left(\frac{3M}{4\pi\bar\rho_m}\right)^{1/3},$$

with $\bar\rho_m$ the comoving mean matter density. The smoothing scale $R$ and the halo
mass $M$ are thus interchangeable, and $\sigma_M \equiv \sigma_{R(M)}$.

All three methods evaluate $f(>M,z)$ and $n(M,z)$ on a **log-uniform** grid of smoothing
radii spanning

$$R \in \big[\,3\,\Delta x,\; L/4\,\big],
\qquad
\Delta x = L/N,$$

in $n_R$ points. The lower bound $3\Delta x$ keeps the top-hat filter resolved (a filter of
radius $R$ is sampled by cells of size $\Delta x$), and the upper bound $L/4$ keeps the
sphere comfortably inside the box (so that finite-box effects and the periodic wrap are
small). The grid is produced by

$$R_i = \exp\!\big[\ln R_\mathrm{min} + (i-1)\,\tfrac{\ln R_\mathrm{max}-\ln R_\mathrm{min}}{n_R-1}\big],\quad i=1,\dots,n_R,$$

i.e. uniform in $\ln R$. Because $M\propto R^3$, the mass grid is also log-uniform with
$\mathrm{d}\ln M = 3\,\mathrm{d}\ln R$ — one radius step equals exactly one mass bin.

**Implemented** (all in `MassFunction.jl`):

- `mass_from_R(R, cosmo)` → $M = \tfrac43\pi\bar\rho_m R^3$.
- `R_from_mass(M, cosmo)` → $R = (3M/4\pi\bar\rho_m)^{1/3}$.
- `mass_grid(N, L, cosmo; n_R=30)` → `(R_arr, M_arr)`, the log-uniform $R\in[3\Delta x, L/4]$
  and matching $M$ grids in $n_R$ points. Useful for pre-computing the evaluation grid
  (e.g. for a theoretical curve evaluated on the same grid as an FRMF run).

**Caveat.** Both `compute_exceedance`/`compute_shoreline` and `compute_pp` assert
$R_\mathrm{min} < R_\mathrm{max}$; a box too small or a grid too coarse for any valid
smoothing scale raises an error.

---

### 7.2 Common interface

`compute_exceedance` and `compute_shoreline` share the signature

```julia
compute_*(N, L, z, cosmo; kwargs...) -> NamedTuple
```

`compute_pp` has the same shape but with `z` restricted to a scalar `Float64` (see below).
`cosmo` is a `CosmologyParams`; `N` and `L` are the grid size and box side.

**Keyword arguments** (shared by the two counting methods; `compute_pp` accepts the same
set except as noted):

- `n_R = 30` — number of smoothing radii.
- `seed = 42` — first random seed; realization $r$ uses seed $s_r = \mathrm{seed}+r-1$.
- `Nreal = 1` — number of independent realizations (or *pairs*, when `paired=true`).
- `generator = generate_field` — field generator callable (see below).
- `paired = false` — use Angulo & Pontzen (2016) paired realizations (§8.6).
- `fftw_threads = 1` — threads passed to `FFTW.set_num_threads` for the FFTs.
- `to_device = identity` — array constructor for the compute device (`identity`=CPU,
  `CuArray` for NVIDIA, `ROCArray` for AMD).
- `barrier = ConstantBarrier()` — an `AbstractBarrier` object.
- `show_progress = false` — print a `Progress` bar over realizations.
- `verbose_memory = false` — print live/peak memory (`compute_pp` uses `verbose` instead).

**The barrier argument.** `barrier` is any `AbstractBarrier`, applied uniformly by all three
methods. Concrete types in `Barrier.jl`: `ConstantBarrier` (fixed $\delta_c = 1.686$),
`STBarrier` (Sheth–Tormen moving barrier), `DiffusingBarrier(D_B=0.41)` (Maggiore–Riotto
per-cell stochastic barrier), `DeformationBarrier` (Sandvik ellipsoidal eigenvalue
criterion), `ESPTauBarrier` (trace-free shear-scalar criterion), and `ODETableBarrier`
(BM96 ODE table). The barrier is configured once per run via `setup!(barrier, N, L,
sigma_arr; to_device)`, re-initialized per realization via `reset!(barrier, r, seed)`, and
queried per scale via `compute_step!` / `compute_threshold!`.

**The generator callable.** `generator` must be callable as

```julia
generator(N, L, A, cosmo; seed, anti=false) -> (delta_hat, norm_factor, k_mag)
```

returning the Fourier-space field `delta_hat` (`ComplexF32`, shape `N÷2+1 × N × N`), the
real-space normalization `norm_factor = N^{3/2}/L^{3/2}`, and the wavenumber magnitude grid
`k_mag`. The default `generate_field` produces a Gaussian field; a non-Gaussian field is
obtained by passing a closure, e.g.

```julia
generator = (N,L,A,c; seed=42, anti=false) -> generate_ng_field(N,L,A,c,fNL; seed=seed, anti=anti)
```

The `anti` keyword is required only when `paired=true`.

**Paired realizations.** With `paired=true`, for each seed both the field and its anti-field
(`anti=true`, the sign-flipped field, `-δ̂`) are generated and all statistics averaged over
the pair; this suppresses sample variance by roughly $4\times$ at fixed cost. `Nreal` is then
the number of *pairs*, each costing two field evaluations.

**Redshift.** `z` may be a scalar `Float64` or an `AbstractVector`. Field generation and
top-hat smoothing are done once; only the cheap threshold $\delta_c(z)$ is re-evaluated per
redshift. For **scalar** `z` all returned arrays are 1-D of length `n_R`. For **vector** `z`,
the z-dependent fields (`f`, `n`, `n_std`, `NgtM`, `NgtM_std`, `nu`, `dc`) become 2-D
matrices of shape `(n_R, n_z)`, the z-independent fields stay 1-D, and the NamedTuple gains a
`z` field. **Exception:** `compute_pp` takes a *scalar* `z` only — the peak-radius
bookkeeping (claims, `Rmax`, candidate sorting) is inherently single-redshift.

**Returned NamedTuple fields** (`compute_exceedance` / `compute_shoreline`):

| field | meaning |
|---|---|
| `R`, `M` | smoothing radii [$h^{-1}$ Mpc] and halo masses [$h^{-1}$ M⊙] |
| `f` | mean exceedance/shoreline fraction $f(>M,z)$ over realizations/pairs |
| `n` | halo mass function $\mathrm{d}n/\mathrm{d}\ln M$ [$h^3$ Mpc$^{-3}$], central differences |
| `n_std` | sample std of `n` across realizations (0 for `Nreal=1`); divide by $\sqrt{N_\mathrm{real}}$ for the error on the mean |
| `NgtM` | cumulative $N(>M,z) = \mathrm{ps\_factor}\,\bar\rho_m f(>M)/M$ [$h^3$ Mpc$^{-3}$] |
| `NgtM_std` | sample std of `NgtM` across realizations |
| `sigma_M` | $\sigma_M$ (continuous integral, $z=0$) |
| `sigma_M_box` | $\sigma_M$ integrating only box modes $[k_\mathrm{min}, k_\mathrm{Nyq}]$ |
| `sigma_M_measured` | $\sigma_M$ measured directly from the smoothed field, averaged over realizations |
| `s3_mean` | mean reduced skewness $S_3(R) = \langle\delta^3\rangle/\langle\delta^2\rangle^2$ |
| `s3_std` | sample std of $S_3$ across realizations |
| `nu` | $\nu = \delta_c(z)/\sigma_M$ (2-D when `z` is a vector) |
| `A`, `dc` | normalization amplitude; $\delta_c(z)$ (vector when `z` is a vector) |
| `k_min`, `k_nyq` | IR and UV wavenumber limits of the box: $2\pi/L$ and $\pi N/L$ |

`compute_pp` returns the smaller set `(R, M, n, n_std, n_halos_mean, A, dc, f_min,
barrier_name, radius_mode, interpolate, k_min, k_nyq)` (§7.5).

---

### 7.3 Exceedance (`compute_exceedance`)

The simplest method: for each smoothing radius, count the fraction of cells above the
barrier, multiply by 2 (the Press–Schechter cloud-in-cloud prescription), then differentiate
to obtain $n(M)$. **Implemented** as `compute_exceedance(N, L, z, cosmo; kwargs...)`.

**Algorithm** (per realization):

1. Generate the field `delta_hat` and upload to device.
2. For each $R_i$ (any order, since exceedance is a per-scale one-point statistic):
   a. Smooth: `smooth_field_into!` computes $\delta_{R_i}(\mathbf{x})$
      (top-hat window $W(kR_i)$ applied in Fourier space, then `irfft` and
      `norm_factor`; §2.4).
   b. Compute the threshold for this scale/redshift via the barrier
      (`compute_step!` / `compute_threshold!`).
   c. Record the one-point exceedance fraction
      $$\hat f(R_i, z) = \frac{1}{N^3}\sum_{\mathbf{x}} \mathbf{1}\!\big[\delta_{R_i}(\mathbf{x}) > B_{R_i}(\mathbf{x})\big]$$
      via `exceedance_fraction` (a scalar threshold for `ConstantBarrier`/`STBarrier`;
      a per-cell threshold array otherwise). For a constant barrier the threshold is
      simply $\delta_c(z)$.
3. Average $\hat f$ over realizations (or pairs) to get $f(>M,z)$.
4. Differentiate numerically to obtain the mass function.

**Mass-function conversion.** The halo mass function is

$$n(M,z) = -\mathrm{ps\_factor}\cdot\frac{\bar\rho_m}{M}\,\frac{\partial f}{\partial\ln M},
\qquad
\mathrm{ps\_factor} = 2\ \text{(exceedance)}.$$

Numerically, $\partial f/\partial\ln M$ is evaluated with central differences on the
log-uniform mass grid:

$$n(M_i,z) = -\mathrm{ps\_factor}\,\frac{\bar\rho_m}{M_i}\,
\frac{f(M_{i+1},z)-f(M_{i-1},z)}{\ln M_{i+1}-\ln M_{i-1}},$$

with one-sided differences at the two endpoints. The same factor enters the cumulative
mass function $N(>M,z) = \mathrm{ps\_factor}\,\bar\rho_m\,f(>M,z)/M$. The exceedance
fraction $f$ itself is stored *raw* (un-multiplied); the factor of 2 is applied at the
conversion stage.

**Why the factor of 2.** For a Gaussian field, $P(\delta_R > \delta_c) =
\tfrac12\operatorname{erfc}(\nu/\sqrt2)$ for any filter, so $2\hat f$ reproduces the
Press–Schechter cumulative fraction $f_\mathrm{PS}(>M) =
\operatorname{erfc}(\nu/\sqrt2)$ exactly. The factor of 2 is the PS "cloud-in-cloud"
prescription: it forces the total mass fraction in halos toward 100% as $M\to0$.

**Caveats.**

- For a Gaussian field with a *constant* barrier, `compute_exceedance` reproduces
  Press–Schechter **exactly, up to finite-box effects** (the discretized $\sigma_M$ differs
  from the continuous integral; see `sigma_M` vs `sigma_M_box`).
- Exceedance double-counts mass elements inside larger halos (the cloud-in-cloud problem).
  For **non-Gaussian** fields the one-point exceedance fraction is no longer simply related
  to the mass fraction in halos, and the ×2 factor is an approximation, not an identity. For
  non-Gaussian fields prefer `compute_shoreline` (§7.4).

---

### 7.4 Shoreline (`compute_shoreline`)

The first-upcrossing method, a direct implementation of the BCEK excursion-set algorithm
(Bond, Cole, Efstathiou & Kaiser 1991) on the actual density field. It resolves the
cloud-in-cloud problem *without* any factor-of-2 assumption and is correct for Gaussian and
non-Gaussian fields alike. **Implemented** as `compute_shoreline(N, L, z, cosmo; kwargs...)`.

**Algorithm** (per realization, per redshift):

1. Initialize a boolean shoreline array $\mathrm{Shore}[\mathbf{x}] = \mathrm{false}$ for
   all $N^3$ cells.
2. Choose the decreasing sequence of smoothing radii $R_1 > R_2 > \cdots > R_{n_R}$
   (log-spaced, §7.1).
3. For each $R_i$ in **decreasing** order (large $R$ to small $R$):
   a. Smooth to obtain $\delta_{R_i}(\mathbf{x})$ (§2.4).
   b. Compute the threshold $B_{R_i}$ for this scale/redshift.
   c. For each cell where $\delta_{R_i}(\mathbf{x}) > B_{R_i}(\mathbf{x})$ **and**
      $\mathrm{Shore}[\mathbf{x}] = \mathrm{false}$: set $\mathrm{Shore}[\mathbf{x}] =
      \mathrm{true}$ (a first upcrossing at scale $R_i$).
4. The cumulative shoreline fraction after radius $R_i$ is
   $$F_\mathrm{shore}(>M_i, z) = \frac{1}{N^3}\sum_{\mathbf{x}}\mathrm{Shore}[\mathbf{x}],
   \qquad M_i = \tfrac43\pi\bar\rho_m R_i^3.$$
5. Convert to $n(M,z)$ exactly as in §7.3 but with $\mathrm{ps\_factor} = 1$ (no
   cloud-in-cloud correction; a cell claimed at large $R$ is never re-claimed at smaller
   $R$).

**Primitives.** The per-cell first-upcrossing bookkeeping lives in `GridField.jl`:

- `shore_update!(shore, delta_R, threshold)` — scalar threshold: for each cell with
  `delta_R[i] > threshold` and `shore[i] == false`, set `shore[i] = true`; returns the
  number of newly claimed cells.
- `shore_update_barrier!(shore, delta_R, barrier)` — per-cell barrier array; and the
  `(shore, delta_R, barrier, scale)` variant which multiplies the barrier by a uniform
  `scale` (e.g. $1/D(z)$) before comparison without allocating a scaled copy.

The scalar-threshold path is used for `ConstantBarrier`; the per-cell path for
`DiffusingBarrier`/`DeformationBarrier`/`ESPTauBarrier`/`ODETableBarrier`.

**Caveats.**

- **No factor of 2.** Normalization: $F_\mathrm{shore}(>M,z)\to 1$ as $R\to0$ (all mass
  assigned to some halo scale) and $\to0$ as $R\to\infty$.
- For a Gaussian field with a top-hat filter, the shoreline reproduces the BCEK Monte Carlo
  result, which **differs from Press–Schechter** by $\sim20\%$ near the mass-function peak
  and up to a factor $\sim2$ in the high-mass exponential tail. This is physical — the
  difference between the exact first-upcrossing mass function and the PS prescription —
  not a bug.
- The smoothing loop must run large-$R$ → small-$R$, with enough steps so that
  $\Delta\sigma^2(R)/\sigma^2(R)\ll1$ between successive radii, so first-upcrossing
  assignments are not displaced by one mass bin.

---

### 7.5 Peak-patch (`compute_pp`, peak-radius)

The peak-radius method of Bond & Myers (1996). Unlike the shoreline (which assigns a
trajectory to every cell independently), peak-patch restricts halo candidates to **local
density maxima** and assigns each accepted peak its own spherical Lagrangian patch, whose
radius is the **maximal radius $R_\mathrm{max}$ at which that cell ever cleared the
barrier** — not the smoothing radius at which the peak was found. This is what is meant by
"peak-radius" (as opposed to the earlier peak-patch shoreline method). The full
specification is `FRMF_PR.md`; a concise restatement of steps 1–5 follows.

**Implemented** as `compute_pp(N, L, z, cosmo; kwargs...)` in `PeakPatch.jl`, with a
scalar `z` only. Extra keyword arguments beyond §7.2: `f_min = 0.2`,
`radius_mode = :rmax`, `interpolate = true` (plus `verbose` instead of `verbose_memory`).

**Algorithm** (per realization; radii processed $R_1 > \cdots > R_{n_R}$, i.e. large to
small):

**(a) 26-neighbor local-maximum test.** A cell $\mathbf{x}$ is a local maximum of
$\delta_{R_i}$ if it strictly exceeds all 26 nearest neighbors, with periodic wraparound:

$$\mathrm{IsPeak}(\mathbf{x}) = \bigwedge_{\mathbf{d}\in\{-1,0,1\}^3\setminus\{\mathbf{0}\}}
\delta_{R_i}(\mathbf{x}) > \delta_{R_i}(\mathbf{x}+\mathbf{d}),$$

compared using the raw field values regardless of any cell's claimed status. No Hessian or
extra FFT is required. **Implemented** as `is_local_max26(delta_R, ix, iy, iz, N)` (the
reference form) and an inlined periodic-neighbor-table form used in `compute_pp`'s inner
loop.

**(b) Record $R_\mathrm{max}$.** Write the barrier test in *margin* form
$g_i(\mathbf{x}) \equiv \delta_{R_i}(\mathbf{x}) - B_{R_i}(\mathbf{x})$; the cell clears the
barrier when $g_i > 0$. Because $\delta_R$ at a peak rises monotonically as $R$ falls, each
cell crosses $g=0$ exactly once. Storing $R_\mathrm{max}[\mathbf{x}] = R_i$ at the *first*
grid radius with $g_i > 0$ **floors** the true crossing radius to the grid, biasing every
patch small by up to one full grid step — and since $\mathrm{d}\ln M = 3\,\mathrm{d}\ln R$,
one step is exactly one mass bin (a mass factor $1.47$ at $n_R=30$, i.e. a factor $\sim2$
in $n(M)$ at the $z=5$ slope). So when `interpolate=true` (default) the crossing is located
**between** grid points by linear interpolation of the margin $g$ in $\ln R$, solving
$g=0$:

$$t = \frac{g_{i-1}}{g_{i-1} - g_i},
\qquad
\ln R_\mathrm{max}[\mathbf{x}] = \ln R_{i-1} + t\,(\ln R_i - \ln R_{i-1}),$$

with $g_{i-1}$ the margin at the previous (larger) radius, read from `crit_prev`. Since
$g_{i-1}\le 0 < g_i$ one has $t\in[0,1]$, so $R_i \le R_\mathrm{max} \le R_{i-1}$ — never
smaller than the floored value, never more than one grid step above it. At the first
(largest) radius there is no previous sample; a cell already above the barrier there has its
true crossing outside the grid and stays floored at $R_1$. `crit_prev` is then updated to
$g_i$ for every cell. **Implemented** in `_update_rmax!` / `_assign_rmax`.

Note what is **not** interpolated: `DeltaAtRmax` stores $\delta$ at the *grid* radius where
the crossing was detected, not the interpolated $\delta$ at $R_\mathrm{max}$ — the latter
equals the barrier by construction and so carries no ordering information.

**(c) Candidate peaks.** At each scale, candidates are cells that are **unclaimed** local
maxima **with $R_\mathrm{max} > 0$** (i.e. that have cleared the barrier at some radius
$\ge$ the current one). They are sorted in **descending density at their own
$R_\mathrm{max}$** (`DeltaAtRmax`), approximating Bond & Myers / Sheth–Mo–Tormen's "largest
predicted mass first" ordering — *not* sorted by density at the current scale. **Implemented**
in `_collect_candidates_pr`.

**(d) Claim a spherical patch.** For each candidate (skipping any already swallowed by an
earlier, larger candidate at the same scale), mark as claimed the currently-unclaimed cells
within **Euclidean** distance $R_\mathrm{claim}$ of the peak (periodic; `mod1` wrap). The
claim radius depends on `radius_mode`: `:rmax` (default) uses $R_\mathrm{max}[\mathbf{x}]$;
`:current` uses the current $R_i$. The patch is **not** extended outward to compensate for
cells already claimed — the true boundary between competing peaks is set by the competition
itself. **Implemented** in `_claim_or_discard!`.

**(e) `f_min` discard-vs-reduce threshold.** Let $V_\mathrm{nominal} =
\frac43\pi R_\mathrm{claim}^3/\Delta x^3$ be the nominal patch volume in cells, and
$n_\mathrm{new}$ the number of cells newly claimed. If the surviving fraction
$n_\mathrm{new}/V_\mathrm{nominal} < f_\mathrm{min}$, the candidate is **discarded**: its
cells are reverted to unclaimed and no halo is recorded. Otherwise the claim stands.

**(f) Actual assigned mass and binning.** The recorded mass is the **actual** mass
$$M = \bar\rho_m\,n_\mathrm{new}\,\Delta x^3,$$
*not* the nominal $\frac43\pi\bar\rho_m R_\mathrm{claim}^3$ (which would overstate the mass
whenever overlap occurred). The per-realization halo list is binned into
$n(M) = \mathrm{d}n/\mathrm{d}\ln M$ on the log-uniform `M_arr` via
`bin_halo_catalog(masses, V, M_grid)`, which places each mass in the bin centered on the
nearest grid mass and divides by $V\,\mathrm{d}\ln M$; empty bins return $0.0$ (not `NaN`),
so averaging $0$ across realizations is a legitimate empty-bin estimate. Results are then
averaged over realizations (or pairs).

**Returned fields.** `(R, M, n, n_std, n_halos_mean, A, dc, f_min, barrier_name,
radius_mode, interpolate, k_min, k_nyq)`. `n_halos_mean` is the mean total catalog size per
realization (a diagnostic). Note that peak-patch returns no `f`/`NgtM`/`sigma`/`s3` fields —
the mass function is produced directly from the halo catalog rather than by differentiating
an exceedance fraction.

**Caveats.**

- The 26-neighbor test is sensitive to grid discretization: a true peak is reliably resolved
  only when $\Delta x \ll R_* = \sqrt3\,\sigma_1/\sigma_2$. A refined sub-cell peak finder
  (gradient + Hessian Newton step) is deferred (see §4.2).
- The exclusion zone is a **sphere** — the "binary Lagrangian exclusion" simplification of
  Bond & Myers (1996) — despite the true collapsing region being ellipsoidal. An ellipsoidal
  exclusion zone shaped by $\Psi_{ij}$ is a possible future refinement.
- `interpolate=false` restores the floored $R_\mathrm{max}$; it exists as the *control* for
  measuring the flooring bias (which shrinks only as $1/n_R$), not as a recommended mode.
- `radius_mode = :current` is likewise a diagnostic control: it claims radius $R_i$ (and
  normalizes $f_\mathrm{min}$ by $\frac43\pi R_i^3$), so $R_\mathrm{max}$ acts only as a
  relaxed acceptance test and masses stay bounded by the filter scale. It isolates how much
  of the peak-radius effect comes from the enlarged radius rather than the enlarged
  candidate set.
- In `:rmax` mode a peak found at a small scale can claim a much larger patch; processing
  candidates in descending density at their own $R_\mathrm{max}$ is the ordering that
  approximates "largest predicted mass first" (step c).

For the complete peak-radius specification (including the per-variant barrier expressions
`ConstantBarrier` / `ESPTauBarrier` / `DeformationBarrier` / `ODETableBarrier` and the
justification of the sub-grid interpolation), see `FRMF_PR.md`.

---

## 8. Field generation (`GridField.jl`)

The FRMF package measures the halo mass function from realizations of the linear
density field $\delta(\mathbf{x})$. This section documents the field-generation
routines that turn unit white noise into Gaussian and non-Gaussian density fields,
the Poisson kernel that relates the density to the gravitational potential, and the
paired-realization scheme used for variance suppression. Throughout, $N$ is the
number of cells per side, $L$ the comoving box side ($h^{-1}\,\mathrm{Mpc}$), $P(k)$
the linear matter power spectrum, and $P_\Phi(k) = P(k)/M(k)^2$ the power spectrum of
the gravitational potential.

All generation routines return the Fourier-space field $\hat\delta(\mathbf{k})$ in
*rfft* layout (ComplexF32, shape $(N/2+1, N, N)$), together with the normalization
factor `norm_factor = N^{3/2}/L^{3/2}` and the $k$-magnitude grid `k_mag`. The caller
recovers the real-space field as $\delta(\mathbf{x}) = \mathrm{irfft}[\hat\delta]
\cdot \mathrm{norm\_factor}$.

### 8.1 Gaussian field (`generate_field`)

A Gaussian realization of the linear density field is built from unit white noise in
Fourier space:

1. **White noise** — draw $\eta(\mathbf{x}) \sim \mathcal{N}(0,1)$, an $N^3$ array of
   independent unit Gaussian variates (Float32), seeded by `MersenneTwister(seed)`.
2. **FFT** — $\hat\eta(\mathbf{k}) = \mathrm{rfft}[\eta]$.
3. **Apply power spectrum** — multiply by $\sqrt{P(k)}$ and zero the $k=0$ mode
   (zero mean):

   $$\hat\delta(\mathbf{k}) = \hat\eta(\mathbf{k})\,\sqrt{P(k)}\,\mathbf{1}_{k\neq 0}$$

4. **Normalization** — apply `norm_factor` after the inverse transform:

   $$\delta(\mathbf{x}) = \mathrm{IFFT}[\hat\delta]\cdot\frac{N^{3/2}}{L^{3/2}}$$

The normalization factor $N^{3/2}/L^{3/2}$ guarantees that, for any smoothing radius
$R$, the variance of the top-hat-smoothed field equals the continuous variance,
$\mathrm{Var}[\delta_R] = \sigma_R^2$; at $R = 8\,h^{-1}\,\mathrm{Mpc}$ one recovers
$\mathrm{std}[\delta \ast W_8] = \sigma_8$.

The amplitude $\sqrt{P(k)}$ is evaluated through a 1-D linear-$k$ lookup table
(10,000 points over $[2\pi/L,\ \sqrt{3}\,k_\mathrm{Nyq}]$, $<10^{-4}$ relative error)
rather than a per-cell call to the power spectrum. The $k$-magnitude grid is computed
by `make_k_grid` in the rfft layout (dim 1 via `rfftfreq`, dims 2–3 via `fftfreq`).

**Implemented:** `generate_field(N, L, A, cosmo; seed=42, anti=false)` returns
`(delta_hat, norm_factor, k_mag)`. Setting `anti=true` returns $-\hat\delta$ (§8.6).

### 8.2 The Poisson kernel $M(k)$

At linear order the density contrast is related to the Bardeen gravitational
potential by the Poisson equation in Fourier space,

$$\delta(\mathbf{k}) = M(k)\,\Phi(\mathbf{k}), \qquad
M(k) = \frac{2k^2\,c^2\,T(k)}{3\Omega_m H_0^2}.$$

With $k$ in $h\,\mathrm{Mpc}^{-1}$ and $c/H_0 = 3000\,h^{-1}\,\mathrm{Mpc}$,

$$M(k) = \frac{2k^2\,T(k)\cdot 3000^2}{3\Omega_m}
\qquad (k \text{ in } h^{-1}\,\mathrm{Mpc},\ M \text{ dimensionless}).$$

$T(k)$ is the transfer function and $\Omega_m$ the matter density parameter. The
potential power spectrum follows as

$$P_\Phi(k) = \frac{P(k)}{M(k)^2},$$

nearly scale-invariant ($\propto k^{n_s-1}$) on large scales. The generator for the
potential in §8.3–§8.4 draws $\phi_G$ with this spectrum and converts back to density
with $M(k)$.

**Implemented:** `PowerSpectrum.poisson_kernel(k, cosmo)`; called internally by
`generate_ng_field` / `generate_fk_field` and by the skewness integrals in §9.

### 8.3 Local $f_\mathrm{NL}$ (`generate_ng_field`)

The local (squeezed) non-Gaussianity model perturbs the potential quadratically in a
Gaussian field $\phi_G$:

$$\Phi_\mathrm{NG}(\mathbf{x}) = \phi_G(\mathbf{x}) + f_\mathrm{NL}\left[\phi_G^2(\mathbf{x}) - \langle\phi_G^2\rangle\right].$$

The subtraction of $\langle\phi_G^2\rangle$ enforces zero mean. To leading order in
$f_\mathrm{NL}$ this produces the bispectrum

$$B_\Phi(k_1,k_2,k_3) = 2f_\mathrm{NL}\left[P_\Phi(k_1)P_\Phi(k_2) + P_\Phi(k_1)P_\Phi(k_3) + P_\Phi(k_2)P_\Phi(k_3)\right].$$

The generation pipeline is:

1. **Gaussian potential** — $\hat\phi_G(\mathbf{k}) = \hat\eta(\mathbf{k})\sqrt{P_\Phi(k)}
   = \hat\eta(\mathbf{k})\sqrt{P(k)/M(k)^2}$, with $k=0$ zeroed; $\phi_G(\mathbf{x}) =
   \mathrm{IFFT}[\hat\phi_G]\cdot N^{3/2}/L^{3/2}$.
2. **Non-Gaussian correction in real space** —
   $\Phi_\mathrm{NG}(\mathbf{x}) = \phi_G(\mathbf{x}) + f_\mathrm{NL}[\phi_G^2(\mathbf{x})
   - \langle\phi_G^2\rangle]$.
3. **Back to density** —
   $\hat\delta_\mathrm{NG}(\mathbf{k}) = M(k)\,\mathrm{FFT}[\Phi_\mathrm{NG}](\mathbf{k})/
   \mathrm{norm}$, with $k=0$ zeroed.

For $f_\mathrm{NL}=0$ the pipeline is **algebraically identical** to the Gaussian
`generate_field`: $\Phi_\mathrm{NG}=\phi_G$, and $M(k)\hat\phi_G(k) =
M(k)\sqrt{P(k)/M(k)^2}\,\hat\eta(k) = \sqrt{P(k)}\,\hat\eta(k)$.

The `anti` keyword flips **only the linear part** (§8.6):

$$\Phi^-(\mathbf{x}) = -\phi_G(\mathbf{x}) + f_\mathrm{NL}\left[\phi_G^2(\mathbf{x}) - \langle\phi_G^2\rangle\right].$$

The `zero_pad` keyword controls aliasing (§8.5).

**Implemented:** `generate_ng_field(N, L, A, cosmo, fNL; seed=42, anti=false,
zero_pad=false)`.

### 8.4 Running $f_\mathrm{NL}$ (`generate_fk_field`)

For a scale-dependent amplitude $F(k)$ the bispectrum generalizes to

$$B_\Phi(k_1,k_2,k_3) = 2\left[F(k_1)P_\Phi(k_2)P_\Phi(k_3) + F(k_2)P_\Phi(k_1)P_\Phi(k_3)
+ F(k_3)P_\Phi(k_1)P_\Phi(k_2)\right],$$

realized by the field construction (written in Fourier space):

$$\hat\phi_\mathrm{corr}(\mathbf{k}) = F(k)\,\widehat{\phi_G^2}(\mathbf{k}), \qquad
\Phi_\mathrm{NG}(\mathbf{x}) = \phi_G(\mathbf{x}) + \phi_\mathrm{corr}(\mathbf{x}) - \langle\phi_\mathrm{corr}\rangle.$$

The full pipeline is:

1. $\phi_G(\mathbf{x})$ with spectrum $P_\Phi = P/M^2$ (as in §8.3 step 1).
2. $\widehat{\phi_G^2}(\mathbf{k}) = \mathrm{FFT}[\phi_G^2(\mathbf{x})]$.
3. $\hat\phi_\mathrm{corr}(\mathbf{k}) = F(k)\,\widehat{\phi_G^2}(\mathbf{k})$, with
   $k=0$ zeroed.
4. $\phi_\mathrm{corr}(\mathbf{x}) = \mathrm{IFFT}[\hat\phi_\mathrm{corr}]
   - \langle\phi_\mathrm{corr}\rangle$ (subtract the mean).
5. $\Phi_\mathrm{NG}(\mathbf{x}) = (\pm)\,\phi_G(\mathbf{x}) + \phi_\mathrm{corr}(\mathbf{x})$;
   `anti=true` flips only $\phi_G$.
6. $\hat\delta_\mathrm{NG}(\mathbf{k}) = M(k)\,\mathrm{FFT}[\Phi_\mathrm{NG}](\mathbf{k})/
   \mathrm{norm\_factor}$.

$F(k)$ is an arbitrary callable $F : k \mapsto \mathbb{R}$ with $k$ in
$h\,\mathrm{Mpc}^{-1}$, evaluated on the 3-D magnitude grid. For a **constant**
$F(k)\equiv f_\mathrm{NL}$ this is algebraically equivalent to `generate_ng_field`
(the mean subtraction of step 4 reproduces the $\langle\phi_G^2\rangle$ term).

**Implemented:** `generate_fk_field(N, L, A, cosmo, F; seed=42, anti=false,
zero_pad=false)`. Shape factories for $F(k)$ are provided in §9.3.

### 8.5 Aliasing from $\phi_G^2$ and `zero_pad`

Squaring $\phi_G$ in real space produces a field $\phi_G^2$ whose Fourier support
extends out to $2k_\mathrm{Nyq}$. On the bare $N$-grid those excess modes fold back
(alias) onto the resolved modes, contaminating the non-Gaussian correction.

**Mitigation (`zero_pad=true`)** — zero-pad $\hat\phi_G$ to a $(2N)^3$ grid before
squaring, then truncate back. The Nyquist plane is handled by the standard split
(half the coefficient to $+N/2$, half to $-N/2$), which is required for the upsampled
field to stay real at half-integer points; dropping or duplicating that plane either
loses or double-counts its power. `_zeropad_rfft` / `_truncate_rfft` are exact
inverses (verified by round trip). The bookkeeping differs from the bare-grid path
because `irfft` on the $2N$ grid divides by $(2N)^3 = 8N^3$ (hence the $8\times$
`norm_factor`) and the matching `rfft` sums over $8\times$ as many points (hence the
$1/8$ on the way back). Zero-padding leaves the box size — and therefore every
retained mode's $k$ — unchanged, so $F(k)$ applied after truncation is exact.

**Cost caveat** — padding holds several $(2N)^3$ arrays: $8\times$ memory and $\sim
8\times$ compute for the correction step. At $N=768$ this is $\sim60$ GiB and at
$N=1024$ it is $\sim128$ GiB, which does not fit in 124 GB of RAM. Only step 2 needs
padding: the linear $\phi_G$ is band-limited to the $N$-grid by construction.

**Aliasing magnitude caveat** — for typical parameters ($|f_\mathrm{NL}| \lesssim 100$,
$N \geq 256$) the aliasing error in the power spectrum at $z=0$ is $<0.1\%$ and can
be ignored; zero-padding is only necessary for large $|f_\mathrm{NL}|$ or coarse grids.

**Implemented:** the `zero_pad` keyword of `generate_ng_field` and `generate_fk_field`;
`_zeropad_rfft` / `_truncate_rfft` (internal).

### 8.6 Paired realizations (Angulo & Pontzen 2016)

Pairing pairs each white-noise draw $\eta$ with its sign-flipped counterpart $-\eta$
and averages the two FRMF results, instead of drawing two independent realizations.

**Gaussian case** — the paired field is simply $\delta^- = -\delta^+$.

**Non-Gaussian case** — the anti-field flips **only the linear part**: since
$(\phi_G^-)^2 = (-\phi_G)^2 = \phi_G^2$, the quadratic correction is unchanged:

$$\Phi^+(\mathbf{x}) = \phi_G(\mathbf{x}) + f_\mathrm{NL}[\phi_G^2 - \langle\phi_G^2\rangle],
\qquad
\Phi^-(\mathbf{x}) = -\phi_G(\mathbf{x}) + f_\mathrm{NL}[\phi_G^2 - \langle\phi_G^2\rangle].$$

For running $F(k)$, $\hat\phi_\mathrm{corr}^\pm(\mathbf{k}) = F(k)\,\widehat{(\phi_G^\pm)^2}
(\mathbf{k})$ is identical for both members.

Two properties make pairing valuable:

- **Variance suppression** — the leading sample-variance term in any statistic is odd
  under $\eta\to-\eta$ and cancels in the pair average, giving $\sim4\times$ fewer
  realizations for the same noise level (the "variance suppression factor",
  $\mathrm{VSF} = \mathrm{Var}_\mathrm{rand}/\mathrm{Var}_\mathrm{pair}\approx 4$ for
  the HMF). In the high-mass tail dominated by Poisson shot noise, VSF $\to 1$ (shot
  noise is not reduced by pairing).
- **Signal preservation** — the PNG enhancement from $f_\mathrm{NL}$ is **even** under
  $\eta\to-\eta$, so the non-Gaussian signal is unaffected by the sign flip. This is
  verified directly by measuring the reduced skewness on the paired realizations, which
  must equal the analytical value (§9.1).

**Implemented:** the `anti` keyword of `generate_field`, `generate_ng_field`, and
`generate_fk_field`.

---

## 9. Analytical non-Gaussian reference (`NonGaussian.jl`)

The non-Gaussian halo-mass-function ratios (relative to the Gaussian case) are
predicted from the **reduced skewness** $S_3$ of the smoothed density field. This
section documents the integrals, the ratio formulas, and the $F(k)$ shape factories,
all computed from the continuous (all-$k$) spectra — the analytical reference against
which FRMF realizations are compared.

### 9.1 Skewness integrals

For the local model, the third cumulant of the smoothed density field is

$$\langle\delta_R^3\rangle = 6\,f_\mathrm{NL}\,I(R),$$

with the triple integral

$$I(R) = \int\frac{k_1^2\,dk_1}{2\pi^2}\int\frac{k_2^2\,dk_2}{2\pi^2}
\int_{-1}^{1}\frac{d\mu}{2}\; f(k_1)\,f(k_2)\,g(k_{12}),$$

where

$$f(k) \equiv \frac{P(k)\,W_R(k)}{M(k)},\qquad g(k) \equiv M(k)\,W_R(k),\qquad
k_{12} = \sqrt{k_1^2 + k_2^2 + 2k_1k_2\mu},$$

and $W_R(k) = W(kR)$ is the top-hat window. The **reduced skewness** is

$$S_3(R) = \frac{\langle\delta_R^3\rangle}{\sigma_R^4} = \frac{6\,f_\mathrm{NL}\,I(R)}{\sigma_R^4},$$

a scale-dependent quantity (unlike the equilateral shapes). The derivative
$dS_3/d\ln\sigma_M$ is computed by central differences in $\ln R$ (step $h=0.01$).

Numerically, `skewness_integral_I` evaluates $I(R)$ on a log-$k$ grid
$[10^{-4}/R,\ 10^{4}/R]$ with Gauss–Legendre quadrature over $\mu$; `reduced_skewness_s3`
divides by $\sigma_R^4$ (using `PowerSpectrum.sigma_R`), and `s3_deriv_dlnsig` forms the
derivative.

**Exact redshift scaling** — because $\langle\delta_R^3\rangle \propto D^3$ and
$\sigma_R^4 \propto D^4$, the integral-defined skewness obeys $S_3(M,z) =
S_3(M,0)/D(z)$.

**Empirical fit (Biagetti et al. 2022)** — accurate to $\sim5\%$ for $z \lesssim 10$:

$$S_3(M,z) \approx \frac{1.8\times10^{-4}\,f_\mathrm{NL}}{\sigma_M^{0.838}\,D^{0.162}(z)}.$$

**Implemented:** `skewness_integral_I`, `reduced_skewness_s3`, `s3_deriv_dlnsig`.

### 9.2 HMF ratios

The ratio of non-Gaussian to Gaussian abundance, $R(M,z) = n_\mathrm{NG}/n_\mathrm{G}$,
is predicted in three approximations. Each uses $S_3$ and $dS_3/d\ln\sigma_M$ from §9.1,
and $\sigma_M = \sigma_R$ at $R = (3M/4\pi\bar\rho_m)^{1/3}$.

**`ratio_lv` — LoVerde et al. (2008) Edgeworth expansion.** With $\tilde\delta_c =
\sqrt{q}\,\delta_c(z)$ and $\nu = \tilde\delta_c/\sigma_M$:

$$R_\mathrm{LV}(M,z) = 1 + \frac{\sigma_M^2}{6\,\tilde\delta_c}
\left[S_3\left(\nu^4 - 2\nu^2 - 1\right) + \frac{dS_3}{d\ln\sigma_M}\left(\nu^2 - 1\right)\right].$$

Best for mild PNG ($|S_3|\sigma_M \ll 1$). **Warning:** it can go negative at large
$\nu$ (Edgeworth breakdown).

**`ratio_mvj` — MVJ saddle-point (Baldi et al. 2024, Eq. 4.1).** With
$x = 1 - \tilde\delta_c S_3/3$:

$$R_\mathrm{MVJ}(M,z) = \exp\!\left(\frac{\tilde\delta_c^3 S_3}{6\sigma_M^2}\right)
\left|\frac{\tilde\delta_c}{6\sqrt{x}}\,\frac{dS_3}{d\ln\sigma_M} + \sqrt{x}\right|.$$

Returns NaN when the saddle-point condition fails, $x \leq 0$ (equivalently
$1 - \tilde\delta_c S_3/3 \leq 0$), which occurs at small masses, high $z$, or large
$|f_\mathrm{NL}|$. The absolute value is required because the two terms can have
opposite signs for scale-dependent $S_3$. The Gaussian limit $S_3\to 0$ gives
$R_\mathrm{MVJ}\to 1$.

**`ratio_grossi` — Grossi et al. (2007) all-orders integral.** Resums $S_3\sigma$ to all
orders, preferred for large positive $f_\mathrm{NL}$ where the Edgeworth series fails:

$$P_\mathrm{NG}(>\delta_c) = \frac12 - \frac1\pi\int_0^\infty
\frac{e^{-t^2/2}}{t}\sin\!\left(\nu t + \frac{S_3\sigma_M}{6}\,t^3\right)dt,
\qquad P_G = \frac12\,\mathrm{erfc}\!\left(\frac{\nu}{\sqrt2}\right),$$

with $\nu = \delta_c(z)/\sigma_M$ (no $q$ factor), and $R = P_\mathrm{NG}/P_G$.

**The $q$ fudge factor.** $q$ is a halo-model fudge factor that rescales the collapse
threshold $\delta_c \to \sqrt{q}\,\delta_c$, calibrated against N-body simulations. The
defaults are $q = 0.9$ for `ratio_lv` and $q = 1.5$ for `ratio_mvj`; the literature
values are $q = 1.5$ (Baldi et al. 2024, NG$\pm10^3$ and NG$+10^4$), $q = 4$ (NG$-10^4$),
and $q = 0.75$ (MVJ) / $q = 0.90$ (LV) from Wagner & Verde (2011) for the local shape.
`ratio_grossi` uses no $q$ factor.

**Validity regimes:**

| Formula | Best regime |
|---|---|
| LV Edgeworth (`ratio_lv`) | Mild NG ($S_3\sigma_M \lesssim 0.1$), any mass |
| MVJ saddle-point (`ratio_mvj`) | Large negative $f_\mathrm{NL}$ (exponential suppression) |
| Grossi all-orders (`ratio_grossi`) | Large positive $f_\mathrm{NL}$ (strongly enhanced tail) |

**Implemented:** `ratio_lv`, `ratio_mvj`, `ratio_grossi`.

### 9.3 Running $F(k)$ variants and shape factories

For scale-dependent $F(k)$, the third cumulant is

$$\langle\delta_R^3\rangle = 2\,(I_A + 2\,I_B),$$

with the two integrals

$$I_A = \int\frac{k_1^2 dk_1}{2\pi^2}\int\frac{k_2^2 dk_2}{2\pi^2}
\int_{-1}^{1}\frac{d\mu}{2}\; F(k_{12})\,f(k_1)\,f(k_2)\,g(k_{12}),$$

$$I_B = \int\frac{k_1^2 dk_1}{2\pi^2}\int\frac{k_2^2 dk_2}{2\pi^2}
\int_{-1}^{1}\frac{d\mu}{2}\; F(k_1)\,g(k_1)\,f(k_2)\,f(k_{12}),$$

using the same $f$, $g$, $k_{12}$ as §9.1. The reduced skewness is

$$S_3(R) = \frac{2\,(I_A + 2\,I_B)}{\sigma_R^4}.$$

**Self-consistency** — for constant $F \equiv f_\mathrm{NL}$, $I_A = I_B = f_\mathrm{NL}
\,I(R)$, so $2(I_A + 2I_B) = 6f_\mathrm{NL}\,I(R) = \langle\delta_R^3\rangle$,
recovering §9.1. The running ratios `ratio_lv_running`, `ratio_mvj_running`,
`ratio_grossi_running` are the §9.2 formulas with the running $S_3$ and
$dS_3/d\ln\sigma_M$ substituted.

**Implemented:** `skewness_integrals_running` (returns `(I_A, I_B)`),
`reduced_skewness_s3_running`, `s3_deriv_dlnsig_running`, `ratio_lv_running`,
`ratio_mvj_running`, `ratio_grossi_running`.

**Shape factories** (all return a callable $F: k \mapsto \mathbb{R}$, $k$ in
$h^{-1}\,\mathrm{Mpc}$):

- `make_fnl_tanh(fnl_max, fnl0, cosmo; k0_Mpc=0.05, n_ng=2)` — the Baldi et al. (2024,
  Eq. 2.3) tanh-saturated model:

  $$F(k) = f_\mathrm{NL,max}\,\tanh\!\left(\alpha\,\frac{k}{k_0}\right)^{n_\mathrm{NG}},
  \qquad \alpha = \mathrm{atanh}\!\left(\left|\frac{f_\mathrm{NL,0}}{f_\mathrm{NL,max}}\right|^{1/n_\mathrm{NG}}\right),$$

  with $k_0 = k_{0,\mathrm{Mpc}}/h$ (converts the CMB pivot $0.05\,\mathrm{Mpc}^{-1}$
  to $h\,\mathrm{Mpc}^{-1}$). $\alpha$ is fixed so that $F(k_0) = f_\mathrm{NL,0}$
  exactly. Requires $f_\mathrm{NL,0}$ and $f_\mathrm{NL,max}$ to have the same sign and
  $|f_\mathrm{NL,0}| < |f_\mathrm{NL,max}|$.

- `make_fnl_step(fNL; alpha=1.0, sigma=0.1, k_min=0.15, direction=1)` — a smooth step:

  $$F(k) = \frac{f_\mathrm{NL}}{1+\alpha}\left[\alpha +
  \tanh\!\left(\mathrm{direction}\cdot\frac{k - k_\mathrm{min}}{\sigma}\right)\right].$$

  `direction=+1` is a UV step (rises from $\sim0$ at $k \ll k_\mathrm{min}$ to
  $f_\mathrm{NL}$ at $k \gg k_\mathrm{min}$); `direction=-1` is an IR step.

- `make_fnl_powerlaw(fNL, spectral_index; k_pivot=0.1)`:

  $$F(k) = f_\mathrm{NL}\left(\frac{k}{k_\mathrm{pivot}}\right)^{\mathrm{spectral\_index}}.$$

- `make_fnl_gaussian(fNL_peak, k0; sigma_lnk=1.0)` — a Gaussian peak in $\ln k$:

  $$F(k) = f_\mathrm{NL,peak}\,\exp\!\left[-\frac12\left(\frac{\ln(k/k_0)}{\sigma_{\ln k}}\right)^2\right].$$

---

## 10. Analytical mass functions (`PressSchechter.jl`)

The Gaussian reference mass functions against which the FRMF abundance is checked.
Both are **continuous-integral** references: they integrate $\sigma_M$ over all
wavenumbers (no finite box). The finite-box comparison is made with the box-mode
variants (§10.1) or with a Gaussian `compute_shoreline` run on the identical box
(see §12.1).

### 10.1 Press–Schechter

The Press–Schechter (1974) halo mass function (number per comoving volume per unit
$\ln M$, in $h^3\,\mathrm{Mpc}^{-3}$):

$$n(M,z) = \sqrt{\frac{2}{\pi}}\,\frac{\bar\rho_m}{M}\,
\left|\frac{d\ln\sigma_M}{d\ln M}\right|\,\nu\,e^{-\nu^2/2},
\qquad \nu = \frac{\delta_c(z)}{\sigma_M}.$$

The prefactor $\sqrt{2/\pi} = 2/\sqrt{2\pi}$ carries the cloud-in-cloud factor of 2.
$\sigma_M$ is the $z=0$ variance ($\sigma_M = \sigma_R$ at $R =
(3M/4\pi\bar\rho_m)^{1/3}$); the redshift dependence enters through
$\delta_c(z) = \Delta_c/D(z)$ with $\Delta_c = 1.686$. The logarithmic derivative is
computed by central differences in $\ln R$ ($d\ln\sigma/d\ln M = \tfrac13
\,d\ln\sigma/d\ln R$, step $\epsilon = 10^{-3}$).

The **exceedance form** — the fraction of mass in halos above $M$ — is

$$f({>}M,z) = \frac12\,\mathrm{erfc}\!\left(\frac{\nu}{\sqrt2}\right), \qquad
\nu = \frac{\delta_c(z)}{\sigma_M}.$$

**Box-mode variants** — `ps_hmf_box` and `ps_exceedance_box` evaluate the same formulas
with the box-truncated variance $\sigma_R^\mathrm{box}$ (integrating
$P(k)$ only over $[k_\mathrm{min}, k_\mathrm{max}]$ with $k_\mathrm{min}=2\pi/L$,
$k_\mathrm{max}=\pi N/L$, via `PowerSpectrum.sigma_R_box`). This is the variance the
discrete FRMF field actually carries, so these variants remove finite-box and
UV-cutoff bias in $\sigma$ and isolate purely statistical noise.

**Finite-box caveat** — `ps_hmf_box` only corrects the *variance*; it still carries the
Press–Schechter cloud-in-cloud assumption (the factor of 2). It is **not** the correct
Gaussian reference for the shoreline (first-upcrossing) method, whose top-hat result
deviates from PS by $\sim20\%$ near the mass-function peak and up to a factor $\sim2$
in the high-mass tail (BCEK). The correct Gaussian reference for a finite-box FRMF
comparison is a Gaussian `compute_shoreline` run on the same box (§12.1); for the
simple-exceedance counting the `ps_exceedance_box` form is exact.

**Implemented:** `ps_hmf`, `ps_exceedance`, `ps_hmf_box`, `ps_exceedance_box`.

### 10.2 Sheth–Mo–Tormen

The Sheth–Mo–Tormen (Sheth, Mo & Tormen 2001) mass function accounts for ellipsoidal
collapse and agrees with N-body simulations at the $\sim10$–20% level:

$$n_\mathrm{SMT}(M,z) = \sqrt{\frac{2}{\pi}}\,A\,\frac{\bar\rho_m}{M}\,
\left|\frac{d\ln\sigma_M}{d\ln M}\right|\,\nu\left[1 + \left(q\nu^2\right)^{-p}\right]
e^{-q\nu^2/2},$$

with $\nu = \delta_c(z)/\sigma_M$ and parameters $q = 0.707$, $p = 0.3$,
$A \approx 0.3222$.

**Normalization** — $A$ is fixed by $\int_0^\infty f_\mathrm{SMT}(\nu)\,d\nu = 1$:

$$A = \left\{\int_0^\infty \sqrt{\frac{2}{\pi}}\,\nu\left[1 + (q\nu^2)^{-p}\right]
e^{-q\nu^2/2}\,d\nu\right\}^{-1} \approx 0.3222.$$

**Reduction to Press–Schechter** — SMT reduces to PS for $q=1$, $p=0$, $A=1/2$. The
three differences from PS are: the exponential argument $q\nu^2/2$ (effectively
$\nu \to \sqrt{q}\,\nu \approx 0.841\,\nu$, boosting intermediate masses), the
low-mass power-law enhancement $[1 + (q\nu^2)^{-p}]$, and the normalization
$A \approx 0.3222 \neq 1/2$.

As with PS (§10.1), this is a continuous-integral reference; the finite-box comparison
uses the same $\sigma_R^\mathrm{box}$ substitution or a Gaussian `compute_shoreline`
run, not a direct substitution of `smt_hmf` against a finite-box FRMF realization.

**Implemented:** `smt_hmf(M, z, A, cosmo; q=0.707, p=0.3, A_smt=0.3222)`.

---

## 11. N-body initial conditions (`ICs.jl`)

FRMF measures the halo mass function from *realizations* of the linear density
field. To feed those same fields to an N-body code, the field must be
re-expressed as a **white-noise cube** that the IC code multiplies by its own
transfer function $\sqrt{P(k)}$. The `ICs` module (`src/ICs.jl`) does this
deconvolution and writes the result in the format consumed by the Ginnungagap
IC code.

### 11.1 `ng_whitenoise(delta_hat_ng, A, cosmo, N, L)`

Deconvolve a PNG (or Gaussian) density field into the effective white-noise
field

$$\eta_\mathrm{eff}(\mathbf{x}) = \mathrm{IFFT}\!\left[\frac{\hat\delta_\mathrm{NG}(\mathbf{k})}{\sqrt{P(k)}}\right],$$

so that an N-body IC code which applies the standard Gaussian transfer
$\sqrt{P(k)}$ reproduces $\hat\delta_\mathrm{NG}$ exactly. Implemented in
`ICs.ng_whitenoise`; the signature is

```julia
ng_whitenoise(delta_hat_ng::Array{ComplexF32,3}, A::Float64, cosmo, N::Int, L::Float64) -> Array{Float32,3}
```

**Algorithm.**

1. Build the 3-D wavenumber magnitude grid with `GridField.make_k_grid(N, L)`
   (shape $(N/2+1, N, N)$, Float32, in $h\,\mathrm{Mpc}^{-1}$).
2. Tabulate $1/\sqrt{P(k)}$ on a 10 000-point linear-$k$ lookup table over
   $[k_\mathrm{min},\, \sqrt3\,k_\mathrm{Nyq}]$ with $k_\mathrm{min}=2\pi/L$ and
   $k_\mathrm{Nyq}=\pi N/L$, using `PowerSpectrum.power_spectrum(k, A, cosmo)`
   — the *same* amplitude convention as `GridField.generate_field`.
3. Elementwise, for each mode: `deconv[k] = delta_hat_ng[k] * (1/√P(k))` when
   $k>0$, and `deconv[k] = 0` at the $k=0$ mode (zero-mean constraint). Linear
   interpolation in $k$ within the LUT; the loop is threaded.
4. Return `irfft(deconv, N)` as a `Float32` $(N,N,N)$ real array.

**Properties.** For a Gaussian field ($f_\mathrm{NL}=0$), `ng_whitenoise`
returns the original white noise $\eta(\mathbf{x})$ exactly — the deconvolution
undoes the $\sqrt{P(k)}$ that `generate_field` applied, to Float32 round-trip
precision (verified in the test suite by re-multiplying with $\sqrt{P(k)}$ and
comparing to the input field). For a non-Gaussian field the output departs from
$N(0,1)$ by $O(f_\mathrm{NL}\,\sigma_\phi)$: the non-Gaussian correction is
carried in the effective white noise, which is precisely what lets an
IC code with *no* non-Gaussian machinery of its own evolve a PNG field.

**Caveat.** The deconvolution divides by the *same* $\sqrt{P(k)}$ the IC code
will re-apply. If the two differ — e.g. the field is deconvolved with BBKS but
Ginnungagap re-applies a tabulated spectrum — the evolved field is a hybrid
(§12.6). The deconvolution must use exactly the transfer the IC code will use.

### 11.2 `write_ginnungagap_wn(filename, wn)`

Write a single `Float32` dataset named `"wn"` at the HDF5 root, shape
$(N,N,N)$, with no attributes and no groups beyond the implicit root — the
Ginnungagap white-noise format. Implemented in `ICs.write_ginnungagap_wn`:

```julia
write_ginnungagap_wn(filename::String, wn::Array{Float32,3})
```

The grid size $N$ and box length $L$ are **not** stored in the file; they must
be set in Ginnungagap's `.ini` file (`[WhiteNoiseReader] prefix = <filename>`,
`[Grid] dim1D = N`, `[Cosmology] boxsizeInMpch = L`).

**Tabulated-spectrum IC workflow.** The full pipeline is orchestrated by
`scripts/make_ics.jl`: generate the PNG field, run `ng_whitenoise`, and write
the cube with `write_ginnungagap_wn`. Since 2026-10-15 this defaults to the
tabulated spectrum (`results/Planck_z99.dat`), with the environment variable
`FRMF_IC_PK=bbks` reproducing the historical BBKS-deconvolved ICs. The
deconvolution inside `ng_whitenoise` must use the *same* $\sqrt{P(k)}$ that
Ginnungagap re-applies — otherwise the evolved density field carries one
spectrum's bispectrum imprinted on the other's power spectrum, a hybrid that is
not a self-consistent PNG field. This artifact is harmless for Gaussian runs
(the two factors cancel exactly) but corrupts non-Gaussian runs; see §12.6.
Regenerating the ICs with matching spectra (`scripts/make_ics_baldi_tab.jl`,
`scripts/make_ics_stahl_tab.jl`) makes the artifact disappear.

---

## 12. Notes and caveats (cross-cutting)

Each note states the physical point, the current implementation behaviour, and
the caveat.

### 12.1 Finite-box effects

**Physical point.** The realized field `generate_field` contains only Fourier
modes with $k_\mathrm{min}=2\pi/L \le k \le k_\mathrm{Nyq}=\pi N/L$. Relative to
the continuous theory there are two truncation biases:

- **Infrared (IR):** modes $k<k_\mathrm{min}$ are absent, so the variance
  $\sigma_R^2$ is underestimated at large $R$ (a finite box cannot hold power on
  scales larger than itself).
- **Ultraviolet (UV):** modes $k>k_\mathrm{Nyq}$ are absent, so $\sigma_R^2$ is
  underestimated by
  $$\frac{\sigma_{R,\mathrm{grid}}^2-\sigma_{R,\mathrm{theory}}^2}{\sigma_{R,\mathrm{theory}}^2}
  = -\frac{\int_{k_\mathrm{Nyq}}^\infty P(k)\,W^2(kR)\,k^2\,dk/2\pi^2}{\sigma_R^2},$$
  negligible when the smoothing scale is well above the cell size $R\gg\Delta x$.

**Implementation.** `PowerSpectrum.sigma_R_box` integrates $\sigma_R$ only over
$[k_\mathrm{min},\,k_\mathrm{Nyq}]$, and `PressSchechter.ps_hmf_box` /
`ps_exceedance_box` use it to build a box-limited analytical mass function.

**Sample variance at high mass.** At high mass only a few independent spheres
of radius $R$ fit in the box ($\sim(L/R)^3$), so a single realization is not
ergodic; the measured high-mass tail is shot-noise-dominated. Multiple
realizations — or paired realizations (§13.2) — are required there.

**Caveat.** `ps_hmf_box` is **not** the correct Gaussian reference when
comparing against a `compute_shoreline` / `compute_exceedance` result. The
realized-field pipeline already incorporates the finite-box convolution
implicitly (the rfft construction with top-hat smoothing), so `ps_hmf_box`
double-counts the finite-box effect. The correct Gaussian reference — and the
correct denominator for an $n_\mathrm{NG}/n_G$ ratio — is a *Gaussian*
`compute_shoreline` run at the same $(N,L,z)$, same seeds, and (for NG ratios)
the same `generator` pairing, so that correlated large-scale mode fluctuations
cancel in the ratio.

### 12.2 Redshift dependence of nonlinear barriers

**Physical point.** The eigenvalue differences / shear-shape terms of the
nonlinear barriers are *non-homogeneous* functions of the (z=0-extrapolated)
field, so the redshift factor $D(z)$ must be folded into the shape terms
*before* the fractional powers — not applied as a uniform $/D(z)$ on the
finished z=0 threshold.

**Corrected vs. naive forms.** For the Sandvik threshold
(`GridField.compute_delta_ell!`, `Barrier.DeformationBarrier`), the corrected
condition is

$$\delta_R(\mathbf{x}) > \frac{\delta_c}{D(z)}\left[1 + 0.2809\,\big(D(z)(\lambda_2-\lambda_1)\big)^{1.3557} + 0.070\,\big(D(z)(2\lambda_3-\lambda_2-\lambda_1)\big)^{1.41205}\right],$$

whereas the naive form (an earlier bug, fixed 2026-08-24) divided the whole
z=0 bracket by $D(z)$:

$$\delta_\mathrm{ell}^{\mathrm{naive}} = \frac{\delta_c}{D(z)}\left[1 + 0.2809\,(\lambda_2-\lambda_1)^{1.3557} + 0.070\,(2\lambda_3-\lambda_2-\lambda_1)^{1.41205}\right].$$

The two coincide only at $z=0$. At $z>0$ the naive form inflates the shape
correction by $D(z)^{-\alpha_2}$ instead of the correct $D(z)^{+(\alpha_2-1)}$,
spuriously oversuppressing the mass function (a factor $\sim D(z)^{-1.71}\approx3\times$
at $z=1.45$). The physical argument: $(\lambda_2-\lambda_1)$ are z=0-extrapolated
quantities; their *physical* value at redshift $z$ is $D(z)(\lambda_2-\lambda_1)$,
and the collapse threshold is a fixed function of the physical shape at the
epoch probed (EdS self-similarity), so the fractional power must act on the
physical value. The same correction applies to the ODE-table reduction
(`compute_delta_ell_e2!`, `Barrier.ODETableBarrier`), where $u,s$ already carry
$D(z)$: $u = D(z)(\lambda_2-\lambda_1)/\delta_c$, $s = D(z)(2\lambda_3-\lambda_2-\lambda_1)/\delta_c$.

**ESPτ shear term carries *no* $D(z)$.** For `GridField.compute_esptau_threshold!`
(`Barrier.ESPTauBarrier`) the barrier is

$$B(\mathbf{x}) = \frac{\Delta_c}{D(z)} + \beta\sqrt{\tfrac32}\,\sqrt{\mathrm{tr}\,\bar\Psi_{ij}^2(\mathbf{x})}.$$

The physical barrier is $B_\mathrm{phys} = \Delta_c + \beta\sqrt{3/2}\,\tau_\mathrm{phys}$
with $\tau_\mathrm{phys} = D(z)\,\tau_0$ (the shear invariant is built from
z=0-extrapolated components and grows linearly). Converting to z=0 units by
dividing by $D(z)$ cancels the $D(z)$ on the shear term *because that term is
linear (degree 1) in the field* — the opposite of the Sandvik/ODE-table case,
where the $x^{1.3557}$ nonlinearity lets $D(z)$ survive the $1/D(z)$ outside.
A previous version divided the shear term too, leaving the two terms of the
same barrier in different units and making the shear term too small by a factor
$D(z)$ (2.0$\times$ at $z=1.5$, 4.7$\times$ at $z=5$), lowering the barrier and
inflating the high-$z$ mass function.

**Diffusing barrier walk is *not* divided by $D(z)$.** For
`Barrier.DiffusingBarrier`, only the mean carries the redshift:
$B(\mathbf{x},z)=\delta_c(z)+\mathrm{walk}(\mathbf{x})$, with the walk accumulated in
variance-space increments measured in the same z=0 units as $\sigma_R$. Dividing
the walk by $D(z)$ as well would inflate the per-cell scatter by $1/D(z)$ and
manufacture spurious early upcrossings in its low tail.

All three cases are pinned by the growth-consistency invariant (§13.2) and by
dedicated Dz-placement tests that assert the corrected threshold is *not* equal
to the naive $/D(z)$ rescaling.

### 12.3 Spherical renormalization and the freeze-out undershoot

**Physical point.** Bond & Myers (1996, "BM96") set the freeze-out factor
$f_r=0.18$ (axis freezes when $a_i=f_r\,\bar a$ during infall). Because of the
*discrete* freeze-out truncation, the raw spherical-collapse threshold is
$\approx1.60$–$1.61$, **not** $1.686$ — BM96's own Appendix A quotes "1.61, not
1.69, a 5% rise in the virialization redshift." The continuum (no-truncation)
spherical-collapse limit *is* exactly $\Delta_c=1.686$ (verified independently
via a closed-form Kepler/cycloid reduction), so the undershoot is a known
artifact of the freeze-out device, not new physics.

**Implementation.** The raw `build_collapse_table` output has
$T(0,0)\approx0.95$ (raw $\delta_\mathrm{coll}(0,0)\approx1.60$). The production
table and the closed-form fit `EllipsoidalCollapse.t_e2_fit` are therefore
**renormalized**: `build_collapse_table`'s default `normalize_spherical=true`
divides the whole table by its own raw spherical value, so $T(0,0)=1$ exactly
and the spherical limit is anchored to $\Delta_c=1.686$ like every other barrier
(`ConstantBarrier`, the Sandvik polynomial, SMT eq. (3)). `t_e2_fit(0,0)=1$
exactly by construction.

**Caveat.** Using the *raw* (un-normalized) table for `ODETableBarrier` would
give it a spurious $\sim5\%$ "easier to collapse" bias relative to every other
method, even for perfectly round cells. The renormalization also matters for the
table-bisection lower bracket: $\delta_c=1.686$ is already inside the collapsed
region for near-spherical shapes, so `EllipsoidalCollapse.bisect_delta_coll`
must expand its lower bracket downward rather than assume $\delta_c$ is a safe
non-collapsed bound.

### 12.4 NG signal dilution in the diffusing barrier

**Physical point.** When each cell $\mathbf{x}$ is compared against its own
independent barrier $B[\mathbf{x}]$, the crossing variable is
$Y = \delta_R(\mathbf{x}) - B[\mathbf{x}]$ with $B$ an independent Gaussian.
Then $\sigma_Y^2 = \sigma_R^2(1+D_B) = \sigma_R^2/a$ (peak height
$\nu_Y=\sqrt a\,\nu$) and, because odd cumulants of $B$ vanish,
$S_3^Y = a^2 S_3$. The PNG exponential in the mass-function ratio becomes

$$\frac{\nu_Y^3 S_3^Y}{6} = \frac{(\sqrt a\,\nu)^3 \cdot a^2 S_3}{6} = \frac{a^{7/2}\,\nu^3 S_3}{6}.$$

**Implementation.** `Barrier.DiffusingBarrier(D_B)` performs a per-cell random
walk $B[\mathbf{x}] \mathrel{+}= \sqrt{2D_B\,\Delta s}\,\zeta$ with $D_B=0.41$
(the Sheth–Tormen calibration $a=1/(1+D_B)=0.707$).

**Caveat.** With $D_B=0.41$, $a^{7/2}\approx0.25$: the per-cell barrier noise
suppresses the PNG exponential by a factor of $\sim4$ *in the exponent* relative
to a constant barrier, so the NG/G ratio collapses toward 1 whenever the bare
effect is $\lesssim 1$. The diffusing barrier is therefore useful for testing the
Gaussian HMF with the $\sqrt a\,\delta_c$ substitution, but **not** for
measuring $n_\mathrm{NG}/n_G$; as $D_B\to0$ ($a\to1$) it recovers the constant
barrier, consistent with the observed behaviour.

### 12.5 ODE-table `factor` is a pure height multiplier

**Physical point.** The ODE-table barrier is

$$B = \mathrm{factor} \times \frac{\Delta_c}{D(z)}\,T(u,s),$$

with $u,s$ *always* normalized by the physical $\Delta_c=1.686$:
$u=D(z)(\lambda_2-\lambda_1)/\Delta_c$, $s=D(z)(2\lambda_3-\lambda_2-\lambda_1)/\Delta_c$.
`factor` rescales the barrier *height* only.

**Implementation.** `GridField.compute_delta_ell_e2!` (and hence
`Barrier.ODETableBarrier(factor)`) applies `factor` as a pure amplitude
multiplier on $\Delta_c$, not by substituting $\Delta_c\to\mathrm{factor}\cdot\Delta_c$
everywhere. An earlier version did the latter, which also rescaled $u,s$ and so
queried $T$ at a *different shape* than the cell actually has; because $T$
grows with $u,s$, that partly cancelled the prefactor, leaving `factor=0.84`
worth only 0.862 at $z=5$ and 0.940 at $z=0$ — a redshift-dependent net effect
(because $u,s$ carry $D(z)$).

**Caveat.** The Sheth–Mo–Tormen calibration the factor represents
($\sqrt a=\sqrt{0.707}=0.8408$, the origin of "0.84") is an amplitude rescale,
so the amplitude is where it belongs. This makes `ODETableBarrier(f)` and
`DeformationBarrier(f)` mean the same thing (the latter's shape terms are raw
eigenvalue combinations, not $\Delta_c$-normalized, so it has always been a
clean amplitude factor). `factor=1.0` is unaffected either way. Pinned by the
"factor purity" invariant (§13.2): `got/ref == f` exactly in every cell at every
redshift.

### 12.6 Tabulated power spectrum

**Physical point.** FRMF defaults to the analytic BBKS transfer function, but
the N-body simulations use a tabulated $P(k)$ (`results/Planck_z99.dat`), and
FRMF can read it via `with_pk_table(planck2015(), load_pk_table("results/Planck_z99.dat"))`.
Every spectrum consumer routes through `power_spectrum_unnorm`, so attaching a
`PkTable` switches `sigma_R`, `normalize_amplitude`, field generation, and
`poisson_kernel` together.

**Only the shape is used.** `normalize_amplitude` rescales the amplitude to
$\sigma_8$ regardless, so the table's absolute amplitude is irrelevant — which
is also why a $z=99$ table is fine for a $z=0$ spectrum (linear growth is
scale-independent).

**Units.** `Planck_z99.dat` has $k$ in $h\,\mathrm{Mpc}^{-1}$ and $P$ in
$(h^{-1}\,\mathrm{Mpc})^3$ — FRMF's native units, no conversion. Header line
`# nrows n_s_primordial n_high`, then two columns `k P(k)`; interpolation is
linear in log-log, and outside the tabulated range the spectrum continues as a
power law, $k^{n_s^\mathrm{prim}}$ below the first row and $k^{n_\mathrm{high}}$
above the last (both indices from the header, not from `CosmologyParams`). This
was verified three independent ways (BAO spacing, turnover position, amplitude
grown from $z=99$); a factor-$h$ error would corrupt everything silently.

**σ₈ caveat.** The file's own amplitude grown from $z=99$ gives
$\sigma_8(z=0)=0.8417$ against Planck's 0.834 — a 0.9% gap, which is $\sim3\%$
in $n(M)$ at $10^{13}$ and $\sim10\%$ at $10^{14}\,h^{-1}M_\odot$, comparable to
the discrepancies under investigation. Whichever normalization the IC code used
is the one FRMF comparison runs must adopt; measure it rather than assume it.

**Hybrid-IC artifact.** The existing Baldi/Stahl simulations were seeded from
ICs deconvolved with BBKS (`ng_whitenoise` before tables existed), then
Ginnungagap re-applied the *tabulated* spectrum, so what they evolved is
$\hat\delta_\mathrm{NG}(\mathrm{BBKS})\cdot\sqrt{P_\mathrm{tab}/P_\mathrm{BBKS}}$
— a BBKS-imprinted bispectrum wearing a tabulated power spectrum, not a
self-consistent PNG field. **Gaussian runs are unaffected** (the two spectra
cancel exactly, giving a clean tabulated Gaussian field); only the NG runs are
hybrids. Measured at $N=64$: switching `make_ics.jl` between BBKS and the table
leaves the Gaussian white noise identical to $9.5\times10^{-7}$ while changing
the NG white noise by $\sim11\%$ rms. Regenerating the ICs with matching spectra
(`scripts/make_ics_baldi_tab.jl`, `scripts/make_ics_stahl_tab.jl`) removes the
artifact; see §11.2.

### 12.7 GPU acceleration

**Physical point / interface.** The smoothing loop, per-cell barrier reductions,
and reductions can run on GPU by passing `to_device` to `compute_shoreline` /
`compute_exceedance` / `compute_pp`:

```julia
using CUDA                 # or: using AMDGPU (then to_device=ROCArray)
result = compute_shoreline(N, L, z, cosmo; to_device=CuArray)
```

Dispatch is on array type; FRMF has **no** GPU packages in its own dependencies.

**What runs on device.** `to_device` wraps `delta_hat` and `k_mag` into GPU
arrays once per run; `to_device` is also forwarded to each barrier's `setup!`.
Field generation always runs on CPU. On device:

- `GridField.smooth_field_into!` (`AbstractArray` method) fuses the top-hat
  multiply into one kernel (`_tophat_w32`, hardware-native sin/cos, no LUT).
- `exceedance_fraction`, `measure_skewness`, `measure_rms` use `mapreduce`,
  dispatching to cuBLAS/rocBLAS reduction kernels.
- `_make_irfft_plan` uses plain `plan_irfft` on `AbstractArray` (cuFFT/rocFFT)
  rather than FFTW `MEASURE`.
- For `DeformationBarrier` / `ODETableBarrier` / `ESPTauBarrier`, the six-FFT
  `compute_psi_tensor!` and the per-cell reduction (`compute_delta_ell!` /
  `compute_delta_ell_e2!` / `compute_esptau_threshold!`) run on device; the
  eigenvalue solve runs in Float32 on GPU (vs Float64 on CPU), validated to
  worst-case $\sim2\times10^{-5}$ relative error in $\delta_\mathrm{ell}$. Only
  the nonlinear per-cell threshold array is downloaded to CPU, right before the
  CPU-only `shore_update_barrier!`; `compute_pp` downloads to CPU before the
  inherently CPU-sequential peak-scan/patch-claim step.

**VRAM estimates.** `compute_shoreline`'s own arrays: $\sim230$ MB at $N=256$,
$\sim1.85$ GB at $N=512$, $\sim15$ GB at $N=1024$. The deformation/ODE-table
barriers add far more (six $\Psi_{ij}$ real arrays plus k-grids and Fourier
scratch): $\sim58$ GiB of device arrays at $N=1024$ (24 GiB of it the $\Psi_{ij}$
tensors). The zero-padded NG pipeline is the other large consumer: ~60 GiB at
$N=768$ and ~128 GiB at $N=1024$.

**Caveat.** CUDA/AMDGPU are **not** in `Project.toml` — they are loaded by the
user from their global environment, and installed once there rather than as
hard project dependencies (which would require GPU hardware on every machine).
The two GPU testsets therefore skip gracefully when CUDA is absent (§13.3).

---

## 13. Test strategy (`test/runtests.jl`)

### 13.1 Suite structure by theme

The suite (`test/runtests.jl`) is organized as nested `@testset` blocks grouped
by physics theme, all run unconditionally except the two GPU testsets:

- **Cosmology / linear theory.** `planck2015` parameters, `rho_bar_m`,
  `hubble_E`, `transfer_function` ($T(k\to0)\to1$, monotone), top-hat window
  (continuity across the Taylor cutoff), `normalize_amplitude`→$\sigma_8$,
  `growth_factor`, `delta_c`, mass–radius round-trip, k-grid layout.
- **NG field generation.** `generate_ng_field` ($f_\mathrm{NL}=0$ identity,
  finite $f_\mathrm{NL}\ne0$), `measure_skewness`, `generate_fk_field`
  ($F=\mathrm{const}$ reproduces `generate_ng_field`; tanh/step/power-law/
  Gaussian $F(k)$ constructors), running skewness integrals self-consistency.
- **PkTable / zero-pad.** tabulated $P(k)$ round-trips the analytic BBKS
  spectrum; the tracked `Planck_z99.dat` loads and behaves sanely; the
  zero-pad/truncate helpers give an exact band-limited round trip (regression
  test for a Nyquist-plane split bug).
- **Shoreline / exceedance mass functions.** `compute_shoreline` /
  `compute_exceedance` basics, multi-z consistency, `NgtM`/`n`/`f` shapes and
  non-negativity, per-barrier runs, `ps_hmf`/`smt_hmf`/`ps_exceedance`
  analytical references.
- **Eigenvalues / deformation thresholds.** `symmetric3x3_eigenvalues`
  (ordering, trace identity, Float32 typing), `compute_delta_ell!` (spherical
  limit, asphericity raises threshold, `factor` rescales $\Delta_c$, threading
  regression, near-degenerate guard), `compute_psi_tensor!` trace identity.
- **ESPTau physics.** `compute_esptau_threshold!` (spherical limit, $\beta$
  rescaling), $\tau\sim\chi(5)$ normalization for Gaussian ICs,
  `ESPTauBarrier` in `compute_shoreline`.
- **Redshift-dependence of nonlinear barriers.** Dz placement (correct vs naive
  forms must differ; spherical limit still $\delta_c/Dz$), the
  `compute_step!`/`compute_threshold!` contract, vector-z vs scalar-z
  consistency for shear barriers.
- **Ellipsoidal collapse.** `t_e2_fit` accuracy vs the true ODE, spherical
  renormalization ($T(0,0)=1$), `t_e2_fit_delta_cc` self-consistency and
  spurious-root guard, $b_i$ sum identity, spherical calibration ($\approx1.61$),
  table sanity.
- **Peak-patch.** `is_local_max26`, `bin_halo_catalog`, `compute_pp` basics and
  paired mode, `barrier` kwarg wiring, peak-radius (`:rmax` vs `:current`) mass
  budget and interpolation bounds.
- **ICs.** `ng_whitenoise` (Gaussian round-trip, NG differs), `write_ginnungagap_wn`.
- **GPU.** two `@test_skip`-guarded testsets (see §13.3).

### 13.2 Key physical invariants the suite pins

Each entry lists the invariant and what it catches.

- **Growth consistency.** $n(M,z)$ must equal $n(M,z=0)$ in a cosmology with
  $\sigma_8\to\sigma_8 D(z)$, *bit-for-bit* (exact `==` for shoreline
  fractions/n and peak-patch halo counts), because the seed fixes the white
  noise so the $z=0$ field is exactly $D(z)$ times the $z$ field and every
  consistently-scaled barrier reproduces the identical mass function. A
  companion sensitivity check rebuilds with the *wrong* scaling
  ($\sigma_8 D^2$) and asserts the match breaks, so the test cannot pass
  vacuously. **Catches** any stray $D(z)$ anywhere in an acceptance path — it
  caught the ST-barrier and diffusing-barrier bugs (factors 6.6 and 3.9 in the
  median, respectively) and the ESPτ shear-term bug (factor 2.19 at $z=5$).
- **Determinism.** Same seed → same result, exact `==`, across every entry
  point and barrier. **Catches** any hidden nondeterminism (RNG reseeding,
  threading races, uninitialized scratch).
- **Normalization.** $\sigma_R(8)=\sigma_8$ (from `normalize_amplitude`);
  $T(k\to0)=1$; $T(0,0)=1$ (spherically renormalized table and `t_e2_fit`);
  $\sum_i b_i=2$ exactly for any $(a_1,a_2,a_3)$ (isolates the Carlson $R_D$
  evaluation); BM96 spherical calibration $\approx1.61$ (targets BM96's own
  quoted freeze-out undershoot, not 1.686). **Catches** amplitude, transfer,
  and self-energy normalization errors.
- **Spherical limits.** For a spherical cell both Sandvik and ESPτ corrections
  vanish and the ODE-table fit gives $T=1$, so every barrier reduces to
  $\delta_c$ (or $\delta_c/Dz$) independent of the common eigenvalue. **Catches**
  sign/ordering errors that would make a round cell look aspherical.
- **Dz placement.** The corrected z-dependent threshold must *not* equal the
  naive whole-array $/Dz$ rescaling (`@test !(thr_correct ≈ thr_naive)`), while
  the spherical limit still reduces to $\delta_c/Dz$. **Catches** a regression
  of the 2026-08-24 redshift fix back to the old (physically wrong) behaviour.
- **Paired cancellation.** Gaussian paired realizations give $S_3=0$ *exactly*
  per pair (because $\delta^-=-\delta^+$), while PNG survives pairing
  ($S_3\ne0$). **Catches** an incorrect `anti` implementation and any error that
  would leak the linear part into the even (signal-carrying) part.
- **Factor purity.** For the ODE-table barrier, `got/ref == f` exactly in every
  cell at every redshift (and `factor=1.0` is the bit-for-bit identity), with
  the Sandvik barrier agreeing as a clean amplitude factor. **Catches** the old
  bug where `factor` was applied via $\Delta_c\to f\Delta_c$ (which also rescaled
  $u,s$ and made the effect redshift-dependent).
- **$\tau\sim\chi(5)$.** For Gaussian ICs, $\langle\tau^2\rangle=5$ with no free
  parameters. **Catches** an overall normalization error in the ESPτ shear
  scalar that the fixed spherical-limit tests cannot see (those are insensitive
  to a rescaling of $\tau$).
- **Float32 ≡ Float64.** The GPU/Float32 eigenvalue solve must match the
  CPU/Float64 path to $<10^{-3}$ worst-case relative error in $\delta_\mathrm{ell}$
  over realistic plus adversarial near-degenerate matrices. **Catches** a
  precision regression in the broadcast path (bound $\sim40\times$ looser than
  the measured worst case $2.1\times10^{-5}$).
- **GPU ≡ CPU.** GPU `compute_pp` must reproduce the CPU total halo count exactly
  and the binned $n(M)$ to $<5\%$ (bitwise array agreement is *not* required,
  since the GPU eigenvalue solve is Float32); GPU `compute_shoreline` must
  reproduce CPU fractions to `atol=1e-5`. **Catches** `to_device` wiring errors
  (notably the 2026-08-24 bug where `compute_shoreline` never forwarded
  `to_device` to barrier `setup!`).
- **Mass budget.** In peak-patch, patches are disjoint (each cell claimed once),
  so the total claimed mass cannot exceed the box mass:
  $0 < \sum n(M)M\,\Delta\ln M / \bar\rho_m \le 1$. **Catches** a halo recorded
  with its nominal volume instead of its actually-claimed cell count.

### 13.3 GPU testsets and unconditional coverage

The two GPU testsets — `compute_pp GPU (to_device=CuArray)` and
`compute_shoreline GPU (to_device=CuArray)` — guard CUDA availability at runtime
(`using CUDA; CUDA.functional()` inside a `try`) and emit `@test_skip "CUDA not
functional on this machine"` when CUDA is absent; on a CUDA machine they verify
the GPU/CPU invariants of §13.2. Everything else in the suite runs
unconditionally — including the test that loads the *tracked*
`results/Planck_z99.dat`, whose absence is a failure rather than a reason to
skip (an `isfile` guard there would silently drop the assertions).

---

## Appendix A. Notation quick reference

| Symbol | Definition |
|--------|-----------|
| $N$ | Grid cells per dimension |
| $L$ | Box side length [$h^{-1}$ Mpc] |
| $\Delta x = L/N$ | Grid cell size [$h^{-1}$ Mpc] |
| $k_\mathrm{Nyq} = \pi N/L$ | Nyquist wavenumber [$h\,\mathrm{Mpc}^{-1}$] |
| $\bar\rho_m$ | Mean comoving matter density [$h^2 M_\odot\,\mathrm{Mpc}^{-3}$] |
| $P(k)$ | Linear matter power spectrum at $z=0$ [$(h^{-1}\,\mathrm{Mpc})^3$] |
| $P_\Phi(k) = P(k)/M^2(k)$ | Gravitational-potential power spectrum |
| $M(k) = 2k^2 T(k)\times3000^2/(3\Omega_m)$ | Poisson kernel (dimensionless, $k$ in $h\,\mathrm{Mpc}^{-1}$); written $\mathcal{M}(k)$ elsewhere |
| $W(x) = 3(\sin x - x\cos x)/x^3$ | Top-hat window function, $x=kR$ |
| $\sigma_R$ | RMS density fluctuation smoothed on scale $R$ |
| $\Delta_c = 1.686$ | Spherical-collapse threshold (EdS) |
| $D(z)$ | Linear growth factor, normalized to 1 at $z=0$ |
| $\delta_c(z) = \Delta_c/D(z)$ | Linearly extrapolated collapse threshold at $z$ |
| $S_3(M) = \langle\delta_R^3\rangle/\sigma_R^4$ | Reduced skewness at mass $M$ |
| $\nu = \delta_c(z)/\sigma_M$ | Peak height |
| $n(M,z) = dn/d\ln M$ | Halo mass function [$h^3\,\mathrm{Mpc}^{-3}$] |
| $R(M,z) = n_\mathrm{NG}/n_G$ | Non-Gaussian mass-function ratio (not to be confused with the smoothing radius $R$) |
| $\Psi_{ij}(\mathbf{x})$ | Deformation tensor at cell $\mathbf{x}$; IFFT of $(k_i k_j/k^2)\hat\delta_R(\mathbf{k})$ |
| $\lambda_1\le\lambda_2\le\lambda_3$ | Ascending eigenvalues of $\Psi_{ij}$; satisfy $\sum_i\lambda_i=\delta_R$ |
| $\delta_\mathrm{ell}$ | Asphericity-dependent collapse threshold (Sandvik polynomial or ODE-table form) |
| $v = \lambda_2-\lambda_1$ | Sandvik oblate shape variable |
| $w = 2\lambda_3-\lambda_2-\lambda_1$ | Sandvik prolate shape variable |
| $u = D(z)\,v/\delta_c$ | Dimensionless oblate variable tabulated in $T(u,s)$ |
| $s = D(z)\,w/\delta_c$ | Dimensionless prolate variable tabulated in $T(u,s)$ |
| $T(u,s)$ | ODE-table collapse threshold, $\delta_\mathrm{coll}(u,s)/\delta_c$ |
| $b_i$, $b_i'=b_i-2/3$ | Ellipsoid self-energy integrals (Carlson $R_D$); $\sum_i b_i=2$ exactly |
| $e_v$ | Shear ellipticity, $(v+w)/(4F_\mathrm{pk})$ or $(\lambda_3-\lambda_1)/(2\delta_R)$ |
| $p_v$ | Prolateness, $(w-3v)/(4F_\mathrm{pk})$ or $(\lambda_3+\lambda_1-2\lambda_2)/(2\delta_R)$ |
| $F_\mathrm{pk}$ | BM96 linear trace of the deformation tensor |
| $f_r = 0.18$ | BM96 radial freeze-out factor; axis freezes at $a_i=f_r\bar a$ during infall |
| $\tau$ | ESPτ shear scalar, $\propto\sqrt{\mathrm{tr}(\bar\Psi_{ij}\bar\Psi_{ij})}$; $\chi(5)$-distributed for Gaussian fields |
| $R_\mathrm{max}$ | Peak's maximal barrier-clearing radius (peak-patch `:rmax` radius rule) |
| $f_\mathrm{min}$ | Peak-patch discard-vs-reduce threshold: minimum surviving fraction of a candidate's nominal volume to be recorded as a halo rather than discarded |
