# Field Realization of Mass Function (FRMF) — Physics and Mathematics Reference

This document is the complete physics and mathematics specification for the FRMF project. It is self-contained and intended as context for a separate coding implementation. No code structure is prescribed; only formulas and algorithms are given.

---

## 1. Cosmological Background

### 1.1 Parameters

Use Planck 2015 (consistent with Baldi et al. 2024):

| Symbol | Value | Description |
|--------|-------|-------------|
| $\Omega_m$ | 0.3175 | Matter density parameter |
| $\Omega_\Lambda$ | $1 - \Omega_m$ | Dark energy (cosmological constant) |
| $\Omega_b$ | 0.049 | Baryon fraction |
| $h$ | 0.6711 | Dimensionless Hubble constant ($H_0 = 100h$ km/s/Mpc) |
| $n_s$ | 0.9624 | Primordial scalar spectral index |
| $\sigma_8$ | 0.834 | RMS linear density fluctuation in spheres of $8\,h^{-1}$ Mpc |

All distances are in $h^{-1}$ Mpc and all masses in $h^{-1} M_\odot$ throughout unless otherwise stated.

### 1.2 Background densities

Critical density:
$$\rho_c = \frac{3H_0^2}{8\pi G}$$

Mean comoving matter density:
$$\bar\rho_m = \Omega_m \rho_c$$

Numerically, with $H_0 = 100h$ km/s/Mpc, $G = 4.302 \times 10^{-3}$ pc $M_\odot^{-1}$ (km/s)$^2$:
$$\bar\rho_m \approx 2.775 \times 10^{11}\, \Omega_m\, h^2 \quad [h^2 M_\odot / \mathrm{Mpc}^3] = 2.775 \times 10^{11}\, \Omega_m \quad [M_\odot h^2 / \mathrm{Mpc}^3]$$

In simulation units ($h^{-1} M_\odot$ and $h^{-1}$ Mpc), one uses CGS: set $G$, compute $H_{0,s} = H_0 \times 10^5 / \mathrm{Mpc}_\mathrm{cgs}$, then $\rho_c = 3H_{0,s}^2/(8\pi G)$ in CGS and convert. See code/PS.ipynb for the explicit conversion chain.

### 1.3 Hubble function

$$E(a) \equiv \frac{H(a)}{H_0} = \sqrt{\frac{\Omega_m}{a^3} + \Omega_\Lambda}$$

where $a = 1/(1+z)$ is the scale factor.

---

## 2. Linear Power Spectrum

### 2.1 BBKS Transfer Function

The Bardeen-Bond-Kaiser-Szalay (1986) transfer function for cold dark matter (CDM) with baryons gives the linear transfer function as a function of wavenumber. With $k$ in Mpc$^{-1}$:

$$q \equiv \frac{k}{\Omega_m h^2 \; \mathrm{Mpc}^{-1}}$$

$$T(k) = \frac{\ln(1 + 2.34q)}{2.34q} \left[1 + 3.89q + (16.1q)^2 + (5.46q)^3 + (6.71q)^4\right]^{-1/4}$$

For $q \to 0$: $T \to 1$. The function $\ln(1+x)/x \to 1$ as $x \to 0$; implement with a Taylor expansion or conditional to avoid $0/0$.

Note: $k$ must be in Mpc$^{-1}$ in the $q$ formula above. If working in $h$ Mpc$^{-1}$, substitute $k \to kh$ in $q = (kh)/(\Omega_m h^2) = k/(\Omega_m h)$.

### 2.2 Linear Matter Power Spectrum at $z = 0$

$$P(k) = A \, k^{n_s} \, T^2(k)$$

where $A$ is the normalization amplitude set by $\sigma_8$ (see §2.4). Here $k$ is in $h$ Mpc$^{-1}$ and $P(k)$ is in $(h^{-1}\,\mathrm{Mpc})^3$.

### 2.3 Top-hat Window Function

The spherical top-hat filter in Fourier space:

$$W(x) = \frac{3[\sin x - x\cos x]}{x^3}, \qquad x \equiv kR$$

Taylor expansion near $x = 0$: $W(x) = 1 - x^2/10 + x^4/280 - \cdots$; use this for $|x| < 10^{-3}$ to avoid numerical cancellation.

### 2.4 Variance $\sigma_R$ and Normalization

The variance of the linear density field smoothed on comoving radius $R$:

$$\sigma_R^2 = \frac{1}{2\pi^2} \int_0^\infty k^2\, dk\, P(k)\, W^2(kR)$$

The normalization condition is $\sigma_{R=8} = \sigma_8$ with $R = 8\,h^{-1}$ Mpc:

$$A = \frac{\sigma_8^2}{\sigma_{R=8}^2\big|_{A=1}}$$

Compute $\sigma_{R=8}$ numerically in log-$k$ coordinates: let $u = \ln k$, then $\sigma_R^2 = (1/2\pi^2)\int e^{3u} P(e^u) W^2(e^u R)\, du$.

### 2.5 Mass–Radius Relation

A sphere of comoving radius $R$ encloses mean mass:
$$M = \frac{4}{3}\pi\bar\rho_m R^3$$

$$R(M) = \left(\frac{3M}{4\pi\bar\rho_m}\right)^{1/3}$$

So $\sigma_M \equiv \sigma_{R(M)}$.

---

## 3. Growth Factor and Collapse Threshold

### 3.1 Linear Growth Factor

The growing mode solution to the linear growth equation in a flat $\Lambda$CDM universe (Heath 1977):

$$D(a) = H(a) \int_0^a \frac{da'}{[a' H(a')]^3 / H_0^3}$$

In terms of $E(a) = H(a)/H_0$:

$$D(a) = E(a) \int_0^a \frac{da'}{[a' E(a')]^3}$$

Normalize to $D(z=0) = 1$: compute $D_0 = D(a=1)$ and use $D(z) \equiv D(a)/ D_0$.

Implementation note: the integrand $1/[a'E(a')]^3$ diverges as $a' \to 0$ but is integrable; use a small lower limit $a_\mathrm{min} = 10^{-4}$ and verify convergence. Alternatively, a numerically stable form uses the substitution $a' = t^{2/3}$.

The code in PS.ipynb uses an equivalent decomposition:
$$D(a) = \sqrt{\Omega_\Lambda a^3 + \Omega_m} \cdot a^{-3/2} \int_0^a \frac{a'^{3/2}\, da'}{(\Omega_\Lambda a'^3 + \Omega_m)^{3/2}}$$

which avoids the cusp by keeping the integrand finite at $a=0$ as $a^{3/2}/\Omega_m^{3/2}$.

### 3.2 Linear Collapse Threshold

Spherical collapse in an Einstein–de Sitter (EdS) universe gives the critical overdensity:
$$\Delta_c = 1.686$$

The linearly extrapolated threshold at redshift $z$ (equivalently, $\sigma_M$ evaluated at $z$ vs $z=0$):
$$\delta_c(z) = \frac{\Delta_c}{D(z)}$$

where $D(z)$ is normalized to $D(z=0) = 1$. This enters all mass function calculations.

The $\Lambda$CDM correction to $\Delta_c$ is small ($< 1\%$ for $z < 2$) and commonly absorbed into simulation-calibrated fudge factors; use the EdS value throughout.

### 3.3 Non-constant barrier variants

The constant barrier $B = \delta_c$ is the simplest model. Two physically motivated extensions relax this assumption and produce mass functions closer to N-body simulations. Both are straightforward to implement in FRMF by modifying the threshold comparison in §5.5.

#### 3.3.1 Sheth-Tormen moving barrier

Motivated by ellipsoidal collapse (Sheth, Mo & Tormen 2001; Sheth & Tormen 2002). The barrier height increases with the variance $s = \sigma_R^2$ — less massive (higher-$s$) halos require a higher overdensity to collapse against the restoring tidal force of their surroundings:

$$B_\mathrm{ST}(s) = \Delta_c\sqrt{a}\left[1 + b\left(\frac{s}{a\Delta_c^2}\right)^c\right]$$

with $a = 0.707$, $b = 0.485$, $c = 0.615$. The factor $\sqrt{a}$ sets the large-mass ($s \to 0$) limit to $\sqrt{a}\,\Delta_c \approx 0.841\,\Delta_c$.

**Implementation**: at each smoothing scale $R$, compute $s_R = \sigma_R^2$ and evaluate $B_\mathrm{ST}(s_R)$. Replace $\delta_c(z)$ with $B_\mathrm{ST}(s_R)/D(z)$ in all threshold comparisons. The barrier is scale-dependent but spatially uniform — the same threshold applies to every cell at a given $R$.

**Expected behavior**: relative to the constant-barrier PS, the ST barrier suppresses the abundance of low-mass halos (higher effective $\delta_c$ for small halos) and boosts massive halos (the $\sqrt{a}$ reduction at large mass). This is the dominant correction that brings PS into agreement with N-body at the 20% level.

#### 3.3.2 Maggiore & Riotto diffusing barrier

Motivated by the stochastic nature of halo collapse (Maggiore & Riotto 2010, Paper II; [[wiki/papers/Maggiore_2010_ApJ_717_515.md]]). The collapse threshold is not a fixed number but a random variable: each proto-halo collapses at a slightly different overdensity due to local asphericity, tidal environment, and merger history. In the path-integral excursion set, this is modelled as a barrier $B(s)$ that performs a random walk with diffusion coefficient $D_B$:

$$\langle [B(s_1) - B(s_2)]^2 \rangle = 2D_B |s_1 - s_2|$$

The net effect, after averaging over barrier realizations, is that the collapse threshold is replaced by:

$$\delta_c \;\to\; \sqrt{a}\,\delta_c, \qquad a = \frac{1}{1 + D_B}$$

Calibrated value: $D_B \approx 0.25$–$0.41$ depending on halo finder and mass definition, giving $\sqrt{a} \approx 0.85$–$0.89$. For SO halos (consistent with Sheth-Tormen $a = 0.707$): $D_B \approx 0.41$.

**Implementation — Method C (independent marginal draws):**

At each smoothing scale $R$, for every cell $\mathbf{x}$, draw an independent random threshold:
$$B_\mathbf{x} \sim \mathcal{N}\!\left(\delta_c, \;\sigma_B\right), \qquad \sigma_B = \sqrt{D_B}\,\sigma_R$$

Count a cell as collapsed if $\delta_R(\mathbf{x}) > B_\mathbf{x}$. Averaging over the barrier draws, the fraction of cells with $\delta_R(\mathbf{x}) > B_\mathbf{x}$ equals:

$$P(\delta_R > B_\mathbf{x}) = \frac{1}{2}\,\mathrm{erfc}\!\left(\frac{\delta_c}{\sqrt{2(1+D_B)}\,\sigma_R}\right) = \frac{1}{2}\,\mathrm{erfc}\!\left(\frac{\sqrt{a}\,\delta_c}{\sqrt{2}\,\sigma_R}\right)$$

which is exactly the PS exceedance probability with $\delta_c \to \sqrt{a}\,\delta_c$. Method C therefore analytically recovers the diffusing-barrier result without any path-integral computation. In a finite realization, it additionally introduces cell-to-cell barrier scatter.

**Equivalent formulation**: instead of drawing $B_\mathbf{x}$ per cell, one can add independent Gaussian noise to each cell's density value before comparing to $\delta_c$:
$$\tilde\delta_R(\mathbf{x}) = \delta_R(\mathbf{x}) + \varepsilon_\mathbf{x}, \qquad \varepsilon_\mathbf{x} \sim \mathcal{N}(0, \sigma_B)$$
then count cells with $\tilde\delta_R(\mathbf{x}) > \delta_c$.

**Implementation — Method D (correlated random-walk barrier):**

The independent-draw Method C ignores correlations of the barrier across scales. The proper diffusing barrier requires the barrier increment to be correlated with the increment in $s = \sigma_R^2$. For the shoreline, the correct procedure is:

1. Initialize $B_\mathbf{x}^{(0)} = \delta_c$ for all cells.
2. At each step from $R_i$ to $R_{i+1}$ (decreasing $R$, increasing $s$), compute $\Delta s_i = \sigma_{R_{i+1}}^2 - \sigma_{R_i}^2 > 0$ and update:
   $$B_\mathbf{x}^{(i+1)} = B_\mathbf{x}^{(i)} + \sqrt{2D_B \Delta s_i}\;\zeta_\mathbf{x}^{(i)}, \qquad \zeta_\mathbf{x}^{(i)} \sim \mathcal{N}(0,1) \text{ i.i.d.}$$
3. At step $i$, mark cell $\mathbf{x}$ as first-upcrossing if $\delta_{R_i}(\mathbf{x}) > B_\mathbf{x}^{(i)}$ and not yet marked.

**Memory cost**: Method D requires an additional $N^3$ float array for the barrier state $B_\mathbf{x}^{(i)}$.

**Critical warning — per-cell barriers dilute the NG signal (observed and explained):**

Method D-diff as specified above gives a near-Gaussian HMF ratio for non-Gaussian ICs. The cause is a mathematical dilution of the NG signal by the per-cell barrier noise.

When cell $\mathbf{x}$ compares $\delta_R(\mathbf{x})$ against its own independent $B[\mathbf{x}]$, the relevant quantity for threshold crossing is $Y[\mathbf{x}] = \delta_R(\mathbf{x}) - B[\mathbf{x}]$. Since $B[\mathbf{x}]$ is Gaussian and independent of $\delta_R$:

- Variance: $\sigma_Y^2 = \sigma_R^2(1 + D_B) = \sigma_R^2/a$ → effective peak height $\nu_Y = \sqrt{a}\,\nu$
- Third cumulant: $\langle Y^3\rangle = \langle \delta_R^3\rangle$ (odd cumulants of $B$ vanish)
- **Effective reduced skewness**: $S_3^Y = \langle Y^3\rangle/\sigma_Y^4 = a^2 S_3$

The NG HMF exponent becomes:
$$\frac{\nu_Y^3 S_3^Y}{6} = \frac{(\sqrt{a}\,\nu)^3 \cdot a^2 S_3}{6} = \frac{a^{7/2}\,\nu^3 S_3}{6}$$

For $D_B = 0.41$ ($a = 0.707$): $a^{7/2} \approx 0.25$. The NG exponential is suppressed by a **factor of 4 in the exponent** relative to a constant-barrier method. A ratio $R_B = e^{-X}$ from Method B becomes $R_D = e^{-X/4}$, which is close to 1 whenever $X \lesssim 1$. As $D_B \to 0$ ($a \to 1$), $a^{7/2} \to 1$ and Method D recovers Method B — consistent with the observed behavior.

**Parameter choice:**

| Model | $D_B$ | $\sqrt{a}$ | $a^{7/2}$ (per-cell suppression) | Notes |
|---|---|---|---|---|
| Analytic Maggiore estimate | 0.25 | 0.894 | 0.512 | From top-hat kernel integral |
| Sheth-Tormen calibration | 0.41 | 0.841 | 0.250 | Matches ST $a = 0.707$ |
| Grossi et al. empirical fit | — | 0.86 | ~0.46 | Best fit to N-body NG HMF |

### 3.4 Deformation tensor collapse criterion

The density-based criterion $\delta_R(\mathbf{x}) > \delta_c$ treats all proto-halos as spherically symmetric: they collapse simultaneously along all three axes when $\delta$ reaches $\delta_c$. Real proto-halos are triaxial ellipsoids; the three principal axes collapse at different times depending on the local tidal environment. A more physical criterion replaces the scalar $\delta_R$ with the eigenvalues of the **deformation tensor** (Maggiore & Riotto 2010 Paper II, eq. 15; Sandvik et al. 2006).

#### Deformation tensor definition

In the Zel'dovich approximation the linear displacement field satisfies $\hat\Psi_i(\mathbf{k}) = -ik_i/k^2\,\hat\delta(\mathbf{k})$. The deformation tensor is its Lagrangian Jacobian; projected onto the top-hat smoothed density field:

$$\hat\Psi_{ij}(\mathbf{k}) = \frac{k_i k_j}{k^2}\,\hat\delta_R(\mathbf{k}), \qquad k \neq 0; \quad \hat\Psi_{ij}(\mathbf{0}) = 0$$

where $\hat\delta_R(\mathbf{k}) = \hat\delta(\mathbf{k})\,W(kR)$. The six independent real-space components follow by IFFT:

$$\Psi_{ij}(\mathbf{x}) = \mathrm{IFFT}\!\left[\frac{k_i k_j}{k^2}\,\hat\delta_R(\mathbf{k})\right]$$

| Component | Fourier projection factor |
|-----------|--------------------------|
| $\Psi_{xx}$ | $k_x^2 / k^2$ |
| $\Psi_{yy}$ | $k_y^2 / k^2$ |
| $\Psi_{zz}$ | $k_z^2 / k^2$ |
| $\Psi_{xy}$ | $k_x k_y / k^2$ |
| $\Psi_{xz}$ | $k_x k_z / k^2$ |
| $\Psi_{yz}$ | $k_y k_z / k^2$ |

**Key property — trace identity**: the diagonal sum equals the local density contrast:
$$\Psi_{xx}(\mathbf{x}) + \Psi_{yy}(\mathbf{x}) + \Psi_{zz}(\mathbf{x}) = \delta_R(\mathbf{x})$$
(from $k_x^2 + k_y^2 + k_z^2 = k^2$). The eigenvalues $\lambda_1 \leq \lambda_2 \leq \lambda_3$ (ascending) of the symmetric $3\times3$ matrix $[\Psi_{ij}(\mathbf{x})]$ therefore satisfy:
$$\lambda_1 + \lambda_2 + \lambda_3 = \delta_R(\mathbf{x})$$
Positive eigenvalues indicate a collapsing axis; negative, an expanding axis. For a spherical overdensity: $\lambda_1 = \lambda_2 = \lambda_3 = \delta_R/3$.

#### Collapse criterion (Sandvik et al. 2006)

A region collapses to form a halo when the local density exceeds an eigenvalue-dependent threshold that encodes the asphericity of the proto-halo (Sandvik et al. 2006, cited in Maggiore & Riotto 2010 Paper II, eq. 15):

$$\delta_\mathrm{ell}(\lambda_1, \lambda_2, \lambda_3) = \delta_c\!\left[1 + \alpha_1(\lambda_2 - \lambda_1)^{\alpha_2} + \alpha_3(2\lambda_3 - \lambda_2 - \lambda_1)^{\alpha_4}\right]$$

with calibrated parameters $\alpha_1 \simeq 0.2809$, $\alpha_2 = 1.3557$, $\alpha_3 \simeq 0.070$, $\alpha_4 \simeq 1.41205$, and eigenvalues in **ascending** order $\lambda_1 \leq \lambda_2 \leq \lambda_3$. The collapse condition is:

$$\delta_R(\mathbf{x}) > \frac{\delta_\mathrm{ell}(\lambda_1, \lambda_2, \lambda_3)}{D(z)}$$

**Sign convention check**: both correction terms are non-negative in the ascending ordering:
- $(\lambda_2 - \lambda_1) \geq 0$: spread of the two smaller eigenvalues (oblate component).
- $(2\lambda_3 - \lambda_2 - \lambda_1) = (\lambda_3 - \lambda_1) + (\lambda_3 - \lambda_2) \geq 0$: how much the largest eigenvalue dominates (prolate component).

**Spherical limit**: for $\lambda_1 = \lambda_2 = \lambda_3 = \delta_R/3$, both corrections vanish and $\delta_\mathrm{ell} = \delta_c$, recovering the Press-Schechter threshold. Aspherical proto-halos always require higher density to collapse ($\delta_\mathrm{ell} > \delta_c$).

**Connection to the stochastic barrier**: averaged over the Doroshkevich distribution of tidal eigenvalues for a Gaussian random field, the mean threshold $\langle\delta_\mathrm{ell}\rangle(\sigma_R)$ increases with $\sigma_R^2$, reproducing the Sheth-Tormen moving barrier approximately without any free parameters. The cell-to-cell scatter in $\delta_\mathrm{ell}(\mathbf{x})$ is the physical origin of the barrier diffusion coefficient $D_B$ in §3.3.2 — here it is computed deterministically from the local tidal field rather than modeled as a random walk with a calibrated $D_B$.

**Why this works for non-Gaussian fields**: for PNG density fields, the eigenvalue statistics of $\Psi_{ij}$ differ from Gaussian. For positive $f_\mathrm{NL}^\mathrm{loc}$, overdense peaks tend to be more compact and isotropic (smaller asphericity corrections → lower $\delta_\mathrm{ell}$), reducing the effective barrier and boosting the high-mass HMF. For negative $f_\mathrm{NL}$, overdense peaks are more filamentary (larger asphericity corrections → higher $\delta_\mathrm{ell}$), suppressing the HMF. This $f_\mathrm{NL}$-dependence is derived directly from the generated density field, requiring no empirical calibration of $D_B(f_\mathrm{NL})$ (cf. Achitouv & Corasaniti 2012, [[wiki/papers/1109.3196v3.md]]). Method E therefore applies to any local PNG model, including running $f_\mathrm{NL}(k)$ from Phases 4–5, without re-calibration.

### 3.5 Density Hessian and peak identification

Enables Method P (peak-patch shoreline, §5.5), which restricts halo-candidate identification to local density maxima instead of every cell — testing whether averaging over the correct (peak) ensemble accounts for part of the $\sqrt{a}=\sqrt{0.707}$ rescaling usually attributed to ellipsoidal-collapse dynamics (Sheth, Mo & Tormen 2001), independent of any change to the collapse threshold (cf. Paranjape & Sheth 2012).

#### Density Hessian definition

Distinct from the deformation tensor $\Psi_{ij}$ (§3.4, built from the potential/tidal field with a $k_ik_j/k^2$ weighting, trace $=\delta_R$). The density Hessian carries no $1/k^2$ factor and has a different trace:

$$\hat H_{ij}(\mathbf{k}) = -k_ik_j\,\hat\delta_R(\mathbf{k}), \qquad H_{ij}(\mathbf{x}) = \mathrm{IFFT}\big[\hat H_{ij}(\mathbf{k})\big] = \partial_i\partial_j\delta_R(\mathbf{x}), \qquad \mathrm{tr}\,H_{ij} = \nabla^2\delta_R(\mathbf{x})$$

Computed the same way as the six $\Psi_{ij}$ components (§3.4): six FFTs per smoothing scale, $k=0$ mode set to zero.

#### Peak test — adopted for the initial implementation: grid neighbor comparison

Cell $\mathbf{x}$ is a local maximum of $\delta_R$ at scale $R$ if it exceeds all 26 nearest neighbors (full $3\times3\times3$ stencil minus the center), compared using the raw field values regardless of any cell's claimed status:

$$\mathrm{IsPeak}(\mathbf{x}) = \bigwedge_{\mathbf{d}\,\in\,\{-1,0,1\}^3\setminus\{\mathbf{0}\}} \delta_R(\mathbf{x}) > \delta_R(\mathbf{x}+\mathbf{d})$$

This requires no extra FFT — $H_{ij}$ is **not** needed for this test — and is the cheapest possible implementation.

**Note for future refinement**: this test is sensitive to grid discretization (a true peak is reliably resolved only if the grid spacing satisfies $\Delta x \ll R_* = \sqrt3\,\sigma_1/\sigma_2$, the natural peak-separation scale) and can miss or mislocate peaks relative to the continuum definition. A refined version is deferred to a later phase, once the grid-neighbor test has been run and its resolution sensitivity characterized (§12.5): compute the gradient $\partial_i\delta_R(\mathbf{x})=\mathrm{IFFT}[ik_i\hat\delta_R]$, locate the sub-cell peak via one Newton step $\mathbf{x}_\mathrm{peak}\approx\mathbf{x}-H^{-1}\nabla\delta_R$, and require $H_{ij}$ negative definite there. $H_{ij}$'s definition is included above because this refinement will need it.

#### Exclusion zone — adopted: spherical

When a peak's candidate patch is accepted, the exclusion zone used to mark surrounding cells `Claimed` is a **sphere of radius $R_i$** centered on the peak — the same simplification used by Bond & Myers (1996) ("binary Lagrangian exclusion," [[papers/1996ApJS..103....1B]]), despite the true collapsing region being ellipsoidal. An ellipsoidal exclusion zone shaped by $\Psi_{ij}$ at the peak is a possible future refinement, not implemented now.

#### ESPτ shear scalar (for Method P2)

Built from the traceless part of the deformation tensor $\Psi_{ij}$ already computed for Method E:

$$\bar\Psi_{ij}(\mathbf{x}) = \Psi_{ij}(\mathbf{x}) - \tfrac13\delta_{ij}\,\delta_R(\mathbf{x}), \qquad \tau(\mathbf{x})^2 \propto \mathrm{tr}\big[\bar\Psi_{ij}(\mathbf{x})\,\bar\Psi_{ij}(\mathbf{x})\big]$$

(Castorina, Paranjape, Hahn & Sheth 2016, [[papers/1611.03619v1]]; $\tau$ is $\chi(5)$-distributed for a Gaussian field with $\gamma_1\to0$.) No eigenvalue decomposition is needed for P2 — only the trace of $\bar\Psi^2$, a quadratic form evaluated directly from the six $\Psi_{ij}$ components already held in memory for Method E/P3.

---

## 4. Press–Schechter Mass Function (Reference Analytical Result)

The Press-Schechter (1974) halo mass function, the primary comparison for Phase 1:

$$n(M, z) = \frac{dn}{d\ln M} = \sqrt{\frac{2}{\pi}}\, \frac{\bar\rho_m}{M}\, \left|\frac{d\ln\sigma_M}{d\ln M}\right|\, \nu\, e^{-\nu^2/2}$$

where $\nu = \delta_c(z)/\sigma_M$.

Equivalently, writing $d\ln\sigma_M/d\ln M < 0$ always:
$$n(M, z) = \sqrt{\frac{2}{\pi}}\, \frac{\bar\rho_m}{M^2}\, \frac{|\nu|}{\sigma_M}\, e^{-\nu^2/2}\, \left|\frac{d\sigma_M}{dM}\right| \cdot M$$

The logarithmic derivative is computed numerically:
$$\frac{d\ln\sigma_M}{d\ln M} \approx \frac{\ln\sigma_{M(1+\epsilon)} - \ln\sigma_{M(1-\epsilon)}}{2\epsilon}, \qquad \epsilon = 10^{-3}$$

The PS mass function is expressed as number per comoving volume per unit $\ln M$, in units $[h\,\mathrm{Mpc}^{-1}]^3$.

---

## 4.1 Sheth-Mo-Tormen Mass Function (Ellipsoidal Collapse Reference)

The Sheth-Mo-Tormen (SMT; Sheth, Mo & Tormen 2001) mass function accounts for ellipsoidal collapse and agrees with N-body simulations at the $\sim 10$–20% level over the full mass range — significantly better than PS. It is the natural analytical reference for Method E (§5.5), which implements the same triaxial collapse physics via the deformation tensor eigenvalue criterion.

$$n_\mathrm{SMT}(M, z) = \sqrt{\frac{2}{\pi}}\,A\,\frac{\bar\rho_m}{M}\,\left|\frac{d\ln\sigma_M}{d\ln M}\right|\,\frac{\delta_c(z)}{\sigma_M}\left[1 + \left(\frac{\sigma_M^2}{q\,\delta_c^2(z)}\right)^{\!p}\right]\exp\!\left(-\frac{q\,\delta_c^2(z)}{2\sigma_M^2}\right)$$

Parameters (calibrated from N-body): $q = 0.707$, $p = 0.3$, $A \approx 0.3222$.

In terms of the peak height $\nu = \delta_c(z)/\sigma_M$:
$$n_\mathrm{SMT}(M, z) = \sqrt{\frac{2}{\pi}}\,A\,\frac{\bar\rho_m}{M}\,\left|\frac{d\ln\sigma_M}{d\ln M}\right|\,\nu\left[1 + \left(q\nu^2\right)^{-p}\right]\exp\!\left(-\frac{q\nu^2}{2}\right)$$

**Normalization**: $\int_0^\infty f_\mathrm{SMT}(\nu)\,d\nu = 1$ (all mass in halos) fixes $A$:
$$A = \left\{\int_0^\infty \sqrt{\frac{2}{\pi}}\,\nu\left[1 + (q\nu^2)^{-p}\right]e^{-q\nu^2/2}\,d\nu\right\}^{-1}$$
For $q = 0.707$, $p = 0.3$: $A \approx 0.3222$.

**Relation to PS**: the SMT formula reduces to PS when $q = 1$, $p = 0$, $A = 1/2$. The three differences from PS are:
- Exponential argument $q\nu^2/2$ with $q = 0.707$ instead of $\nu^2/2$: shifts the effective peak height $\nu \to \sqrt{q}\,\nu \approx 0.841\,\nu$, boosting the abundance at intermediate masses and suppressing the high-mass cutoff less steeply.
- Power-law correction $[1 + (q\nu^2)^{-p}]$: provides additional enhancement at the low-mass end (small $\nu$).
- Normalization $A \approx 0.3222 \neq 1/2$: restores $\int f\,d\nu = 1$ after the two modifications above raise the integral.

**Implementation**: identical to §4; substitute the SMT multiplicity for the PS one. The logarithmic derivative $d\ln\sigma_M/d\ln M$ is computed the same way.

**Expected relation to FRMF methods:**

| Method | Gaussian HMF vs SMT |
|---|---|
| A | $n_A \approx n_\mathrm{PS} \neq n_\mathrm{SMT}$; ratio deviates by factor of ~1.3–2 at low mass |
| B (shoreline) | BCEK top-hat result; deviates from both PS and SMT by a filter-dependent amount |
| D-ST (shoreline + ST barrier) | should approximate $n_\mathrm{SMT}$ closely; ST barrier and SMT are derived from the same ellipsoidal collapse model |
| **E (deformation tensor)** | **expected to approximate $n_\mathrm{SMT}$ for Gaussian ICs** — both encode the Sandvik triaxial criterion; quantitative agreement is a key Phase 1 validation |

---

## 5. Phase 1: Gaussian FRMF

### 5.1 Physical Idea

The fraction of mass in halos with mass $> M$ at redshift $z$ is taken in PS to be **twice** the fraction of volume where the linear density field smoothed on scale $R(M)$ exceeds the collapse threshold $\delta_c(z)$. The factor of 2 ensures that the total mass fraction in halos approaches 100% as $M \to 0$ (equivalently $\sigma_M \to \infty$), reflecting the assumption that all matter ultimately resides in some halo. For a Gaussian field:
$$f(> M, z) = \mathrm{erfc}\!\left(\frac{\delta_c(z)}{\sqrt{2}\,\sigma_M}\right)$$

The FRMF measures $f(>M,z)$ directly by counting grid cells (and multiplying by 2), then differentiates numerically to obtain $n(M,z)$.

### 5.2 Grid Setup

Choose:
- $N$: number of cells per dimension (e.g. 256, 512)
- $L$: comoving box side in $h^{-1}$ Mpc
- Cell size: $\Delta x = L/N$
- Cell volume: $dV = \Delta x^3$
- Fourier wavenumbers: $k_n = 2\pi n / L$ for $n = -N/2+1, \ldots, N/2$ (using FFT frequency ordering)
- Mode magnitude: $k = \sqrt{k_x^2 + k_y^2 + k_z^2}$, set $k=0$ mode to zero ($\delta_{k=0} = 0$ enforces zero mean)

The Nyquist wavenumber is $k_\mathrm{Nyq} = \pi N / L$. Physical scales resolved: $2\Delta x < \lambda < L$, i.e. $k_\mathrm{Nyq}/\pi < k < k_\mathrm{Nyq}$.

### 5.3 Gaussian Random Field Generation

Generate a realization of the linear density field $\delta(x)$ with power spectrum $P(k)$:

1. **White noise**: draw $\eta_{ijk} \sim \mathcal{N}(0,1)$, an $N^3$ array of independent unit Gaussian variates.

2. **FFT**: $\hat\eta(\mathbf{k}) = \mathrm{FFT}[\eta]$ (unnormalized, i.e. $\hat\eta(\mathbf{k}) = \sum_{\mathbf{n}} \eta_{\mathbf{n}} e^{-i\mathbf{k}\cdot\mathbf{n}\Delta x}$)

3. **Apply power spectrum**: 
   $$\hat\delta(\mathbf{k}) = \hat\eta(\mathbf{k}) \cdot \sqrt{P(k)} \cdot \mathbf{1}_{k \neq 0}$$

4. **Inverse FFT and normalize**:
   $$\delta(\mathbf{x}) = \mathrm{IFFT}[\hat\delta] \cdot \frac{N^{3/2}}{L^{3/2}}$$

The normalization factor $N^{3/2}/L^{3/2}$ ensures $\mathrm{Var}[\delta_R] = \sigma_R^2$ for any smoothing scale $R$. Verify: at $R = 8\,h^{-1}$ Mpc, $\mathrm{std}[\delta \ast W_8] = \sigma_8$.

**Hermitian symmetry**: since $\delta(\mathbf{x})$ must be real, enforce $\hat\delta(-\mathbf{k}) = \hat\delta^*(\mathbf{k})$. The FFT of real white noise automatically satisfies this.

### 5.4 Top-hat Smoothing

For each smoothing radius $R$ (corresponding to halo mass $M$):
$$\hat\delta_R(\mathbf{k}) = \hat\delta(\mathbf{k}) \cdot W(kR)$$
$$\delta_R(\mathbf{x}) = \mathrm{IFFT}[\hat\delta_R] \cdot \frac{N^{3/2}}{L^{3/2}}$$

Note: the smoothing is applied **after** the FFT of the white noise field, so the full pipeline is:
$$\hat\delta_R(\mathbf{k}) = \hat\eta(\mathbf{k}) \cdot \sqrt{P(k)} \cdot W(kR) \cdot \mathbf{1}_{k\neq 0}$$

Both $\sqrt{P(k)}$ and $W(kR)$ are radial functions of $k = |\mathbf{k}|$; they are evaluated on the 3D grid.

### 5.5 Exceedance Fraction

Two methods are available. They are equivalent for Gaussian ICs but diverge for non-Gaussian ICs and have different theoretical foundations.

#### Method A: Simple exceedance (original PS prescription)

For each $R$, count the fraction of cells above threshold:
$$\hat f(R, z) = \frac{1}{N^3} \sum_{\mathbf{x}} \mathbf{1}[\delta_R(\mathbf{x}) > \delta_c(z)]$$

Average over $N_\mathrm{real}$ realizations and multiply by 2:
$$f_A(R, z) = 2\left\langle \hat f(R, z) \right\rangle_{N_\mathrm{real}}$$

**Why it agrees with PS for Gaussian ICs:** For a Gaussian field, $P(\delta_R > \delta_c) = \mathrm{erfc}(\nu/\sqrt{2})/2$ exactly, regardless of filter type. Therefore $f_A = \mathrm{erfc}(\nu/\sqrt{2})$, and differentiating recovers the PS formula identically. The factor of 2 is not an approximation here — it is algebraically absorbed into the erfc to reproduce PS. Phase 1 should agree with PS to within statistical noise plus grid discretization, independent of filter type.

**Limitation:** Method A double-counts mass elements inside larger halos (cloud-in-cloud problem). For non-Gaussian ICs ($f_\mathrm{NL} \neq 0$), the one-point exceedance fraction is no longer simply related to the mass fraction in halos. The ratio $R_A = f_{A,\mathrm{NG}}/f_{A,G}$ is the ratio of exceedance fractions, not of first-upcrossing fractions; these agree only to leading order in $f_\mathrm{NL}$ (see discussion in §10 and §12.2).

#### Method B: Shoreline (first-upcrossing, preferred)

This method directly implements the BCEK excursion set algorithm (Bond, Cole, Efstathiou & Kaiser 1991) on the actual density field. It resolves the cloud-in-cloud problem without any factor-of-2 assumption and is correct for both Gaussian and non-Gaussian ICs.

**Algorithm:**

1. Initialize a boolean array $\mathrm{Shore}[\mathbf{x}] = \mathrm{False}$ for all $N^3$ cells.
2. Choose a decreasing sequence of smoothing radii $R_1 > R_2 > \cdots > R_{N_R}$ (log-spaced).
3. For each $R_i$ in decreasing order:
   a. Compute the smoothed field $\delta_{R_i}(\mathbf{x})$ (§5.4).
   b. For each cell $\mathbf{x}$ where $\delta_{R_i}(\mathbf{x}) > \delta_c(z)$ and $\mathrm{Shore}[\mathbf{x}] = \mathrm{False}$: set $\mathrm{Shore}[\mathbf{x}] = \mathrm{True}$ and record $R^*(\mathbf{x}) = R_i$ (the first-upcrossing scale).
4. The cumulative shoreline fraction after processing radius $R_i$:
   $$F_\mathrm{shore}(>M_i, z) = \frac{1}{N^3}\sum_{\mathbf{x}} \mathrm{Shore}[\mathbf{x}]$$

The corresponding halo mass is $M_i = (4/3)\pi\bar\rho_m R_i^3$.

**Properties:**
- No factor of 2 anywhere. Normalization: $F_\mathrm{shore}(>M, z) \to 1$ as $R \to 0$ (all mass assigned to some halo scale), and $F_\mathrm{shore} \to 0$ as $R \to \infty$.
- Cloud-in-cloud resolved: a cell already marked at large $R^*$ is never re-marked at smaller $R$.
- Works for non-Gaussian ICs: no assumption about the distribution of trajectories.
- For Gaussian ICs with top-hat filter, Method B reproduces the BCEK Monte Carlo result, which **differs from PS by ~20% near the mass function peak and up to a factor of ~2 at the high-mass exponential tail** (BCEK §4, their Fig. 5 and 9). This discrepancy is physical — it reflects the difference between the exact first-upcrossing MF and the PS prescription — not a bug in the implementation.
- For the ratio $R = n_\mathrm{NG}/n_G$, both methods converge to leading order in $f_\mathrm{NL}$. Method B is more accurate at large $|f_\mathrm{NL}|$.

**Implementation note:** The smoothing loop must proceed from large $R$ to small $R$ (decreasing). Use enough steps ($N_R \gtrsim 50$ log-spaced per decade) so that $\Delta\sigma^2(R)/\sigma^2(R) \ll 1$ between successive steps, ensuring first-upcrossing assignments are not displaced by one radius bin.

The corresponding halo mass is $M = (4/3)\pi\bar\rho_m R^3$.

#### Method C: Moving / diffusing barrier with simple exceedance

A drop-in replacement for Method A that uses a non-constant barrier. At each smoothing radius $R$:

1. Compute the barrier height for this scale, one of:
   - **ST moving barrier**: $B_R = B_\mathrm{ST}(\sigma_R^2)/D(z)$ (spatially uniform, §3.3.1)
   - **Diffusing barrier (marginal)**: for each cell draw $B_\mathbf{x} \sim \mathcal{N}(\delta_c, \sqrt{D_B}\,\sigma_R)/D(z)$ (spatially varying, §3.3.2 Method C)
2. Count exceedance fraction:
   $$\hat f_C(R, z) = \frac{1}{N^3}\sum_\mathbf{x} \mathbf{1}[\delta_R(\mathbf{x}) > B_\mathbf{x}]$$
3. Multiply by 2 and average over realizations as in Method A.

**ST moving barrier**: since $B_R$ is uniform in space, this reduces to Method A with $\delta_c \to B_\mathrm{ST}(\sigma_R^2)/D(z)$. The factor of 2 retains the same justification as Method A (it is absorbed into the erfc identity for any spatially uniform threshold). No extra random numbers are needed.

**Diffusing barrier**: the independent $B_\mathbf{x}$ draws require an extra $N^3$ random array per scale. The ensemble-averaged exceedance fraction equals the PS formula with $\delta_c \to \sqrt{a}\,\delta_c$, but individual realizations show extra scatter from barrier noise. To isolate the barrier effect, average over many realizations.

#### Method D: Moving / diffusing barrier with shoreline (first-upcrossing)

Extends Method B (§5.5) with a non-constant, possibly stochastic barrier. The shoreline boolean array is unchanged; only the threshold comparison is modified.

**ST moving barrier (Method D-ST):**

Replace step 3b of the shoreline algorithm with:
$$\text{Mark } \mathbf{x} \text{ if } \delta_{R_i}(\mathbf{x}) > B_\mathrm{ST}(\sigma_{R_i}^2)/D(z) \text{ and Shore}[\mathbf{x}] = \mathrm{False}$$

The barrier value $B_\mathrm{ST}(\sigma_{R_i}^2)$ is a single number per step, computed once before the cell loop.

**Diffusing barrier — per-cell version (Method D-diff, as originally implemented):**

Maintain a persistent barrier array $B[\mathbf{x}]$ across the $R$-loop:

1. Initialize $B[\mathbf{x}] \sim \mathcal{N}(\delta_c, \sqrt{D_B\,\sigma_{R_1}^2})$ for all cells (marginal at the first scale).
2. For each $R_i$ in decreasing order:
   a. Compute $\Delta s_i = \sigma_{R_{i+1}}^2 - \sigma_{R_i}^2 > 0$.
   b. Update: $B[\mathbf{x}] \mathrel{+}= \sqrt{2D_B\,\Delta s_i}\;\zeta_\mathbf{x}$, where $\zeta_\mathbf{x} \sim \mathcal{N}(0,1)$ i.i.d. per cell per step.
   c. Apply redshift: $B_z[\mathbf{x}] = B[\mathbf{x}]/D(z)$.
   d. Compute $\delta_{R_i}(\mathbf{x})$ (§5.4).
   e. Mark: Shore$[\mathbf{x}] = \mathrm{True}$ where $\delta_{R_i}(\mathbf{x}) > B_z[\mathbf{x}]$ and Shore$[\mathbf{x}] = \mathrm{False}$.

**Warning**: see §3.3.2 for the mathematical analysis showing this variant suppresses the NG signal by $a^{7/2}$ in the exponent. Useful only for testing the Gaussian HMF with $\sqrt{a}\,\delta_c$ substitution; not useful for measuring $R = n_\mathrm{NG}/n_G$.

#### Method E: Deformation tensor shoreline

Replaces the density threshold in the Method B shoreline with the eigenvalue criterion from §3.4. This is the physically motivated non-spherical collapse extension that does not require calibration of barrier parameters against non-Gaussian simulations.

**Collapse condition**: at smoothing scale $R$, mark cell $\mathbf{x}$ as first-upcrossing if the local density exceeds the Sandvik asphericity threshold (§3.4):
$$\delta_{R_i}(\mathbf{x}) > \frac{\delta_\mathrm{ell}(\lambda_1,\lambda_2,\lambda_3)}{D(z)}$$
$$\delta_\mathrm{ell} = \delta_c\!\left[1 + 0.2809\,(\lambda_2 - \lambda_1)^{1.3557} + 0.070\,(2\lambda_3 - \lambda_2 - \lambda_1)^{1.41205}\right]$$
where $\lambda_1 \leq \lambda_2 \leq \lambda_3$ are the ascending eigenvalues of the deformation tensor at cell $\mathbf{x}$.

**Algorithm** (replaces step 3b of the Method B shoreline):

1. Initialize Shore[$\mathbf{x}$] = False for all cells.
2. For each $R_i$ in decreasing order:
   a. Compute $\hat\delta_{R_i}(\mathbf{k})$ (top-hat smoothed density, as in §5.4).
   b. Compute the six deformation tensor components in Fourier space and transform to real space:
      $$\Psi_{\alpha\beta}(\mathbf{x}) = \mathrm{IFFT}\!\left[\frac{k_\alpha k_\beta}{k^2}\,\hat\delta_{R_i}(\mathbf{k})\right], \quad (\alpha,\beta) \in \{(x,x),(y,y),(z,z),(x,y),(x,z),(y,z)\}$$
      Set $k=0$ mode to zero before each IFFT.
   c. At each cell $\mathbf{x}$ with Shore[$\mathbf{x}$] = False, assemble the $3\times3$ symmetric matrix $[\Psi_{\alpha\beta}(\mathbf{x})]$ and compute all three eigenvalues $\lambda_1 \leq \lambda_2 \leq \lambda_3$ (ascending).
   d. Compute $\delta_\mathrm{ell}(\mathbf{x}) = \delta_c[1 + 0.2809\,(\lambda_2{-}\lambda_1)^{1.3557} + 0.070\,(2\lambda_3{-}\lambda_2{-}\lambda_1)^{1.41205}]$. Mark: Shore[$\mathbf{x}$] = True where $\delta_{R_i}(\mathbf{x}) > \delta_\mathrm{ell}(\mathbf{x})/D(z)$.
3. Compute exceedance fractions and mass function as in §5.6.

**Computational cost**: six additional FFTs per smoothing scale (one per tensor component), plus per-cell 3×3 eigenvalue decomposition (negligible: $\sim100$ FLOPs per cell vs $\sim N\log N$ per FFT). Total cost $\approx 7\times$ Method B per scale. Memory: six additional $N^3$ float arrays for the tensor components (reused across scales).

**Expected behavior**:
- *Gaussian ICs*: the per-cell eigenvalue threshold acts as a spatially varying moving barrier (§3.4 connection to Sheth-Tormen). Expected Gaussian HMF: closer to N-body than Method B with no extra calibration parameters.
- *Non-Gaussian ICs*: the PNG density field's eigenvalue distribution encodes the $f_\mathrm{NL}$-dependent shape statistics of proto-halos, capturing the HMF ratio $R(M,z)$ without $D_B(f_\mathrm{NL})$ calibration.
- *No NG signal dilution*: unlike Method D-diff (which suppresses the NG signal by $a^{7/2}$ in the exponent), Method E computes $\lambda_3(\mathbf{x})$ deterministically from the density field — no barrier noise is introduced.

**Key assumption**: the parameters $\alpha_1$–$\alpha_4$ in $\delta_\mathrm{ell}$ are from Sandvik et al. (2006) as given in Maggiore & Riotto 2010 Paper II eq. (15). For the ratio $R(M,z) = n_\mathrm{NG}/n_G$, only the relative change in eigenvalue statistics between NG and G runs matters — any residual calibration offset in $\delta_\mathrm{ell}$ cancels in the ratio.

#### Method P: Peak-patch shoreline (P1–P3)

Unlike Methods A–E, which assign a trajectory to every cell independently (the "all positions" ensemble), Method P restricts halo-candidate identification to local density maxima and assigns each accepted peak its own Lagrangian patch, following the peak-patch construction of Bond & Myers (1996). The purpose of this implementation is to test, directly on FRMF's realized fields rather than assumed Gaussian statistics, whether restricting to the peak ensemble accounts for part of the empirical $a=0.707$ rescaling (Sheth, Mo & Tormen 2001) via a purely statistical mechanism — see §12.5 for the full validation plan. Only variants P1–P3 are specified here; P4 (ODE-table barrier, matching the proposed Method E2) is deferred — see [[project/FRMF_propositions|FRMF_propositions.md]].

**Shared algorithm** (identical for P1, P2, P3 — only the barrier test in step 3c differs):

1. Initialize `Claimed[x] = False` for all $N^3$ cells.
2. Choose a decreasing sequence of smoothing radii $R_1 > R_2 > \cdots > R_{N_R}$ (log-spaced), as in Method B.
3. For each $R_i$ in decreasing order:
   a. Compute $\delta_{R_i}(\mathbf{x})$ (§5.4), and $\Psi_{ij}(\mathbf{x})$ (§3.4) if using P2 or P3.
   b. Compute `IsPeak[x]` via the 26-neighbor test (§3.5) over the full field; restrict candidates to cells with `Claimed[x] = False`.
   c. **Barrier test** — accept candidate $\mathbf{x}$ if:
      - **P1**: $\delta_{R_i}(\mathbf{x}) > \delta_c(z)$
      - **P2**: $\delta_{R_i}(\mathbf{x}) > [\delta_c + \tilde\beta\,\sigma_{0,T}(R_i)\,\tau(\mathbf{x})]/D(z)$, $\tau(\mathbf{x})$ from §3.5
      - **P3**: $\delta_{R_i}(\mathbf{x}) > \delta_\mathrm{ell}(\lambda_1,\lambda_2,\lambda_3)/D(z)$ (Sandvik polynomial, §3.4, or the SMT eq. (3) root-find — [[project/FRMF_propositions|FRMF_propositions.md]]), eigenvalues of $\Psi_{ij}(\mathbf{x})$ evaluated only at candidate cells
   d. Process accepted candidates at this scale in descending $\delta_{R_i}$ order (largest local density first, approximating Bond & Myers/SMT's "largest predicted mass first" global ordering within a scale bin). For each: mark `Claimed[x] = True` for only the currently **unclaimed** cells within Euclidean distance $R_i$ (spherical exclusion, §3.5). Do not extend the patch outward to compensate for cells already claimed by an earlier (equal-or-larger) peak — the true patch boundary between competing peaks is set by that competition, not by a fixed radius computed in isolation.
   e. Let $V_i = \frac43\pi R_i^3/\Delta x^3$ be the nominal patch volume in cells, and $n_\mathrm{new}$ the number of cells newly marked in step d. If $n_\mathrm{new}/V_i < f_\mathrm{min}$ (discard-vs-reduce threshold, a tunable parameter — §12.5), discard the candidate: revert its cells to `Claimed = False` and do not record a halo. Otherwise record the **actual assigned mass** $M = \bar\rho_m\, n_\mathrm{new}\, \Delta x^3$ — not the nominal $\frac43\pi\bar\rho_m R_i^3$, which would overstate the mass whenever overlap occurred.
4. Bin the recorded $(M, \mathbf{x}_\mathrm{peak})$ list into $n_P(M,z)$.

**Pseudocode (Method P1; P2/P3 differ only in the `accept(...)` test):**

```
function MethodP1(δ_field_generator, R_list, δc, D_z, f_min, cell_volume):
    N = grid_size
    Claimed = zeros((N, N, N), dtype=bool)
    halos = []                                   # list of (mass, position)

    for R_i in R_list:                           # decreasing: R_1 > R_2 > ...
        δ_R = tophat_smooth(δ_field_generator, R_i)      # §5.4
        threshold = δc / D_z
        V_nominal = (4/3) * π * R_i**3 / cell_volume

        # --- collect unclaimed local maxima above threshold ---
        candidates = []
        for x in all_grid_cells:
            if Claimed[x]:
                continue
            if δ_R[x] <= threshold:
                continue
            if not is_local_max_26(δ_R, x):      # §3.5, uses raw δ_R, no Claimed filter
                continue
            candidates.append(x)

        candidates.sort(key=lambda x: δ_R[x], reverse=True)   # step 3d ordering

        for x_peak in candidates:
            if Claimed[x_peak]:                  # may have been swallowed by an
                continue                         # earlier candidate this same scale
            new_cells = unclaimed_cells_within_radius(Claimed, x_peak, R_i)  # step 3d
            mark(Claimed, new_cells, True)
            f_survive = len(new_cells) / V_nominal

            if f_survive < f_min:
                mark(Claimed, new_cells, False)  # step 3e: discard, revert
                continue

            M_actual = rho_bar * len(new_cells) * cell_volume
            halos.append((M_actual, x_peak))

    return halos                                  # bin into n_P(M, z), step 4
```

### 5.6 Mass Function from Exceedance Fraction

The comoving number density of halos per unit log-mass:
$$n(M, z) = -\frac{\bar\rho_m}{M} \cdot \frac{\partial f}{\partial M}$$

Numerical differentiation on the grid of smoothing radii. If $f$ is evaluated at masses $M_1 < M_2 < \ldots < M_{N_R}$ (log-spaced), then:
$$n(M_i, z) \approx -\frac{\bar\rho_m}{M_i} \cdot \frac{f(M_{i+1}, z) - f(M_{i-1}, z)}{M_{i+1} - M_{i-1}}$$

or equivalently in log-$M$:
$$n(M, z) = -\frac{\bar\rho_m}{M} \cdot \frac{\partial f}{\partial \ln M} \cdot \frac{1}{M}$$

Use finite differences in $\ln M$.

**Alternative**: rather than computing $f(M)$ and differentiating, one can compute $n(M)$ directly by:
$$n(M, z)\, dM = \frac{\bar\rho_m}{M} \cdot [f(R, z) - f(R + dR, z)]$$

summing the number of cells that crossed from below to above threshold as $R$ increases by $dR$.

### 5.7 Multiple Realizations and Ensemble Averaging

For a fixed grid size, the statistical noise in $f(R, z)$ from one realization scales as:
$$\sigma_f \sim \sqrt{f(1-f) / N^3}$$

For rare objects ($f \ll 1$, high-mass tail), the Poisson noise is large. Use $N_\mathrm{real}$ independent realizations:
$$\sigma_f^\mathrm{ensemble} \sim \sqrt{f / (N^3 \cdot N_\mathrm{real})}$$

---

## 5B. Paired Realizations for Variance Suppression

This section specifies how to implement the **pairing technique** (Angulo & Pontzen 2016) within the FRMF framework. The goal is a dedicated numerical experiment that tests whether pairing suppresses the sample variance of the FRMF mass function and by how much, while verifying that the PNG non-Gaussian signal is preserved.

### 5B.1 Concept

In the standard FRMF ensemble (§5.5), variance is reduced by averaging over $N_\mathrm{real}$ independent white-noise draws. The pairing technique instead pairs each white-noise draw $\eta$ with its sign-flipped counterpart $-\eta$ and averages the two FRMF results. The theoretical expectation is:

- **Variance suppression**: the leading-order sample-variance term in any statistic is odd under $\eta \to -\eta$ and therefore cancels in the pair average. For the HMF, the expected improvement is roughly $\sim4\times$ fewer realizations needed for the same noise level.
- **Signal preservation**: the non-Gaussian HMF enhancement from $f_\mathrm{NL}$ is even under $\eta \to -\eta$ (the PNG correction $f_\mathrm{NL}(\phi_G^2 - \sigma_\phi^2)$ is invariant under $\phi_G \to -\phi_G$) and is therefore unchanged in the pair average.

### 5B.2 Paired Field Generation

Given a white-noise array $\eta$ (drawn once), the two paired density fields are constructed as follows.

**Gaussian case (Phase 1/2):**

$$\delta^+(\mathbf{x}) = \mathrm{IFFT}\!\left[\hat\eta(\mathbf{k})\sqrt{P(k)}\right] \cdot \frac{N^{3/2}}{L^{3/2}}, \qquad \delta^-(\mathbf{x}) = -\delta^+(\mathbf{x})$$

The paired average of any statistic $S$ is $[S[\delta^+] + S[\delta^-]]/2$.

**PNG case (Phases 3–5):**

Starting from $\hat\phi_G(\mathbf{k}) = \hat\eta(\mathbf{k})\sqrt{P_\Phi(k)}$ and $\hat\phi_G^-(\mathbf{k}) = -\hat\phi_G(\mathbf{k})$:

$$\Phi^+(\mathbf{x}) = \phi_G(\mathbf{x}) + f_\mathrm{NL}\bigl[\phi_G^2(\mathbf{x}) - \langle\phi_G^2\rangle\bigr]$$
$$\Phi^-(\mathbf{x}) = -\phi_G(\mathbf{x}) + f_\mathrm{NL}\bigl[\phi_G^2(\mathbf{x}) - \langle\phi_G^2\rangle\bigr]$$

Note that $\phi_G^2(\mathbf{x})$ and $\langle\phi_G^2\rangle$ are identical in both potentials — only the linear Gaussian part flips sign. Convert each potential to a density field via the Poisson kernel (§7.1) and proceed with smoothing and threshold counting as in §5.4–5.6.

For running $f_\mathrm{NL}(k)$ models (Phases 4–5), the correction is $\hat\phi_\mathrm{corr}^\pm(\mathbf{k}) = F(k)\,\widehat{(\phi_G^\pm)^2}(\mathbf{k})$. Since $(\phi_G^-)^2 = (-\phi_G)^2 = \phi_G^2$, the correction is the same for both members of the pair, and the algorithm is identical.

### 5B.3 Algorithm

For each pairing trial $i = 1, \ldots, N_\mathrm{pairs}$:

1. Draw white noise $\eta^{(i)} \sim \mathcal{N}(0,1)^{N^3}$ (one RNG seed).
2. Generate $\Phi^+$ and $\Phi^-$ from $\eta^{(i)}$ and $-\eta^{(i)}$ respectively, following the PNG field generation pipeline (§8.2 for constant $f_\mathrm{NL}$, §9.3 for running, §11.2 for general $F(k)$).
3. For each: apply Poisson kernel → smooth with top-hat at each $R$ → compute exceedance fraction $\hat f^\pm(R, z)$.
4. Form the pair average: $\hat f^\mathrm{pair}(R, z) = [\hat f^+(R, z) + \hat f^-(R, z)]/2$.
5. Differentiate to obtain $n^\mathrm{pair}(M, z)$ (§5.6).

Repeat for $N_\mathrm{pairs}$ independent seeds. The final estimate and its variance are:
$$\bar n^\mathrm{pair}(M) = \frac{1}{N_\mathrm{pairs}}\sum_{i=1}^{N_\mathrm{pairs}} n_i^\mathrm{pair}(M)$$
$$\mathrm{Var}^\mathrm{pair}(M) = \frac{1}{N_\mathrm{pairs}(N_\mathrm{pairs}-1)}\sum_{i=1}^{N_\mathrm{pairs}}\bigl[n_i^\mathrm{pair}(M) - \bar n^\mathrm{pair}(M)\bigr]^2$$

### 5B.4 Comparison Benchmark

For each value of $N_\mathrm{pairs}$, also run an unpaired ensemble of $2N_\mathrm{pairs}$ independent random realizations and compute:

$$\mathrm{Var}^\mathrm{rand}(M) = \frac{1}{2N_\mathrm{pairs}(2N_\mathrm{pairs}-1)}\sum_{j=1}^{2N_\mathrm{pairs}}\bigl[n_j(M) - \bar n^\mathrm{rand}(M)\bigr]^2$$

This uses the same total computational cost (number of FRMF evaluations) as the paired ensemble. The **variance suppression factor** is:
$$\mathrm{VSF}(M) = \frac{\mathrm{Var}^\mathrm{rand}(M)}{\mathrm{Var}^\mathrm{pair}(M)}$$

The theoretical expectation is VSF $\approx 4$ for the HMF (from Angulo & Pontzen 2016, who validated this for Gaussian ICs). A VSF $> 1$ confirms that pairing is beneficial; VSF $\approx 1$ in the high-mass Poisson-noise tail is expected (Poisson shot noise is not reduced by pairing).

### 5B.5 Signal Preservation Check

For the PNG case, verify that pairing does not bias the non-Gaussian signal. Compute the ratio:

$$R^\mathrm{pair}(M) = \frac{\bar n^\mathrm{pair}_\mathrm{NG}(M)}{\bar n^\mathrm{pair}_\mathrm{G}(M)}$$

where the numerator uses PNG fields ($f_\mathrm{NL} \neq 0$) and the denominator uses Gaussian fields ($f_\mathrm{NL} = 0$), both with the same white-noise seeds and pairing structure. Compare $R^\mathrm{pair}(M)$ against the same ratio from the unpaired ensemble $R^\mathrm{rand}(M)$ and against the analytical predictions (§10). The two ratios should agree within noise, confirming that pairing neither enhances nor suppresses the PNG signal.

Additionally, measure the reduced skewness directly from the paired realizations (as in §12.4) and confirm it equals the analytical value $6f_\mathrm{NL}I(R)/\sigma_R^4$ — this is a clean test that the even part of the field (which carries the PNG signal) is unaffected by the sign flip.

### 5B.6 Suggested Parameter Choices

| Parameter | Suggested values |
|---|---|
| $N$ | 256 or 512 |
| $L$ | $500\,h^{-1}$ Mpc |
| $z$ | 0 |
| $f_\mathrm{NL}$ | $0, \pm 50, \pm 100$ (constant) |
| $N_\mathrm{pairs}$ | 50–200 (enough to estimate VSF to $\sim 10\%$) |
| Mass range | $10^{13}$–$10^{15}\,h^{-1}M_\odot$ |

Run at $z = 0$ first. The VSF may be mass-dependent: it is expected to be larger in the well-sampled intermediate-mass regime and to approach 1 in the rare-halo tail where Poisson noise dominates.

---

## 6. Phase 2: Convergence Study

### 6.1 Mass Range Accessible for Given $(N, L)$

The FRMF can only reliably measure $n(M)$ over a limited mass range:

**Lower mass limit** (resolution): the smoothing radius $R(M)$ must satisfy $R \gtrsim 2\Delta x = 2L/N$ to be resolved on the grid. This gives:
$$M_\mathrm{min} \approx \frac{4}{3}\pi\bar\rho_m \left(\frac{2L}{N}\right)^3 = \frac{4}{3}\pi\bar\rho_m \cdot 8 \left(\frac{L}{N}\right)^3$$

In practice, require $R \geq 3$–$4$ grid cells for the top-hat filter to be adequately sampled.

**Upper mass limit** (box size): the smoothing radius must satisfy $R \lesssim L/4$ for the top-hat variance $\sigma_R^2$ to be accurately realized (Pen 1997: the convolution picture gives exact $\sigma_R$ for $R \leq L/4$). This gives:
$$M_\mathrm{max} \approx \frac{4}{3}\pi\bar\rho_m \left(\frac{L}{4}\right)^3$$

Additionally, the number of independent spheres of radius $R$ in the box is $\sim (L/R)^3$; for counting statistics to be reliable, require $(L/R)^3 \gg 1$, i.e. $R \ll L$.

**Summary**: accessible mass range scales as $N^3$ cells and $L^3$ box:
$$M_\mathrm{min} \propto (L/N)^3, \qquad M_\mathrm{max} \propto L^3$$

### 6.2 Convergence Metrics

For Phase 2, systematically vary:
1. $N$ at fixed $L$ (resolution convergence): does $n(M)$ at a given $M$ change as $N$ doubles?
2. $L$ at fixed $N$ (box-size convergence): does the high-mass end converge as $L$ increases?
3. $N_\mathrm{real}$ (realization convergence): what $N_\mathrm{real}$ achieves sub-percent noise at a given mass?

The figure of merit is the fractional deviation from the PS formula:
$$\epsilon(M) = \frac{n_\mathrm{FRMF}(M) - n_\mathrm{PS}(M)}{n_\mathrm{PS}(M)}$$

Ideally $|\epsilon| < 0.01$ (1%) over the usable mass range.

### 6.3 Effect of Grid Discretization on $\sigma_R$

The discrete grid underestimates $\sigma_R$ because modes $k > k_\mathrm{Nyq}$ are absent. The fractional bias:
$$\frac{\sigma_R^2\big|_\mathrm{grid} - \sigma_R^2\big|_\mathrm{theory}}{\sigma_R^2\big|_\mathrm{theory}} = -\frac{\int_{k_\mathrm{Nyq}}^\infty P(k) W^2(kR)\, k^2\, dk / 2\pi^2}{\sigma_R^2}$$

This is negligible when $R \gg \pi/k_\mathrm{Nyq} = \Delta x$, i.e. when the top-hat scale is much larger than the cell size.

---

## 7. Gravitational Potential and Poisson Kernel

### 7.1 Poisson Equation

At linear order and $z = 0$, the Poisson equation in Fourier space relates the density contrast $\delta$ to the Bardeen gravitational potential $\Phi$ (in the matter-dominated limit):

$$\delta(\mathbf{k}) = \mathcal{M}(k)\, \Phi(\mathbf{k})$$

The Poisson kernel:
$$\mathcal{M}(k) = \frac{2k^2 c^2 T(k)}{3\Omega_m H_0^2}$$

In units where $k$ is in $h$ Mpc$^{-1}$ and using $c/H_0 = 3000\,h^{-1}$ Mpc:
$$\mathcal{M}(k) = \frac{2k^2 T(k) \times 3000^2}{3\Omega_m} \qquad (k \text{ in } h\,\mathrm{Mpc}^{-1},\; \mathcal{M} \text{ dimensionless})$$

Quick check: at $k = 0.1\,h$ Mpc$^{-1}$, $T \approx 0.7$, so $\mathcal{M} \approx 1.4 \times 10^5$. Since $\Phi \sim 10^{-5}$, one gets $\delta \sim \mathcal{M}\Phi \sim 1.4$, consistent with $\sigma_8 \sim 1$ at these scales.

The $\mathcal{M}(k)$ above is the $z = 0$ value. At redshift $z$:
$$\mathcal{M}(k, z) = \mathcal{M}(k, 0) \cdot D(z)$$

where $D(z)$ is normalized to 1 at $z=0$.

### 7.2 Power Spectrum of the Gravitational Potential

$$P_\Phi(k) = \frac{P(k)}{\mathcal{M}^2(k)}$$

The potential is nearly scale-invariant (Harrison–Zel'dovich) on large scales: $P_\Phi(k) \propto k^{n_s - 1} \to k^0$ as $k \to 0$.

---

## 8. Phase 3: Local $f_\mathrm{NL}$ Non-Gaussian Field

### 8.1 Local PNG Model

The local PNG model relates the Bardeen potential to a Gaussian field $\phi_G$:

$$\Phi(\mathbf{x}) = \phi_G(\mathbf{x}) + f_\mathrm{NL}\bigl[\phi_G^2(\mathbf{x}) - \langle\phi_G^2\rangle\bigr]$$

where $\phi_G$ is a Gaussian random field with power spectrum $P_\Phi(k)$. The subtraction of $\langle\phi_G^2\rangle$ ensures zero mean.

To leading order in $f_\mathrm{NL}$, the bispectrum of $\Phi$ is:
$$B_\Phi(k_1, k_2, k_3) = 2f_\mathrm{NL}\bigl[P_\Phi(k_1)P_\Phi(k_2) + P_\Phi(k_1)P_\Phi(k_3) + P_\Phi(k_2)P_\Phi(k_3)\bigr]$$

### 8.2 Field Generation Algorithm

1. **Gaussian potential field**: Generate $\phi_G$ with power spectrum $P_\Phi(k)$:
   $$\hat\phi_G(\mathbf{k}) = \hat\eta(\mathbf{k}) \cdot \sqrt{P_\Phi(k)} \cdot \mathbf{1}_{k\neq 0}$$
   $$\phi_G(\mathbf{x}) = \mathrm{IFFT}[\hat\phi_G] \cdot \frac{N^{3/2}}{L^{3/2}}$$

   where $\hat\eta = \mathrm{FFT}[\eta]$ is the Fourier transform of the unit white noise.

2. **Non-Gaussian correction** (in real space):
   $$\Phi_\mathrm{NG}(\mathbf{x}) = \phi_G(\mathbf{x}) + f_\mathrm{NL}\bigl[\phi_G^2(\mathbf{x}) - \langle\phi_G^2\rangle\bigr]$$

3. **Convert to density field** (via Poisson equation):
   $$\hat\delta_\mathrm{NG}(\mathbf{k}) = \mathcal{M}(k)\, \widehat{\Phi_\mathrm{NG}}(\mathbf{k})$$
   $$\delta_\mathrm{NG}(\mathbf{x}) = \mathrm{IFFT}[\hat\delta_\mathrm{NG}] \cdot \frac{N^{3/2}}{L^{3/2}}$$

4. **Smooth and count**: proceed as in Phase 1 §5.4–5.6 using $\delta_\mathrm{NG}$ in place of $\delta$.

### 8.3 Aliasing from $\phi_G^2$

Squaring $\phi_G$ in real space generates modes up to $2k_\mathrm{Nyq}$ in Fourier space, which alias back onto the grid. The standard mitigation is **3/2 zero-padding**: before squaring, embed the $N^3$ grid in a $(3N/2)^3$ grid by zero-padding the high-$k$ modes, perform the multiplication, then truncate back. This suppresses aliasing at the cost of $\times 3.375$ memory.

For typical parameters ($|f_\mathrm{NL}| \lesssim 100$, $N \geq 256$), the aliasing error at $z=0$ is $< 0.1\%$ in the power spectrum and can be safely ignored. For large $|f_\mathrm{NL}|$ or small grids, zero-padding should be applied.

### 8.4 Analytical Comparison: Reduced Skewness

The FRMF non-Gaussian mass function should be compared against the analytical predictions (§10). The key input to those is the **reduced skewness** $S_3(M)$.

For local $f_\mathrm{NL}$, the third cumulant of the smoothed density field is:
$$\langle\delta_R^3\rangle = 6f_\mathrm{NL}\, I(R)$$

$$I(R) = \int_0^\infty\frac{k_1^2\,dk_1}{2\pi^2}\int_0^\infty\frac{k_2^2\,dk_2}{2\pi^2}\int_{-1}^{1}\frac{d\mu}{2}\; \frac{P(k_1)W_R(k_1)}{\mathcal{M}(k_1)}\cdot\frac{P(k_2)W_R(k_2)}{\mathcal{M}(k_2)}\cdot\mathcal{M}(k_{12})W_R(k_{12})$$

where $k_{12} = \sqrt{k_1^2 + k_2^2 + 2k_1 k_2\mu}$ and $W_R(k) = W(kR)$.

In shorthand, defining:
$$f(k) \equiv \frac{P(k)W_R(k)}{\mathcal{M}(k)}, \qquad g(k) \equiv \mathcal{M}(k)W_R(k)$$

$$I(R) = \int \frac{k_1^2 dk_1}{2\pi^2}\int \frac{k_2^2 dk_2}{2\pi^2}\int_{-1}^{1}\frac{d\mu}{2}\; f(k_1)\, f(k_2)\, g(k_{12})$$

The **reduced skewness** $S_3(M) = \langle\delta_R^3\rangle / \sigma_R^4 = 6f_\mathrm{NL} I(R)/\sigma_R^4$ is a scale-dependent quantity (unlike equilateral shapes). An empirical fit accurate to $\sim5\%$ for $z \lesssim 10$ (Biagetti et al. 2022):
$$S_3(M, z) = \frac{1.8 \times 10^{-4}\, f_\mathrm{NL}}{\sigma_M^{0.838}(M, z)\, D^{0.162}(z)}$$

---

## 9. Phase 4: Running $f_\mathrm{NL}$ (Baldi et al. 2024 Model)

### 9.1 Tanh-Saturated Model

From Baldi et al. (2024, JCAP), Eq. (2.3):
$$f_\mathrm{NL}(k) = f_\mathrm{NL,max} \tanh\!\left(\alpha \frac{k}{k_0}\right)^{n_\mathrm{NG}}$$

Parameter definitions:
- $k_0 = 0.05\,\mathrm{Mpc}^{-1}$ (Planck CMB pivot scale; in $h^{-1}$ Mpc units: $k_0 = 0.05/h\, h\,\mathrm{Mpc}^{-1}$)
- $n_\mathrm{NG} = 2$ (running index in the paper)
- $f_\mathrm{NL,0}$: value at the pivot ($|f_\mathrm{NL,0}| \lesssim 10$ from Planck CMB bounds)
- $f_\mathrm{NL,max}$: saturation amplitude at $k \to \infty$ (models: $\pm 10^3$, $\pm 10^4$)
- $\alpha$: chosen so $f_\mathrm{NL}(k_0) = f_\mathrm{NL,0}$ exactly:

$$R \equiv \frac{f_\mathrm{NL,0}}{f_\mathrm{NL,max}}, \qquad \alpha = \frac{1}{2}\ln\frac{1 + R^{1/n_\mathrm{NG}}}{1 - R^{1/n_\mathrm{NG}}}$$

Note $|R| < 1$ required; $f_\mathrm{NL,0}$ and $f_\mathrm{NL,max}$ must have the same sign.

The model is CMB-consistent: at large scales ($k \ll k_0$), $\tanh(\alpha k/k_0) \approx \alpha k/k_0 \to 0$, so $f_\mathrm{NL}(k) \to 0$. At small scales ($k \gg k_0$), $f_\mathrm{NL} \to f_\mathrm{NL,max}$.

### 9.2 Generalized Bispectrum

For scale-dependent $f_\mathrm{NL}(k)$, the local bispectrum generalizes to:
$$B_\Phi(k_1, k_2, k_3) = 2\bigl[f_\mathrm{NL}(k_1)P_\Phi(k_2)P_\Phi(k_3) + f_\mathrm{NL}(k_2)P_\Phi(k_1)P_\Phi(k_3) + f_\mathrm{NL}(k_3)P_\Phi(k_1)P_\Phi(k_2)\bigr]$$

Each cyclic permutation weights the bispectrum by the amplitude at the wavenumber of the "short" leg (squeezed-triangle perspective), but the full three-permutation sum is retained.

### 9.3 Field Generation Algorithm

The non-Gaussian potential with this bispectrum is generated by:

$$\Phi_\mathrm{NG}(\mathbf{x}) = \phi_G(\mathbf{x}) + \phi_\mathrm{corr}(\mathbf{x}) - \langle\phi_\mathrm{corr}\rangle$$

where the correction is computed in Fourier space as:

$$\hat\phi_\mathrm{corr}(\mathbf{k}) = f_\mathrm{NL}(k) \cdot \widehat{\phi_G^2}(\mathbf{k})$$

and $\widehat{\phi_G^2}(\mathbf{k}) = \mathrm{FFT}[\phi_G^2(\mathbf{x})](\mathbf{k})$ is the Fourier transform of the squared field. In real space, $\phi_\mathrm{corr}(\mathbf{x}) = \mathrm{IFFT}[\hat\phi_\mathrm{corr}]$.

**Derivation**: This construction generates the bispectrum:
$$\langle\phi_G(k_1)\phi_G(k_2)\hat\phi_\mathrm{corr}(k_3)\rangle = 2f_\mathrm{NL}(k_3)P_\Phi(k_1)P_\Phi(k_2)(2\pi)^3\delta_D(k_1+k_2+k_3)$$

Summing the three cyclic permutations recovers $B_\Phi$ exactly. For constant $f_\mathrm{NL}(k) = f_\mathrm{NL}$, the formula reduces to the standard local PNG formula $\Phi_\mathrm{NG} = \phi_G + f_\mathrm{NL}[\phi_G^2 - \langle\phi_G^2\rangle]$.

**Full algorithm for Phase 4:**

1. Generate $\phi_G(\mathbf{x})$ with spectrum $P_\Phi(k)$ [same as Phase 3 step 1]
2. Compute $\phi_G^2(\mathbf{x})$ in real space (optionally with 3/2 zero-padding)
3. Forward FFT: $\widehat{\phi_G^2}(\mathbf{k}) = \mathrm{FFT}[\phi_G^2]$
4. Multiply by $f_\mathrm{NL}(k)$ in Fourier space: $\hat\phi_\mathrm{corr}(\mathbf{k}) = f_\mathrm{NL}(k)\cdot\widehat{\phi_G^2}(\mathbf{k})$, with $k=0$ mode set to zero
5. IFFT: $\phi_\mathrm{corr}(\mathbf{x}) = \mathrm{IFFT}[\hat\phi_\mathrm{corr}] \cdot N^{3/2}/L^{3/2}$
6. Subtract mean (enforce zero mean of $\phi_\mathrm{corr}$): $\phi_\mathrm{corr} \leftarrow \phi_\mathrm{corr} - \langle\phi_\mathrm{corr}\rangle$
7. Sum: $\Phi_\mathrm{NG}(\mathbf{x}) = \phi_G(\mathbf{x}) + \phi_\mathrm{corr}(\mathbf{x})$
8. Compute $\hat\delta_\mathrm{NG}(\mathbf{k}) = \mathcal{M}(k)\cdot\mathrm{FFT}[\Phi_\mathrm{NG}](\mathbf{k})$
9. Smooth and count as in Phase 1

Note: step 4 evaluates $f_\mathrm{NL}(k)$ on the 3D $k$-magnitude grid $k = \sqrt{k_x^2+k_y^2+k_z^2}$.

### 9.4 Generalized Reduced Skewness for Running $f_\mathrm{NL}$

The third cumulant for scale-dependent $f_\mathrm{NL}(k)$ is:
$$\langle\delta_R^3\rangle = 2(I_A + 2I_B)$$

$$I_A = \int \frac{k_1^2 dk_1}{2\pi^2}\int \frac{k_2^2 dk_2}{2\pi^2}\int_{-1}^{1}\frac{d\mu}{2}\; f_\mathrm{NL}(k_{12})\, f(k_1)\, f(k_2)\, g(k_{12})$$

$$I_B = \int \frac{k_1^2 dk_1}{2\pi^2}\int \frac{k_2^2 dk_2}{2\pi^2}\int_{-1}^{1}\frac{d\mu}{2}\; f_\mathrm{NL}(k_1)\, g(k_1)\, f(k_2)\, f(k_{12})$$

where $f(k) = P(k)W_R(k)/\mathcal{M}(k)$ and $g(k) = \mathcal{M}(k)W_R(k)$ as before.

**Self-consistency check**: for constant $f_\mathrm{NL}$, $I_A = I_B = I_\mathrm{const}$ and $2(I_A + 2I_B) = 6I_\mathrm{const}$, recovering $\langle\delta_R^3\rangle = 6f_\mathrm{NL} I(R)$.

The reduced skewness $S_3(R) = \langle\delta_R^3\rangle / \sigma_R^4$ is used in the analytical HMF ratio (§10).

### 9.5 Comparison Target

Compare the FRMF non-Gaussian/Gaussian ratio:
$$R_\mathrm{FRMF}(M, z) = \frac{n_\mathrm{FRMF,NG}(M, z)}{n_\mathrm{FRMF,G}(M, z)}$$

against the analytical MVJ formula (Baldi et al. 2024, Eq. 4.1), described in §10.3.

---

## 10. Analytical Non-Gaussian HMF Formulas

These are the reference results against which Phases 3 and 4 are tested.

### 10.1 Effective Collapse Threshold (MVJ)

From Matarrese, Verde & Jimenez (2000), the saddle-point approximation gives an effective threshold:
$$\delta_*(z) = \delta_c(z)\left[1 - \frac{S_{3,M}}{3}\,\delta_c(z)\right]^{1/2}$$

where $\delta_c(z) = \Delta_c/D(z)$. This modifies the PS formula by $\nu \to \nu_* = \delta_*/\sigma_M$:

**Gaussian limit**: $S_{3,M} = 0 \Rightarrow \delta_* = \delta_c$, standard PS recovered.

**Validity**: requires $\delta_c(z) \cdot |S_{3,M}| < 3$; breaks down for small masses at high $z$ or large $|f_\mathrm{NL}|$.

### 10.2 LV Edgeworth HMF Ratio

LoVerde et al. (2008) Eq. (4.19); Wagner & Verde (2011) Eq. (6.2):

$$R_\mathrm{LV}(M, z) = 1 + \frac{\sigma_M^2}{6\Delta_c(z)}\left[S_{3,M}\!\left(\nu^4 - 2\nu^2 - 1\right) + \frac{dS_{3,M}}{d\ln\sigma_M}\!\left(\nu^2 - 1\right)\right]$$

where $\nu = \Delta_c/\sigma_M$, $\Delta_c(z) = \sqrt{q}\,\delta_c/D(z)$, and $q$ is a fudge factor. The derivative $dS_{3,M}/d\ln\sigma_M$ is computed via central finite differences in $\ln R$:

$$\frac{dS_{3,M}}{d\ln\sigma_M} = \frac{dS_{3,M}/d\ln R}{d\ln\sigma_M/d\ln R}$$

Best for mild PNG ($|S_3|\sigma_M \ll 1$). **Warning**: can go negative at large $\nu$ (Edgeworth breakdown).

### 10.3 MVJ Ratio with Derivative Term (Baldi et al. 2024, Eq. 4.1)

$$R_\mathrm{MVJ}(M, z) = \exp\!\left(\frac{\Delta_c^3 S_{3,M}}{6\sigma_M^2}\right) \left|\frac{\Delta_c}{6\sqrt{1 - \Delta_c S_{3,M}/3}}\frac{dS_{3,M}}{d\ln\sigma_M} + \sqrt{1 - \Delta_c S_{3,M}/3}\right|$$

with $\Delta_c(z) = \sqrt{q}\, \delta_c/D(z)$. The fudge factor $q$ calibrated against N-body simulations:
- Baldi et al. (2024): $q = 1.5$ for NG$\pm 10^3$ and NG$+10^4$; $q = 4$ for NG$-10^4$
- Wagner & Verde (2011): $q = 0.75$ (MVJ) or $q = 0.90$ (LV) for local shape with SO halos

The absolute value is taken because both terms can have opposite signs for scale-dependent $S_{3,M}$.

**Gaussian limit**: $S_{3,M} = 0 \Rightarrow R_\mathrm{MVJ} = 1$.

**Breakdown**: when $1 - \Delta_c S_{3,M}/3 \leq 0$, the saddle-point fails; return NaN.

### 10.4 Grossi All-Orders Integral (Grossi et al. 2007, Eq. 4)

Resums all orders of $S_3\sigma$; preferred for large positive $f_\mathrm{NL}$ where the Edgeworth series fails:

$$P_\mathrm{NG}(>\delta_c) = \frac{1}{2} - \frac{1}{\pi}\int_0^\infty \frac{e^{-t^2/2}}{t}\sin\!\left(\nu t + \frac{S_3\sigma_M}{6}\, t^3\right) dt$$

where $\nu = \delta_c/\sigma_M$ and $t = \lambda\sigma_M$. The Gaussian result is $P_G = \mathrm{erfc}(\nu/\sqrt{2})/2$. The HMF ratio is $R = P_\mathrm{NG}/P_G$.

Returns NaN when the integrand oscillates too rapidly ($S_3\sigma_M \gg 1$).

**Summary of formula validity:**

| Formula               | Best regime                                              |
| --------------------- | -------------------------------------------------------- |
| LV Edgeworth          | Mild NG ($S_3  \sigma_M \lesssim 0.1$), any mass         |
| MVJ / Baldi Eq. (4.1) | Large negative $f_\mathrm{NL}$ (exponential suppression) |
| Grossi all-orders     | Large positive $f_\mathrm{NL}$ (strongly enhanced tail)  |

---

## 11. Phase 5: General Running Non-Gaussianity

### 11.1 Scope

Phase 5 generalizes Phase 4 to an **arbitrary bispectrum of the form**:

$$B_\Phi(k_1, k_2, k_3) = 2\bigl[F(k_1)P_\Phi(k_2)P_\Phi(k_3) + F(k_2)P_\Phi(k_1)P_\Phi(k_3) + F(k_3)P_\Phi(k_1)P_\Phi(k_2)\bigr]$$

where $F(k)$ is any user-supplied radial function. This includes:
- Constant: $F(k) = f_\mathrm{NL}$ → Phase 3
- Baldi tanh model: $F(k) = f_\mathrm{NL,max}\tanh(\alpha k/k_0)^{n_\mathrm{NG}}$ → Phase 4
- Power-law: $F(k) = f_\mathrm{NL,0}(k/k_p)^\alpha$
- Gaussian bump: $F(k) = f_\mathrm{NL,0}\exp[-\ln^2(k/k_0)/(2w^2)]/({\sqrt{2\pi}\,w})$
- Step function: $F(k) = f_\mathrm{NL,0}\Theta(k - k_\mathrm{cut})$
- Any model parameterized by a 1D function of $k$

### 11.2 Field Generation (Universal Algorithm)

The field generation is identical to Phase 4 with $F(k)$ in place of $f_\mathrm{NL}(k)$:

$$\hat\phi_\mathrm{corr}(\mathbf{k}) = F(k) \cdot \widehat{\phi_G^2}(\mathbf{k})$$

The rest of the pipeline (IFFT, subtract mean, add $\phi_G$, apply Poisson kernel) is unchanged.

**Interface**: the function $F(k)$ is supplied as a callable $F: k \mapsto \mathbb{R}$ (array-valued, $k$ in $h$ Mpc$^{-1}$). The algorithm evaluates $F$ on the 3D $k$-grid $k = |\mathbf{k}|$.

### 11.3 Analytical Comparison

For any $F(k)$, the analytical reduced skewness is:
$$\langle\delta_R^3\rangle = 2(I_A + 2I_B)$$

with the same integrals as in §9.4 but with $F(k)$ replacing $f_\mathrm{NL}(k)$. This provides the reference $S_3(R)$ for the MVJ/LV formula.

### 11.4 Bispectra Not of the Separable Local Form

Bispectra with non-trivial triangle-shape dependence (equilateral, orthogonal) cannot be written in the form $F(k_1)P(k_2)P(k_3) + \mathrm{cyc.}$ with a radial $F$. For these shapes:
- The quadratic construction must be replaced by a convolution kernel that depends on the full triangle $(k_1, k_2, k_3)$
- Such bispectra can be written as a sum of separable terms: $B = \sum_n \alpha_n(k_1)\beta_n(k_2)\gamma_n(k_3)$, each contributing a product of filtered fields
- This generalization is deferred and noted here as a future extension

---

## 12. Validation Strategy

### 12.1 Phase 1 vs Press-Schechter

At $z = 0$, compare $n_\mathrm{FRMF}(M)$ vs $n_\mathrm{PS}(M)$ over the accessible mass range.

**Method A (simple exceedance):** $f_A = 2\langle\hat f\rangle$ is algebraically equivalent to $\mathrm{erfc}(\nu/\sqrt{2})$ for any Gaussian field and any filter (see §5.5). Differentiating recovers PS exactly. Expected agreement: $\lesssim 1\%$ over $M_\mathrm{min} \lesssim M \lesssim M_\mathrm{max}$, limited only by statistical noise and grid discretization, not by physics.

**Method B (shoreline):** The first-upcrossing MF with a top-hat filter is not PS. Per BCEK Monte Carlo (their Fig. 5 and 9), the top-hat result deviates from PS by **~20% near the mass-function peak** and can differ by a factor of ~2 at the high-mass exponential tail. This is not an error — it is the physically correct excursion-set result for top-hat filtering. Expected: $n_\mathrm{shore}/n_\mathrm{PS}$ departs systematically from 1, with the direction and magnitude matching BCEK's published Monte Carlo.

The Phase 1 validation should therefore:
1. Verify Method A agrees with PS to $\lesssim 1\%$ (confirms field generation, smoothing, and counting are correct).
2. Run Method B and document $n_\mathrm{shore}/n_\mathrm{PS}$ as the baseline filter-correction curve; use this to interpret Phase 3–5 shoreline results.
3. Run Method C (ST moving barrier) and compare against the Sheth-Tormen mass function: expected agreement should be close to N-body ($\lesssim 20\%$ globally). Method C with the diffusing barrier should match PS with $\delta_c \to \sqrt{a}\,\delta_c$, i.e., the ratio $n_C/n_\mathrm{PS}$ should be a smooth function of $\nu$ with amplitude set by $a$.
4. Run Method D (ST barrier, then diffusing barrier) and verify: $n_\mathrm{D\text{-}ST}$ matches the analytic ST mass function; $n_\mathrm{D\text{-}diff}$ matches PS with $\delta_c \to \sqrt{a}\,\delta_c$ when averaged over many realizations. For Method D-diff, verify that the per-realization scatter in $n(M)$ is larger than for Method B (due to barrier stochasticity), and that this extra scatter decreases as $N_\mathrm{real}$ increases.
5. Run Method E (deformation tensor shoreline) with Gaussian ICs and compare against the SMT mass function (§4.1): since both derive from the same triaxial collapse physics (Sandvik criterion), $n_E/n_\mathrm{SMT}$ should be close to 1, and closer than $n_B/n_\mathrm{PS}$ to the PS ratio. This is the primary Gaussian validation for Method E.

**Summary of expected Gaussian-IC results:**

| Method | Barrier | Expected Gaussian HMF | Expected NG ratio $R = n_\mathrm{NG}/n_G$ |
|---|---|---|---|
| A | Constant $\delta_c$ | = PS exactly | = LV/MVJ at $\delta_c$ (naive PS extension) |
| B (shoreline) | Constant $\delta_c$ | BCEK top-hat (~20% off PS near peak) | ≈ LV/MVJ at $\delta_c$; correct leading order |
| C | ST moving $B_\mathrm{ST}(s)$ | = ST mass function analytically | ≈ ST × NG correction at $B_\mathrm{ST}$ |
| C | Diffusing (per-cell, marginal) | = PS with $\delta_c\to\sqrt{a}\,\delta_c$ analytically | NG exponent suppressed by $a^{7/2}$ — nearly Gaussian! |
| D (shoreline) | ST moving $B_\mathrm{ST}(s)$ | ≈ ST mass function | ≈ ST × NG correction at $B_\mathrm{ST}$ |
| D-diff per-cell | Diffusing per-cell random walk | ≈ PS with $\delta_c\to\sqrt{a}\,\delta_c$ | NG exponent suppressed by $a^{7/2}$ — nearly Gaussian! |
| E (shoreline + tidal) | $\delta_R > \delta_\mathrm{ell}(\lambda_1,\lambda_2,\lambda_3)/D(z)$ | ≈ SMT (§4.1); Sandvik triaxial threshold, no calibration | NG effect from $f_\mathrm{NL}$-dependent eigenvalue statistics; no $D_B(f_\mathrm{NL})$ needed; no signal dilution |

**Key finding (empirically confirmed):** D-diff per-cell gives near-zero NG ratio because per-cell barrier noise reduces the effective $S_3$ by $a^2$, suppressing the NG exponential from $e^{X}$ to $e^{a^{7/2}X}$. For $a=0.707$, a 20% NG effect from simulations (or Method B) becomes $\sim\!2\%$ from Method D-diff per-cell. As $D_B \to 0$, the effect recovers Method B — consistent with the observed behavior.

Convergence plots: $n_\mathrm{FRMF}/n_\mathrm{PS}$ vs $M$ for both methods, for several $(N, L)$ combinations and $N_\mathrm{real} = 1, 10, 100, 1000$.

### 12.2 Phase 3 vs Analytical HMF Ratios

For constant $f_\mathrm{NL} = \pm 10, \pm 50, \pm 100$, at $z = 0, 0.5, 1$:

1. Measure $R_\mathrm{FRMF}(M) = n_\mathrm{NG}/n_G$ from ratios of Gaussian and non-Gaussian FRMF runs
2. Compare with $R_\mathrm{LV}$ (§10.2), $R_\mathrm{MVJ}$ (§10.3), and $R_\mathrm{Grossi}$ (§10.4) using the analytically computed $S_3(M)$

The empirical skewness fit (§8.4) should reproduce $S_3(M)$ to $\sim 5\%$; use the full integral for precise comparison.

### 12.3 Phase 4 vs Baldi et al. Plots

Baldi et al. (2024) present $R(M, z=0.25)$ for models NG$\pm10^3$ and NG$\pm10^4$ (their Fig. 8 or equivalent). Procedure:
1. Digitize the N-body curves from the paper (provided by user)
2. Compute FRMF $R(M)$ using the tanh model with matching parameters
3. Compare; the FRMF result probes the analytical approximation, not the full N-body, so some discrepancy expected (FRMF uses linear density field and spherical collapse)

### 12.4 Measuring $S_3$ from Realizations

As an internal check, measure $S_3(R)$ directly from the FRMF realizations:
$$S_3^\mathrm{meas}(R) = \frac{\langle\delta_R^3\rangle}{\sigma_R^4} = \frac{(1/N^3)\sum_x \delta_R^3(x)}{[(1/N^3)\sum_x \delta_R^2(x)]^2}$$

This should match the analytical integrals $6f_\mathrm{NL} I(R)/\sigma_R^4$ (Phase 3) or $2(I_A + 2I_B)/\sigma_R^4$ (Phase 4). Agreement confirms the field generation is correct before any mass function comparison.

### 12.5 Method P (P1–P3) Validation

The purpose of this implementation phase is to test P1 and P2 (and, time permitting, P3) against N-body-calibrated references, and to characterize three things the algorithm depends on:

1. **Comparison with simulations.** For Gaussian ICs, compare $n_{P1}$, $n_{P2}$, $n_{P3}$ against PS, SMT (§4.1), and — where available — published N-body halo mass functions. P3 is expected to land close to Method E / SMT, since it uses the same Sandvik/SMT threshold, just evaluated only at peaks; P1 and P2 are the ones whose comparison to PS/SMT is genuinely informative, since neither uses any ellipsoidal-collapse threshold information at all.
2. **Grid resolution effects.** Run at several $(N, L)$ combinations to test the peak-finding resolution requirement flagged in §3.5 ($\Delta x \ll R_*$): check whether $n_P(M)$ converges as $N$ increases at fixed $L$, and whether the 26-neighbor peak test systematically miscounts peaks at coarse resolution relative to finer grids.
3. **Discard-vs-reduce threshold $f_\mathrm{min}$.** Vary $f_\mathrm{min}$ (step 3e, §5.5) and check for a spurious pileup of tiny reduced-mass halos at the low-mass end when $f_\mathrm{min}$ is too permissive, versus loss of legitimate low-mass halos when it is too strict. Report $n_P(M)$ sensitivity to $f_\mathrm{min}$ as a systematic-uncertainty band.
4. **Does Method P resolve the $\sqrt{0.707}$ issue?** The central scientific question: compare $n_{P1}/n_B$ (peak ensemble vs. all-positions ensemble, same constant barrier $\delta_c$ in both) against the empirical Sheth-Tormen boost $n_\mathrm{SMT}/n_\mathrm{PS}$ at high mass. If $n_{P1}/n_B$ tracks $n_\mathrm{SMT}/n_\mathrm{PS}$ reasonably well at large $\nu$, that is direct field-level evidence for the [[papers/other/Paranjape2012|Paranjape & Sheth (2012)]] ensemble-averaging mechanism — a purely statistical explanation for part of $a=0.707$, independent of Method E's ellipsoidal-collapse threshold. If $n_{P1}$ falls well short of $n_\mathrm{SMT}$, the ensemble effect is smaller in practice than the analytic Gaussian-statistics calculation suggested, and the ellipsoidal threshold (Method E/P3) is doing more of the work.

---

## 13. Summary of Algorithms

| Phase | Input | Key operation | Output |
|-------|-------|---------------|--------|
| 1 | $(N, L, N_\mathrm{real}, z)$ | Method A: $2\langle\mathbf{1}[\delta_R>\delta_c]\rangle$ (≡ PS for Gaussian); Method B: shoreline first-upcrossing (BCEK top-hat, ~20% off PS) | $n(M, z)$ vs PS |
| 1C | + barrier choice | Method C: $2\langle\mathbf{1}[\delta_R>B_\mathbf{x}]\rangle$ with ST or diffusing $B_\mathbf{x}$ (uniform or per-cell) | $n(M,z)$ vs ST or $\sqrt{a}\,\delta_c$ PS |
| 1D | + barrier choice | Method D: shoreline with ST moving barrier or per-cell diffusing barrier random walk | $n(M,z)$ vs ST or Maggiore & Riotto result |
| 2 | Grid survey | Vary $(N, L, N_\mathrm{real})$ | Convergence maps |
| 3 | + $f_\mathrm{NL}$ | $\Phi_\mathrm{NG} = \phi_G + f_\mathrm{NL}(\phi_G^2 - \langle\phi_G^2\rangle)$ | $R(M,z)$ vs LV/MVJ/Grossi |
| 4 | + $F(k) = $ tanh model | $\hat\phi_\mathrm{corr} = F(k)\widehat{\phi_G^2}$, IFFT, add to $\phi_G$ | $R(M,z)$ vs Baldi |
| 5 | + arbitrary $F(k)$ | Same as Phase 4 with general $F(k)$ | $R(M,z)$ for any local model |
| 5B | + pairing | $\Phi^\pm$ from $\pm\eta$, same $f_\mathrm{NL}(\phi_G^2-\langle\phi_G^2\rangle)$; average pair HMFs | VSF$(M)$, signal preservation check |
| E | NG field (any phase) | Compute $\Psi_{ij}(\mathbf{x})$ per scale (6 FFTs); per-cell 3×3 eigenvalues $\lambda_1\leq\lambda_2\leq\lambda_3$; shoreline with $\delta_R > \delta_\mathrm{ell}(\lambda_i)/D(z)$ | $R(M,z)$ with non-spherical collapse from first principles; no $D_B(f_\mathrm{NL})$ calibration |
| P1–P3 | Gaussian or NG field | 26-neighbor peak test (§3.5) restricted to unclaimed cells; barrier test (constant / ESPτ / Sandvik-SMT); spherical patch claim with discard-vs-reduce threshold $f_\mathrm{min}$ (§5.5) | $n_P(M,z)$; tests whether the peak ensemble (vs. all-positions) accounts for part of $a=0.707$ (§12.5) |

**Barrier combinations for PNG phases (3–5):** All of Methods A, B, C, D can be combined with non-Gaussian density fields from Phases 3–5. The most physically motivated combination for comparison with N-body is Method D-diff (correlated diffusing barrier + shoreline) applied to the non-Gaussian field from Phase 3, which directly implements the Maggiore & Riotto Paper III path-integral result with barrier stochasticity. The expected ratio $R = n_\mathrm{NG}/n_G$ should agree with the LV formula with $\delta_c \to \sqrt{a}\,\delta_c$.

---

## 14. Notation Quick Reference

| Symbol | Definition |
|--------|-----------|
| $N$ | Grid cells per dimension |
| $L$ | Box side length [$h^{-1}$ Mpc] |
| $\Delta x = L/N$ | Grid cell size [$h^{-1}$ Mpc] |
| $k_\mathrm{Nyq} = \pi N/L$ | Nyquist wavenumber [$h$ Mpc$^{-1}$] |
| $\bar\rho_m$ | Mean comoving matter density [$h^2 M_\odot$ Mpc$^{-3}$] |
| $P(k)$ | Linear matter power spectrum at $z=0$ [$(h^{-1}$ Mpc$)^3$] |
| $P_\Phi(k) = P(k)/\mathcal{M}^2(k)$ | Gravitational potential power spectrum |
| $\mathcal{M}(k) = 2k^2 T(k) \times 3000^2/(3\Omega_m)$ | Poisson kernel (dimensionless, $k$ in $h$ Mpc$^{-1}$) |
| $W(x) = 3(\sin x - x\cos x)/x^3$ | Top-hat window function |
| $\sigma_R$ | RMS density fluctuation smoothed on scale $R$ |
| $\Delta_c = 1.686$ | Spherical collapse threshold (EdS) |
| $D(z)$ | Linear growth factor normalized to 1 at $z=0$ |
| $\delta_c(z) = \Delta_c/D(z)$ | Linearly-extrapolated collapse threshold |
| $S_3(M) = \langle\delta_R^3\rangle/\sigma_R^4$ | Reduced skewness at mass $M$ |
| $\nu = \delta_c(z)/\sigma_M$ | Peak height |
| $n(M,z) = dn/d\ln M$ | Halo mass function [$h^3$ Mpc$^{-3}$] |
| $R(M,z) = n_\mathrm{NG}/n_G$ | Non-Gaussian HMF ratio |
| $\Psi_{ij}(\mathbf{x})$ | Deformation tensor at cell $\mathbf{x}$; IFFT of $(k_ik_j/k^2)\hat\delta_R(\mathbf{k})$ |
| $\lambda_1 \leq \lambda_2 \leq \lambda_3$ | Eigenvalues of $\Psi_{ij}(\mathbf{x})$ (ascending); satisfy $\sum_i\lambda_i = \delta_R(\mathbf{x})$ |
| $\delta_\mathrm{ell}(\lambda_1,\lambda_2,\lambda_3)$ | Sandvik et al. asphericity-dependent collapse threshold used in Method E (§3.4) |
| $H_{ij}(\mathbf{x})$ | Density Hessian at cell $\mathbf{x}$; IFFT of $-k_ik_j\hat\delta_R(\mathbf{k})$; $\mathrm{tr}\,H=\nabla^2\delta_R$ (§3.5) |
| $R_* = \sqrt3\,\sigma_1/\sigma_2$ | Natural peak-separation scale; grid resolution requirement for reliable peak-finding is $\Delta x \ll R_*$ |
| `IsPeak[x]`, `Claimed[x]` | Boolean grid arrays used by Method P: 26-neighbor local-maximum flag, and patch-ownership mask (§3.5, §5.5) |
| $\tau(\mathbf{x})$ | ESPτ shear scalar, $\propto\sqrt{\mathrm{tr}(\bar\Psi_{ij}\bar\Psi_{ij})}$; used in Method P2 barrier (§3.5) |
| $f_\mathrm{min}$ | Method P discard-vs-reduce threshold: minimum surviving fraction of a candidate's nominal volume to be recorded as a halo rather than discarded (§5.5, §12.5) |
