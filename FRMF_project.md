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

with calibrated parameters $\alpha_1 \simeq 0.2809$, $\alpha_2 = 1.3557$, $\alpha_3 \simeq 0.070$, $\alpha_4 \simeq 1.41205$, and eigenvalues in **ascending** order $\lambda_1 \leq \lambda_2 \leq \lambda_3$, computed from the density field linearly extrapolated to $z=0$.

**Redshift dependence (correction, 2026-08-24).** An earlier version of this section applied $D(z)$ as a uniform divisor of the whole bracket, $\delta_R(\mathbf{x}) > \delta_\mathrm{ell}(\lambda_1,\lambda_2,\lambda_3)/D(z)$. That is exact at $z=0$ but wrong at any other redshift: $(\lambda_2-\lambda_1)^{\alpha_2}$ is not homogeneous of degree 1, so dividing the *whole* nonlinear bracket by $D(z)$ is not the same as evaluating the threshold at the eigenvalues' actual *physical* value at redshift $z$, which is $D(z)$ times the $z=0$-extrapolated value (same argument as §3.6's derivation for Method E2's $T(u,s)$, which already got this right). The corrected collapse condition folds $D(z)$ into the shape terms before the fractional powers:

$$\delta_R(\mathbf{x}) > \frac{\delta_c}{D(z)}\left[1 + \alpha_1\big(D(z)(\lambda_2 - \lambda_1)\big)^{\alpha_2} + \alpha_3\big(D(z)(2\lambda_3 - \lambda_2 - \lambda_1)\big)^{\alpha_4}\right]$$

The two forms coincide at $z=0$ ($D(z)=1$); at $z>0$ the earlier (uncorrected) form inflates the shape correction by $D(z)^{-\alpha_2}$ instead of the correct $D(z)^{+(\alpha_2-1)}$, oversuppressing the mass function at higher $z$ (e.g. a spurious factor $\sim D(z)^{-1.71}\approx3\times$ at $z=1.45$, Planck2015). Method P2's ESP$\tau$ barrier (§3.5) and Method E2's $T(u,s)$ table (§3.6) have the analogous correction; see `GridField.compute_delta_ell!`'s docstring for the full derivation.

**Sign convention check**: both correction terms are non-negative in the ascending ordering:
- $(\lambda_2 - \lambda_1) \geq 0$: spread of the two smaller eigenvalues (oblate component).
- $(2\lambda_3 - \lambda_2 - \lambda_1) = (\lambda_3 - \lambda_1) + (\lambda_3 - \lambda_2) \geq 0$: how much the largest eigenvalue dominates (prolate component).

**Spherical limit**: for $\lambda_1 = \lambda_2 = \lambda_3 = \delta_R/3$, both corrections vanish and $\delta_\mathrm{ell} = \delta_c$, recovering the Press-Schechter threshold. Aspherical proto-halos always require higher density to collapse ($\delta_\mathrm{ell} > \delta_c$).

**Connection to the stochastic barrier**: averaged over the Doroshkevich distribution of tidal eigenvalues for a Gaussian random field, the mean threshold $\langle\delta_\mathrm{ell}\rangle(\sigma_R)$ increases with $\sigma_R^2$, reproducing the Sheth-Tormen moving barrier approximately without any free parameters. The cell-to-cell scatter in $\delta_\mathrm{ell}(\mathbf{x})$ is the physical origin of the barrier diffusion coefficient $D_B$ in §3.3.2 — here it is computed deterministically from the local tidal field rather than modeled as a random walk with a calibrated $D_B$.

**Why this works for non-Gaussian fields**: for PNG density fields, the eigenvalue statistics of $\Psi_{ij}$ differ from Gaussian. For positive $f_\mathrm{NL}^\mathrm{loc}$, overdense peaks tend to be more compact and isotropic (smaller asphericity corrections → lower $\delta_\mathrm{ell}$), reducing the effective barrier and boosting the high-mass HMF. For negative $f_\mathrm{NL}$, overdense peaks are more filamentary (larger asphericity corrections → higher $\delta_\mathrm{ell}$), suppressing the HMF. This $f_\mathrm{NL}$-dependence is derived directly from the generated density field, requiring no empirical calibration of $D_B(f_\mathrm{NL})$ (cf. Achitouv & Corasaniti 2012, [[wiki/papers/1109.3196v3.md]]). Method E therefore applies to any local PNG model, including running $f_\mathrm{NL}(k)$ from Phases 4–5, without re-calibration.

#### Alternative closed-form: SMT eq. (3)

Sheth, Mo & Tormen (2001) provide a 2-parameter **implicit** fit to the same BM96 ellipsoidal-collapse dynamics used in §3.6, in terms of the shape variables $e_v,p_v$ (§3.6) rather than $(\lambda_1,\lambda_2,\lambda_3)$ directly:

$$\frac{\delta_{cc}(e_v,p_v)}{\delta_{sc}} = 1+\beta\!\left[5(e_v^2\pm p_v^2)\frac{\delta_{cc}^2(e_v,p_v)}{\delta_{sc}^2}\right]^\gamma, \qquad \beta=0.47,\;\gamma=0.615$$

(plus sign for $p_v<0$, minus for $p_v>0$; $\delta_{sc}=\Delta_c=1.686$). Given $(e_v,p_v)$ — obtained from $(\lambda_1,\lambda_2,\lambda_3)$ via $e_v=(\lambda_3-\lambda_1)/(2\delta_R)$, $p_v=(\lambda_3+\lambda_1-2\lambda_2)/(2\delta_R)$ — this is solved for $\delta_{cc}$ by 1D root-finding (e.g. bisection or Brent's method on $x=\delta_{cc}/\delta_{sc}$), no ODE integration required at evaluation time. It is an alternative barrier for Method P3 (§5.5) alongside the Sandvik polynomial above, and is independently useful as a fast validation target for the BM96 ODE solver (§3.6, §12.6).

**Caveat — untested extrapolation range and finite convergence domain.** SMT calibrated eq. (3) only for modest ellipticities ($e_v\lesssim0.4$, their Fig. 1, at fixed initial $\delta_i=0.04215$ in an EdS universe) and report the fit is "good to better than 10 per cent or so" over that range. A direct numerical check (`code/compare_smt_sandvik.py`) further shows that **the implicit equation above has no finite solution at all beyond a critical ellipticity** (super-linear self-consistent equation in $x$, with exponent $2\gamma=1.23>1$): scanning $e_v\in[0,1]$, $|p_v|\leq e_v$, only 2099 of 9721 grid points (22%) admit a finite root when both eq. (3) and the self-consistent Sandvik substitution ($v=\delta_{cc}(e_v-p_v)$, $w=\delta_{cc}(3e_v+p_v)$) are solved together; both diverge together beyond $e_v\approx0.5$–$0.7$ (depending on $p_v$). Where both converge, the two fits disagree at the tens-of-percent level in $\delta_{cc}/\delta_c$: max $\approx2.1$ overall (driven by $p_v\to e_v$, where eq. (3)'s $e_v^2-p_v^2$ term vanishes but Sandvik's $w$-term does not), std $\approx0.27$; restricted to "typical peak" shapes $|p_v|\leq0.5e_v$: max $\approx0.96$, std $\approx0.13$; restricted to SMT's own tested range $e_v\leq0.5$: max $\approx0.99$, std $\approx0.18$. **Correction (superseding the "$e_v$ up to $\sim2$" estimate below and in §3.6): that estimate was wrong.** It assumed cells collapse near-marginally ($\delta_\mathrm{trial}\approx\delta_c$), giving $e_v\approx(u+s)/4$ from the required-coverage $(u_\mathrm{max},s_\mathrm{max})$ table — up to $\approx2$ at the $10^9\,M_\odot$ bin. But aspherical shapes need a correspondingly *larger* trace to collapse at all (that is the entire point of this ellipticity dependence), which shrinks the trace-normalized shape at the actual moment of collapse. Solving self-consistently (§12.7) shows the shape at collapse never exceeds $e_v\approx0.46$ across the full required-coverage table ($10^{15}$ down to $10^9\,M_\odot$), and the ODE itself has its own wall — no shape collapses at any trace, however large, past $e_v\approx0.6$–$0.7$ at $p_v=0$ (verified: pushing the trial trace to $100\delta_c$ changes nothing). So the ODE does **not** reach ellipticities beyond where SMT/Sandvik are defined; the three methods operate over essentially the same $e_v$ range. **Correction to an earlier version of this section (see §12.7): the case for Method E2 over Method E is much narrower than originally claimed.** An earlier analysis compared the raw (un-renormalized) BM96 ODE output directly against SMT/Sandvik, which are self-contained closed forms anchored to exactly $\Delta_c=1.686$ at zero shape; the raw ODE's own spherical value is $\approx1.599$ (Planck2015) due to the same $f_r$-truncation undershoot discussed above and in §12.6, so that comparison stacked a spurious constant $\sim5\%$ offset on top of the genuine shape-dependent disagreement. §12.7, corrected, finds that once this is fixed **and** the comparison is done the way each barrier is actually evaluated in production (Sandvik: directly on a cell's $(u,s)$, no self-consistent solving — see §12.7), Sandvik is close to unbiased over the typical-peak range ($u+s\lesssim1.6$, roughly $e_v\lesssim0.4$): mean $|{\rm error}|\approx2\%$, signed bias $\approx0$, max $\approx8\%$, growing to mean $\approx5\%$/max $\approx16\%$ only over the full table domain (rare, highly elongated peaks). SMT eq. (3) fares worse and more unevenly across $(e_v,p_v)$ (§12.7).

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

### 3.6 Ellipsoidal collapse ODE (Bond & Myers 1996) — physics for Method E2

**Purpose.** Method E (§3.4/§5.5) replaces the true ellipsoidal-collapse threshold with the Sandvik et al. polynomial fit. §12.7 (corrected — see that section for the derivation) finds the Sandvik polynomial, evaluated the way it is actually used in production (directly on a cell's $(u,s)$, no self-consistent solving), is close to unbiased over the typical-peak range ($u+s\lesssim1.6$): mean error $\approx2\%$, max $\approx8\%$, growing to mean $\approx5\%$/max $\approx16\%$ only over the full table domain (rare, highly elongated peaks) — **not** the earlier "10–30%+ systematic overestimate" claim, which conflated a spurious $\sim5\%$ normalization offset (raw BM96 ODE output vs. the fixed constant $\Delta_c=1.686$ Sandvik/SMT are anchored to) with genuine fit error. SMT eq. (3), used only for solver validation, fares worse and less evenly across $(e_v,p_v)$ (§12.7). Method E2 (§5.5) replaces the polynomial with a threshold read off a precomputed table $T(u,s)$, built by directly integrating the ellipsoidal-collapse dynamics for a dense grid of shapes — still measurably more accurate than Sandvik (§12.7: mean $0.3$–$0.4\%$, max $\sim1.3\%$ against the same table), just not by the margin previously claimed. This subsection specifies that dynamics exactly as given in Bond & Myers (1996, hereafter BM96), Appendix A ("The Homogeneous Ellipsoid Dynamics Approximation to Peak Collapse") together with §2.1.3, in enough detail to implement directly. No other ODE model (e.g. Stücker TC) is used here.

**Eigenvalue convention.** BM96 order eigenvalues $\lambda_{v3}\geq\lambda_{v2}\geq\lambda_{v1}$ (eq. 2.20; the 3-axis, largest eigenvalue, collapses first). This is the same ascending-with-subscript convention already used for Method E's Sandvik criterion (§3.4), $\lambda_1\leq\lambda_2\leq\lambda_3$ — **no relabeling is needed**: $\lambda_i \equiv \lambda_{vi}$ throughout this subsection. (Caution: [[papers/other/SMT2000|Sheth, Mo & Tormen (2001)]] reuse BM96's $e_v,p_v$ values but relabel which eigenvalue is "1" vs "3" — the two papers' eigenvalue formulas for $e,p$ still agree because $e,p$ only involve max/mid/min combinations, invariant under how the indices are attached, but their explicit $\lambda_1,\lambda_2,\lambda_3$ subscripts are swapped relative to BM96. This subsection uses BM96's own native labels, matching the Sandvik/Method E convention already in §3.4.)

#### State vector and master equation

Track the three principal-axis scale factors $a_i(t)$ ($X_i(t) = a_i(t)\,r_i$, with $r_i = R_\mathrm{pk}$ at the patch boundary) together with the background scale factor $\bar a(t)$. BM96 eq. (A13a), generalized from the EdS eq. (2.21) to include vacuum energy (flat $\Lambda$CDM, matching §1's cosmology — curvature does not appear explicitly; see caveats below):

$$\frac{d^2 a_i}{dt^2} = \frac{8}{3}\pi G\bar\rho_\mathrm{vac}\,a_i - 4\pi G\bar\rho_\mathrm{nr}(t)\,a_i\left[\frac{1}{3} + \frac{\delta_\mathrm{nr}}{3} + \frac{b_i'}{2}\delta_\mathrm{nr} + \lambda'_{\mathrm{ext},i}(t)\right], \qquad i=1,2,3$$

With $\bar\rho_\mathrm{nr}(t) = \bar\rho_{\mathrm{nr},0}/\bar a^3 = \dfrac{3H_0^2\Omega_m}{8\pi G\,\bar a^3}$ and $\bar\rho_\mathrm{vac} = \dfrac{3H_0^2\Omega_\Lambda}{8\pi G}$ (constant), the coefficients reduce to quantities already defined in §1:

$$\frac{d^2a_i}{dt^2} = H_0^2\Omega_\Lambda\, a_i - \frac{3H_0^2\Omega_m}{2\bar a^3}\,a_i\left[\frac{1}{3}+\frac{\delta_\mathrm{nr}}{3}+\frac{b_i'}{2}\delta_\mathrm{nr}+\lambda'_{\mathrm{ext},i}(t)\right]$$

closed by the background's own Friedmann equation (so the system is self-contained — no separate lookup of $\bar a(t)$ is needed during integration):

$$\frac{d\bar a}{dt} = \bar a\,H_0\,E(\bar a), \qquad E(\bar a)=\sqrt{\Omega_m/\bar a^3+\Omega_\Lambda} \quad \text{(§1.3)}$$

The nonlinear density contrast (eq. 2.22):

$$\delta_\mathrm{nr}(t) \equiv \frac{\bar a(t)^3}{a_1(t)a_2(t)a_3(t)} - 1$$

State vector for numerical integration: $\big(\bar a,\, a_1,\dot a_1,\, a_2,\dot a_2,\, a_3,\dot a_3\big)$ — 7 coupled first-order ODEs. Recommend working in units $H_0=1$ (time unit $H_0^{-1}$) so all quantities are $O(1)$.

#### Ellipsoid self-energy integrals $b_i$

The anisotropic force felt by axis $i$ from the ellipsoid's own (instantaneous, current-shape) mass distribution requires (eq. 2.23):

$$b_i'(t) = b_i(t) - \frac{2}{3}, \qquad b_i(t) = a_1a_2a_3\int_0^\infty \frac{d\tau}{[a_i^2+\tau]\prod_{n=1}^3[a_n^2+\tau]^{1/2}}$$

**Practical evaluation via Carlson's $R_D$.** Writing $\{j,k,l\}=\{1,2,3\}$ with $j$ the axis of interest, the denominator is $(a_j^2+\tau)^{3/2}(a_k^2+\tau)^{1/2}(a_l^2+\tau)^{1/2}$, which is exactly Carlson's degenerate elliptic integral (BM96 eq. A6, matching the standard definition used by `scipy.special.elliprd`):

$$b_j(t) = \frac{2}{3}\,a_1a_2a_3\;R_D\!\big(a_k^2,\,a_l^2,\,a_j^2\big), \qquad R_D(x,y,z)=\tfrac32\!\int_0^\infty\!\frac{d\tau}{\sqrt{(\tau+x)(\tau+y)}\,(\tau+z)^{3/2}}$$

so each $b_i(t)$ is one call to `scipy.special.elliprd(a_k**2, a_l**2, a_i**2)` per axis per timestep (no manual quadrature needed). At the spherical point $a_1=a_2=a_3$, $b_i=2/3$ for all $i$ (so $b_i'=0$), recovering $\delta_\mathrm{ell}=0$ correction.

**Implementation self-test.** BM96's own text states "Note that $b_1+b_2+b_3=0$" (Appendix A, immediately after eq. A6) — this is very likely a transcription slip in the source scan: the traceless combination is $b_1'+b_2'+b_3'=0$ by construction (each $b_i'=b_i-2/3$), which requires $\sum_i b_i = 2$, not $0$. This is confirmed independently from eq. (A8), $b_i'/2 = b_i/2-1/3$: summing over $i$ and imposing $\sum b_i'=0$ gives $\sum b_i = 2$. **Use $\sum_i b_i(t) = 2$ (exact for any $a_1,a_2,a_3$) as a unit test of the $R_D$ implementation** — it is a standard identity of the classical ellipsoid "index symbols" (e.g. Chandrasekhar 1969; Binney & Tremaine 1987) and should hold to machine precision at every timestep.

#### External tidal field: linear approximation (adopted)

BM96 give two approximations for $\lambda'_{\mathrm{ext},i}(t)$ (eq. A13b,c). Comparing them (their Fig. 14a) shows they agree closely once the ellipsoid is well inside collapse; the **linear approximation is adopted here** for simplicity and because it reuses machinery FRMF already has (§3.1's $D(a)$), rather than sourcing the tide from the ellipsoid's own instantaneous shape:

$$\lambda'_{\mathrm{ext},i}(t) = \lambda'_{vi}(t) = \lambda'_{vi}(t_0)\,\frac{D(\bar a(t))}{D(\bar a(t_0))}, \qquad \lambda'_{vi} \equiv \lambda_{vi} - \frac{F_\mathrm{pk}}{3}$$

i.e. the traceless part of the initial strain simply scales with the already-tabulated linear growth factor — **no separate ODE for the tide is needed.** Interpolate $D(\bar a)$ from a spline fit to the §3.1 quadrature rather than re-evaluating the integral at every ODE step. **Do not drop this term**: BM96 show (Fig. 14b, "isolated ellipsoid," no external tide) that omitting it gives qualitatively wrong linear-regime behavior — the self-consistent external tide is required to recover the Zel'dovich approximation at early times (BM96 §2.1.3, last paragraph).

#### Eigenvalues from shape and amplitude

Given the linear trace $F_\mathrm{pk}$ (the present quantity being solved for for a table entry) and shape parameters $e_v\geq0$, $-e_v\leq p_v\leq e_v$ (eq. 2.20b–d):

$$\lambda_3 = \frac{F_\mathrm{pk}}{3}(1+3e_v+p_v), \quad \lambda_2 = \frac{F_\mathrm{pk}}{3}(1-2p_v), \quad \lambda_1 = \frac{F_\mathrm{pk}}{3}(1-3e_v+p_v)$$

Equivalently, in terms of the already-defined Sandvik shape variables $v=\lambda_2-\lambda_1$, $w=2\lambda_3-\lambda_2-\lambda_1$ (§3.4) and using $\lambda_i\equiv\lambda_{vi}$:

$$v = F_\mathrm{pk}(e_v-p_v), \qquad w = F_\mathrm{pk}(3e_v+p_v) \quad\Longleftrightarrow\quad e_v=\frac{v+w}{4F_\mathrm{pk}},\;\; p_v = \frac{w-3v}{4F_\mathrm{pk}}$$

#### Dimensionless table parameterization

The physical eigenvalues at redshift $z$ are $D(z)\lambda_i^\mathrm{lin}$, so the collapse threshold as a function of the physical shape variables is the fundamental object to tabulate. Define, using the Sandvik shape variables $v=\lambda_2-\lambda_1$, $w=2\lambda_3-\lambda_2-\lambda_1$ (§3.4):

$$T(u,s) \equiv \frac{\delta_\mathrm{coll}^\mathrm{phys}(u\delta_c,\, s\delta_c)}{\delta_c}, \qquad u \equiv \frac{v_\mathrm{phys}}{\delta_c} = \frac{D(z)\,v}{\delta_c}, \quad s \equiv \frac{w_\mathrm{phys}}{\delta_c} = \frac{D(z)\,w}{\delta_c}$$

computed once at $z=0$ ($D=1$); it is universal (independent of $\sigma_R$ or $z$). The FRMF collapse criterion at redshift $z$ (used by Method E2, §5.5) becomes:

$$\delta_R(\mathbf{x}) > \frac{\delta_c}{D(z)}\;T\!\!\left(\frac{D(z)\,v_R(\mathbf{x})}{\delta_c},\;\frac{D(z)\,w_R(\mathbf{x})}{\delta_c}\right)$$

At $z=0$ this reduces to $\delta_R>\delta_c\,T(v/\delta_c,w/\delta_c)$, with $T(0,0)=1$ (spherical limit $=\delta_c$).

**Spherical renormalization (required in the implementation, not automatic).** A *raw* $T(u,s)$ table — one bisection pass with no post-processing — does **not** satisfy $T(0,0)=1$: it comes out to $\approx0.95$ (raw $\delta_\mathrm{coll}(0,0)\approx1.60$), reflecting BM96's own acknowledged $f_r=0.18$ freeze-out-truncation undershoot (§12.6 item 1: BM96 1996 App. A state directly that $f_r=0.18$ gives "1.61, not 1.69"). This is a known artifact of the *discrete* freeze-out cutoff, not new physics — the continuum (no-truncation) spherical-collapse limit is exactly $\Delta_c=1.686$ (verified independently via the closed-form Kepler/cycloid reduction, §12.6), and every other FRMF barrier (`ConstantBarrier`/PS, Method E's Sandvik polynomial, which is exactly $\Delta_c$ at zero asphericity by construction) is anchored to $\Delta_c$ at sphericity. Using the raw table for Method E2/P4 would give them a spurious $\sim5\%$ "easier to collapse" bias relative to every other method even for perfectly round cells. The implementation therefore divides the whole table by its own raw spherical value before use (`build_collapse_table`'s `normalize_spherical=true` default), mirroring the renormalization §12.6 already applies for the SMT/Sandvik solver-validation comparison.

**Eigenvalue recovery at a table grid point $(u,s)$ and trial trace $\delta$:** at a trial trace $\delta\equiv F_\mathrm{pk}$ and fixed $(u,s)=(v/\delta_c,w/\delta_c)$, using the shape formulas above,

$$\lambda_1 = \frac{\delta}{3}-\frac{u\delta_c}{2}-\frac{s\delta_c}{6}, \quad \lambda_2 = \frac{\delta}{3}+\frac{u\delta_c}{2}-\frac{s\delta_c}{6}, \quad \lambda_3 = \frac{\delta}{3}+\frac{s\delta_c}{3}, \qquad e_v=\frac{(u+s)\delta_c}{4\delta},\;\; p_v = \frac{(s-3u)\delta_c}{4\delta}$$

**Required table coverage** (covering $\sim4\sigma$ of the Doroshkevich distribution of $(v,w)$ at each mass scale):

| Mass | $\sigma_R$ | typical $u$ | typical $s$ | needed $u_\mathrm{max}$ | $s_\mathrm{max}$ |
|---|---|---|---|---|---|
| $10^{15}\,M_\odot$ | 0.3 | 0.11 | 0.20 | 0.45 | 0.78 |
| $10^{13}\,M_\odot$ | 0.6 | 0.22 | 0.39 | 0.90 | 1.55 |
| $10^{11}\,M_\odot$ | 1.2 | 0.45 | 0.78 | 1.80 | 3.12 |
| $10^{9}\,M_\odot$ | 2.0 | 0.75 | 1.30 | 3.0 | 5.2 |

Suggested grid: $u\in[0,4]$, $s\in[0,8]$, $100\times200$ points. Cells where no collapse occurs by $\delta=8\delta_c$ are marked $T=\infty$ — in practice this is empirically **empty** across the full suggested grid (verified: the production table has 0% $T=\infty$). This is not evidence the ODE reaches large ellipticities where the closed-form fits diverge; it is a feature of the $(u,s)$ parametrization itself. $(u,s)=(v/\delta_c,w/\delta_c)$ are the cell's fixed, trace-independent physical shear values; as the bisection raises the trial trace $\delta$ searching for the threshold, the *implied* shape at that trace, $e_v=(u+s)\delta_c/(4\delta)$, shrinks — more elongated $(u,s)$ points simply resolve to a larger critical trace at a correspondingly milder shape, not to "no solution." Checked directly against this table's own $(u_\mathrm{max},s_\mathrm{max})$ entries (§12.7): the shape at the resolved threshold never exceeds $e_v\approx0.46$, comfortably inside where the ODE itself remains finite ($e_v\lesssim0.6$–$0.7$ at $p_v=0$, confirmed independent of trace amplitude).

**Computational cost**: $\sim20{,}000$ grid points $\times$ 10 bisection iterations $\times$ one 7-ODE integration each (§ "From the ODE to a table entry" below) — a one-time precomputation, parallelizable across grid points, stored as a 2D array for all subsequent FRMF runs.

#### Initial conditions

Set up at scale factor $\bar a(t_0)=a_i^\mathrm{start}$ deep in the linear regime (BM96 use $z_\mathrm{start}=40$ for their Fig. 14; **verify the result is insensitive to starting earlier** — BM96 note this insensitivity holds provided the external tide is correctly included). From the Zel'dovich setup (eq. 2.24), expressed in the dimensionless $a_i$ variables consistent with the rest of Appendix A (the source text's eq. 2.24 mixes $X_i$ and a term with no explicit $R_\mathrm{pk}$ factor, which is dimensionally inconsistent for $\dot X_i$ but *is* dimensionally consistent read as an equation for $\dot a_i \equiv \dot X_i/R_\mathrm{pk}$ — we adopt that reading here, independently confirmed by differentiating $X_i(t)=\bar a(t)R_\mathrm{pk}[1-\lambda_{vi}(t)]$ using the Zel'dovich velocity relation, eq. 2.3):

$$a_i(t_0) = \bar a(t_0)\big[1-\lambda_{vi}(t_0)\big], \qquad \dot a_i(t_0) = H(t_0)\,a_i(t_0) - \bar a(t_0)\,H_D(t_0)\,\lambda_{vi}(t_0)$$

where $H(t_0)=H_0E(\bar a(t_0))$ and $H_D(t_0)\equiv \dot D/D\big|_{t_0} = H(t_0)\left.\dfrac{d\ln D}{d\ln a}\right|_{\bar a(t_0)}$. Since this is needed only once (at $t_0$), obtain it by numerically differentiating the same $D(a)$ spline used for the external tide (a two-point centered finite difference in $\ln a$ is sufficient) rather than solving a separate growth-rate ODE.

#### Freeze-out and the virialization criterion

For each axis independently, once $\dot a_i<0$ (infall) and $a_i(t)$ reaches $a_i = f_r\,\bar a(t)$, **freeze it**: hold $a_i$ fixed at that value for all later times (do not continue integrating axis $i$'s equation of motion). Adopt $f_r=0.18$ (BM96 §2.1.3; reproduces the standard spherical virial density contrast of 179; BM96's Appendix A quotes $f_r=0.177$ for the same purpose — the two are consistent to the quoted precision, use $f_r=0.18$). **Practical implementation**: integrate with `scipy.integrate.solve_ivp`, one terminal `event` per active axis for $a_i(t)-f_r\bar a(t)=0$ (only while $\dot a_i<0$); on each triggered event, fix that axis's $(a_i,\dot a_i)=(f_r\bar a(t_\mathrm{event}), 0)$, remove it from the active state, and restart the integration for the remaining axes from the event time.

"Virialization" (BM96's collapse indicator) is the freeze-out of the **last** axis to collapse — $\lambda_1$ (smallest eigenvalue), i.e. axis 1 in BM96's own numbering. Record $\bar a_c \equiv \bar a(t)$ at the moment axis 1 freezes.

#### From the ODE to a table entry $T(u,s)$

To fill in one entry of the $T(u,s)$ table above via bisection on the trial trace $\delta$: for each trial $\delta$, compute $(e_v,p_v)$ as above, set $F_\mathrm{pk}(t_0) = \delta\cdot D(\bar a(t_0))/D(1)$ (so that the *linearly extrapolated-to-$\bar a=1$* trace equals $\delta$), run the 7-ODE system from $t_0$ to $\bar a=1$, and check whether axis 1 has frozen by $\bar a=1$. Bisect on $\delta$ (smaller $\delta$ = less collapsed) to find the threshold $\delta=\delta_\mathrm{coll}(u,s)$ separating "collapsed by $\bar a=1$" from "not yet." **This requires one full ODE re-integration per bisection step — the nonlinear $b_i(t)$ feedback means there is no shortcut via linear rescaling of a single reference run.** $T(u,s)\equiv\delta_\mathrm{coll}(u,s)/\delta_c$.

#### Caveats from BM96 relevant to this study

- **Freeze-out sensitivity grows with ellipticity.** BM96 (Appendix A) report the 1-axis collapse redshift changes by ~1% (at $e_v=0.1$) to 4–5% ($e_v=0.3$) when $f_r$ is varied from 0.177 to 0.1, and by 10–20% for the extreme $f_r=0.01$. They only characterize this sensitivity up to $e_v\sim0.3$–0.4. FRMF's cells only reach shapes up to $e_v\approx0.46$–0.5 at the moment of collapse (§12.7, correcting the earlier "$e_v$ up to $\sim2$" estimate) — just outside, not wildly beyond, BM96's own characterized range. $f_r$-sensitivity there is still not directly tested by this implementation, but the gap to close is much smaller than originally thought.
- **Starting redshift must be high enough for the linear (Zel'dovich) initial conditions to be accurate** — BM96 note a "few percent error" otherwise. Verify convergence by re-running a subset of table points at a higher starting redshift and confirming $T(u,s)$ does not change.
- **Do not omit the external tide** (see above) — BM96's own isolated-ellipsoid test (no tide) fails to reproduce linear theory at early times; this is a known failure mode to guard against in the implementation, not a subtle numerical error.
- **The homogeneous-ellipsoid / tensor-virial approximation itself is acknowledged by BM96 as approximate**: it captures the volume-averaged interior dynamics, not a real (inhomogeneous) density profile, and cannot capture misalignment between the internal shear and the external tide, which BM96 state "plays an important role" in reality. This is a physical modeling limitation of the whole approach, independent of numerical accuracy.
- **A negative $\lambda_{vi}$ does not mean that axis never collapses.** BM96 note that for $e_v>0.33$, $\lambda_{vi}$ can be negative for the 1-axis, yet full collapse (all three axes freezing) can still occur, driven by nonlinear internal tides once the 3-axis has collapsed. An implementation that short-circuits "no collapse" for $\lambda_{vi}<0$ would be wrong.
- **Curvature and $\Lambda$ enter only through the background $H(\bar a)$ (and hence $\bar a(t)$, $D(\bar a)$)** — there is no separate explicit curvature term in the ellipsoid equation of motion itself (BM96 test $\Omega_\mathrm{vac}\neq0$ and $\Omega_\mathrm{curv}\neq0$ cosmologies in their Fig. 14 using exactly this master equation with only the background evolution changed). Consistent with FRMF's flat-$\Lambda$CDM-only assumption (§1).
- **Only nonrelativistic matter sources the internal (Poisson) term**; vacuum energy contributes solely the uniform, shape-independent acceleration $\tfrac83\pi G\bar\rho_\mathrm{vac}a_i$ — it does not source any $b_i'$-type anisotropic force.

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

**Collapse condition**: at smoothing scale $R$, mark cell $\mathbf{x}$ as first-upcrossing if the local density exceeds the Sandvik asphericity threshold, with $D(z)$ folded into the shape terms per the §3.4 correction:
$$\delta_{R_i}(\mathbf{x}) > \delta_\mathrm{ell}(\lambda_1,\lambda_2,\lambda_3;\,D(z))$$
$$\delta_\mathrm{ell} = \frac{\delta_c}{D(z)}\!\left[1 + 0.2809\,\big(D(z)(\lambda_2 - \lambda_1)\big)^{1.3557} + 0.070\,\big(D(z)(2\lambda_3 - \lambda_2 - \lambda_1)\big)^{1.41205}\right]$$
where $\lambda_1 \leq \lambda_2 \leq \lambda_3$ are the ascending eigenvalues of the deformation tensor at cell $\mathbf{x}$, computed from the $z=0$-extrapolated field.

**Algorithm** (replaces step 3b of the Method B shoreline):

1. Initialize Shore[$\mathbf{x}$] = False for all cells.
2. For each $R_i$ in decreasing order:
   a. Compute $\hat\delta_{R_i}(\mathbf{k})$ (top-hat smoothed density, as in §5.4).
   b. Compute the six deformation tensor components in Fourier space and transform to real space:
      $$\Psi_{\alpha\beta}(\mathbf{x}) = \mathrm{IFFT}\!\left[\frac{k_\alpha k_\beta}{k^2}\,\hat\delta_{R_i}(\mathbf{k})\right], \quad (\alpha,\beta) \in \{(x,x),(y,y),(z,z),(x,y),(x,z),(y,z)\}$$
      Set $k=0$ mode to zero before each IFFT.
   c. At each cell $\mathbf{x}$ with Shore[$\mathbf{x}$] = False, assemble the $3\times3$ symmetric matrix $[\Psi_{\alpha\beta}(\mathbf{x})]$ and compute all three eigenvalues $\lambda_1 \leq \lambda_2 \leq \lambda_3$ (ascending).
   d. Compute $\delta_\mathrm{ell}(\mathbf{x}) = \frac{\delta_c}{D(z)}[1 + 0.2809\,(D(z)(\lambda_2{-}\lambda_1))^{1.3557} + 0.070\,(D(z)(2\lambda_3{-}\lambda_2{-}\lambda_1))^{1.41205}]$. Mark: Shore[$\mathbf{x}$] = True where $\delta_{R_i}(\mathbf{x}) > \delta_\mathrm{ell}(\mathbf{x})$.
3. Compute exceedance fractions and mass function as in §5.6.

**Computational cost**: six additional FFTs per smoothing scale (one per tensor component), plus per-cell 3×3 eigenvalue decomposition (negligible: $\sim100$ FLOPs per cell vs $\sim N\log N$ per FFT). Total cost $\approx 7\times$ Method B per scale. Memory: six additional $N^3$ float arrays for the tensor components (reused across scales).

**Expected behavior**:
- *Gaussian ICs*: the per-cell eigenvalue threshold acts as a spatially varying moving barrier (§3.4 connection to Sheth-Tormen). Expected Gaussian HMF: closer to N-body than Method B with no extra calibration parameters.
- *Non-Gaussian ICs*: the PNG density field's eigenvalue distribution encodes the $f_\mathrm{NL}$-dependent shape statistics of proto-halos, capturing the HMF ratio $R(M,z)$ without $D_B(f_\mathrm{NL})$ calibration.
- *No NG signal dilution*: unlike Method D-diff (which suppresses the NG signal by $a^{7/2}$ in the exponent), Method E computes $\lambda_3(\mathbf{x})$ deterministically from the density field — no barrier noise is introduced.

**Key assumption**: the parameters $\alpha_1$–$\alpha_4$ in $\delta_\mathrm{ell}$ are from Sandvik et al. (2006) as given in Maggiore & Riotto 2010 Paper II eq. (15). For the ratio $R(M,z) = n_\mathrm{NG}/n_G$, only the relative change in eigenvalue statistics between NG and G runs matters — any residual calibration offset in $\delta_\mathrm{ell}$ cancels in the ratio.

#### Method E2: BM96 ODE-table shoreline

Identical to Method E's shoreline (steps a–c above), except step d replaces the Sandvik polynomial with a table lookup $T(u,s)$ built by direct integration of the BM96 ellipsoidal-collapse ODE (§3.6), removing the polynomial fit's quantified inaccuracy (§3.4, "Alternative closed-form: SMT eq. (3)"; §12.7) rather than an extrapolation risk — see §3.6's Purpose note for why "extrapolation" was the wrong framing.

**One-time precomputation** (before any FRMF realization is run):
1. Choose the $(u,s)$ grid from §3.6's "Required table coverage" table (suggested $u\in[0,4]$, $s\in[0,8]$, $100\times200$ points).
2. For each grid point, bisect on the trial trace $\delta$ using the §3.6 ODE as the black box (recommended upper bound $\delta=8\delta_c$; mark $T=\infty$ if no collapse is found there). **Do not assume $\delta_c$ is a safe non-collapsed lower bracket bound** — per §12.6 item 1's finding, the $f_r$ freeze-out approximation undershoots $\delta_c$ by a few percent (BM96's own reported example: $1.61$ vs. $1.69$), so $\delta_c$ itself is typically *already* inside the collapsed region for near-spherical shapes. An implementation that bisects $[\delta_c,8\delta_c]$ without first checking whether $\delta_c$ is already collapsed will silently converge to $\delta_c$ regardless of the true threshold (caught in practice — see the note in §12.6). Verify the lower bound is not collapsed before bisecting, expanding it downward if it is.
3. Store $T(u,s)$ as a 2D array (one-time cost $\sim20{,}000$ points $\times$ 10 bisection steps $\times$ one 7-ODE integration each — seconds to minutes per point given the freeze-out event handling in §3.6, so parallelize across grid points).

**Per-cell collapse condition** at smoothing scale $R$, redshift $z$:
$$\delta_{R_i}(\mathbf{x}) > \frac{\delta_c}{D(z)}\;T\!\left(\frac{D(z)\,v_{R_i}(\mathbf{x})}{\delta_c},\;\frac{D(z)\,w_{R_i}(\mathbf{x})}{\delta_c}\right)$$
using $v_R,w_R$ from the same $\Psi_{ij}$ eigenvalues already computed for Method E (step b of Method E's algorithm) — Method E2 reuses Method E's field pipeline entirely, only the barrier lookup changes from a closed-form polynomial to a bilinear (or spline) interpolation on the precomputed $T(u,s)$ table.

**Cost**: identical field/eigenvalue cost to Method E (six FFTs + eigendecomposition per scale) plus a cheap 2D table interpolation per cell — the ODE cost is entirely absorbed into the one-time precomputation.

**Status**: fully implemented. ODE solver, table-build pipeline, and solver validation in `src/EllipsoidalCollapse.jl` / `scripts/build_collapse_table.jl` / `scripts/validate_bm96_ode.jl` / `notebooks/validate_bm96_ode.ipynb` (§12.6 correctness check, §12.7 SMT/Sandvik accuracy comparison, both passing). The per-cell collapse condition above is evaluated via `EllipsoidalCollapse.t_e2_fit(u,s)` — a closed-form fit (Levenberg-Marquardt least squares; 5 additive terms, one exponent fixed rather than fit — see `_T_E2_FIT_COEFFS`'s docstring for why) to the **spherically-renormalized** production $T(u,s)$ table (previous paragraph): worst-case 1.25% error over the full grid, 1.23% restricted to the core ($e_v\lesssim0.4$), exact (0%) at the spherical point by construction, cross-validated on 17 off-grid points (max 0.96%) with no sign of overfitting — comfortably inside the tightened $\le1\%$-at-the-core target (revised down from an initial 5%/10% target once it became clear the original ~5-7% ODE-vs-fit mismatch at $(0,0)$ was mostly the *un-renormalized* table's freeze-out offset, not fit quality; the fit itself was already within 1.8% of its un-normalized training table at the origin). A bilinear-interpolation fallback was evaluated but not needed once the fit met the target directly; interpolation against the (also renormalized) table would in any case be near-exact (measured worst-case 0.26% at cell midpoints) if ever wanted. `Barrier.ODETableBarrier` implements the fit as the shoreline barrier (`GridField.compute_delta_ell_e2!`, mirroring `DeformationBarrier`/`compute_delta_ell!` exactly except for the per-cell reduction formula); `save_collapse_table`/`load_collapse_table` remain available for regenerating the table or re-fitting at a different resolution.

#### Method P: Peak-patch shoreline (P1–P4)

Unlike Methods A–E, which assign a trajectory to every cell independently (the "all positions" ensemble), Method P restricts halo-candidate identification to local density maxima and assigns each accepted peak its own Lagrangian patch, following the peak-patch construction of Bond & Myers (1996). The purpose of this implementation is to test, directly on FRMF's realized fields rather than assumed Gaussian statistics, whether restricting to the peak ensemble accounts for part of the empirical $a=0.707$ rescaling (Sheth, Mo & Tormen 2001) via a purely statistical mechanism — see §12.5 for the full validation plan. The four variants mirror the E/E2 barrier progression exactly (§3.4, §5.5), evaluated only at peak locations instead of every cell.

**Shared algorithm** (identical for P1–P4 — only the barrier test in step 3c differs):

1. Initialize `Claimed[x] = False` for all $N^3$ cells.
2. Choose a decreasing sequence of smoothing radii $R_1 > R_2 > \cdots > R_{N_R}$ (log-spaced), as in Method B.
3. For each $R_i$ in decreasing order:
   a. Compute $\delta_{R_i}(\mathbf{x})$ (§5.4), and $\Psi_{ij}(\mathbf{x})$ (§3.4) if using P2, P3, or P4.
   b. Compute `IsPeak[x]` via the 26-neighbor test (§3.5) over the full field; restrict candidates to cells with `Claimed[x] = False`.
   c. **Barrier test** — accept candidate $\mathbf{x}$ if:
      - **P1 — constant barrier** (matches the original Paranjape & Sheth 2012 ESP model): $\delta_{R_i}(\mathbf{x}) > \delta_c/D(z)$. No shape information needed — only $H_{ij}$ for peak-finding. This is the cleanest isolation of the "ensemble effect": same threshold as Method B, only the ensemble (peaks vs. all cells) differs.
      - **P2 — ESPτ barrier** (matches Castorina, Paranjape, Hahn & Sheth 2016): $\delta_{R_i}(\mathbf{x}) > \delta_c/D(z) + \tilde\beta\,D(z)\,\sigma_{0,T}(R_i)\,\tau(\mathbf{x})$, $\tilde\beta=\beta\sqrt{(1-\gamma^2)/5}$, $\beta=0.5$, $\tau(\mathbf{x})$ from §3.5, both computed from the $z=0$-extrapolated field. Needs only $\Psi_{ij}$'s trace-free quadratic invariant, not a full eigendecomposition. (The extra $D(z)$ on the shear term, not just a whole-expression $1/D(z)$, is the same correction as Method E's -- see §3.4.)
      - **P3 — deformation-tensor barrier** (matches Method E): $\delta_{R_i}(\mathbf{x}) > \delta_\mathrm{ell}(\lambda_1,\lambda_2,\lambda_3;\,D(z))$ (§3.4's $D(z)$-corrected Sandvik polynomial, or SMT eq. (3) root-find), eigenvalues of $\Psi_{ij}(\mathbf{x})$ evaluated only at candidate cells.
      - **P4 — ODE-table barrier** (matches Method E2): $\delta_{R_i}(\mathbf{x}) > \delta_c\,T\!\big(v(\mathbf{x})D(z)/\delta_c,\ w(\mathbf{x})D(z)/\delta_c\big)/D(z)$, using the precomputed $T(u,s)$ lookup table (§3.6) evaluated at the peak's $\Psi_{ij}$ eigenvalues $v=\lambda_2-\lambda_1$, $w=2\lambda_3-\lambda_2-\lambda_1$. The one-time ODE-table precompute cost (§3.6, §5.5 Method E2) is unchanged; the per-realization lookup cost drops relative to Method E2 since only peak candidates are queried, not every cell.
   d. Process accepted candidates at this scale in descending $\delta_{R_i}$ order (largest local density first, approximating Bond & Myers/SMT's "largest predicted mass first" global ordering within a scale bin). For each: mark `Claimed[x] = True` for only the currently **unclaimed** cells within Euclidean distance $R_i$ (spherical exclusion, §3.5). Do not extend the patch outward to compensate for cells already claimed by an earlier (equal-or-larger) peak — the true patch boundary between competing peaks is set by that competition, not by a fixed radius computed in isolation.
   e. Let $V_i = \frac43\pi R_i^3/\Delta x^3$ be the nominal patch volume in cells, and $n_\mathrm{new}$ the number of cells newly marked in step d. If $n_\mathrm{new}/V_i < f_\mathrm{min}$ (discard-vs-reduce threshold, a tunable parameter — §12.5), discard the candidate: revert its cells to `Claimed = False` and do not record a halo. Otherwise record the **actual assigned mass** $M = \bar\rho_m\, n_\mathrm{new}\, \Delta x^3$ — not the nominal $\frac43\pi\bar\rho_m R_i^3$, which would overstate the mass whenever overlap occurred.
4. Bin the recorded $(M, \mathbf{x}_\mathrm{peak})$ list into $n_P(M,z)$.

**Data and cost summary:**

| Variant | Extra fields needed beyond $\delta_R$ | Per-candidate cost | Shape info used |
|---|---|---|---|
| P1 | $H_{ij}$ (peak-finding only) | none | none |
| P2 | $H_{ij}$, $\Psi_{ij}$ (for $\tau$) | scalar invariant | 1 scalar ($\tau$) |
| P3 | $H_{ij}$, $\Psi_{ij}$ (for eigenvalues) | $3\times3$ eigendecomposition or eq. (3) root-find | 2 shape params ($v,w$ or $e_v,p_v$) |
| P4 | $H_{ij}$, $\Psi_{ij}$, precomputed $T(u,s)$ table (§3.6) | table lookup | full $(u,s)$ table |

All four share the same peak-patch bookkeeping cost (sequential masking), which dominates over the barrier-evaluation cost difference between them. P4 additionally requires the one-time $T(u,s)$ precomputation (§3.6, §5.5 Method E2) to exist before any Method P run.

**Pseudocode (Method P1; P2/P3/P4 differ only in the `accept(...)` test — P4's `accept` calls the same $T(u,s)$ interpolation used by Method E2):**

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

### 12.5 Method P (P1–P4) Validation

The purpose of this implementation phase is to test P1 and P2 (and, time permitting, P3, then P4 once Method E2's table is validated per §12.6) against N-body-calibrated references, and to characterize three things the algorithm depends on:

1. **Comparison with simulations.** For Gaussian ICs, compare $n_{P1}$, $n_{P2}$, $n_{P3}$, $n_{P4}$ against PS, SMT (§4.1), and — where available — published N-body halo mass functions. P3 and P4 are expected to land close to Method E / Method E2 / SMT respectively, since each uses the corresponding ellipsoidal-collapse threshold, just evaluated only at peaks; P1 and P2 are the ones whose comparison to PS/SMT is genuinely informative, since neither uses any ellipsoidal-collapse threshold information at all. P4 additionally isolates whether any Method E2 vs. Method E discrepancy (§12.7's quantified Sandvik-vs-ODE inaccuracy) survives when evaluated only at peaks.
2. **Grid resolution effects.** Run at several $(N, L)$ combinations to test the peak-finding resolution requirement flagged in §3.5 ($\Delta x \ll R_*$): check whether $n_P(M)$ converges as $N$ increases at fixed $L$, and whether the 26-neighbor peak test systematically miscounts peaks at coarse resolution relative to finer grids.
3. **Discard-vs-reduce threshold $f_\mathrm{min}$.** Vary $f_\mathrm{min}$ (step 3e, §5.5) and check for a spurious pileup of tiny reduced-mass halos at the low-mass end when $f_\mathrm{min}$ is too permissive, versus loss of legitimate low-mass halos when it is too strict. Report $n_P(M)$ sensitivity to $f_\mathrm{min}$ as a systematic-uncertainty band.
4. **Does Method P resolve the $\sqrt{0.707}$ issue?** The central scientific question: compare $n_{P1}/n_B$ (peak ensemble vs. all-positions ensemble, same constant barrier $\delta_c$ in both) against the empirical Sheth-Tormen boost $n_\mathrm{SMT}/n_\mathrm{PS}$ at high mass. If $n_{P1}/n_B$ tracks $n_\mathrm{SMT}/n_\mathrm{PS}$ reasonably well at large $\nu$, that is direct field-level evidence for the [[papers/other/Paranjape2012|Paranjape & Sheth (2012)]] ensemble-averaging mechanism — a purely statistical explanation for part of $a=0.707$, independent of Method E's ellipsoidal-collapse threshold. If $n_{P1}$ falls well short of $n_\mathrm{SMT}$, the ensemble effect is smaller in practice than the analytic Gaussian-statistics calculation suggested, and the ellipsoidal threshold (Method E/P3) is doing more of the work.

### 12.6 BM96 ODE Solver Validation via SMT eq. (3)

Before using the §3.6 ODE to build the $T(u,s)$ table for Method E2, validate the solver implementation itself. [[papers/other/SMT2000|Sheth, Mo & Tormen (2001)]] built their closed-form eq. (3) precisely by fitting to numerical solutions of this same BM96 dynamics, and state the fit is "good to better than 10 per cent or so" over the range they tested (their Fig. 1: fixed initial linear overdensity $\delta_i=0.04215$ at high starting redshift in an EdS universe, $e_v$ up to $\sim0.4$, $|p_v|\leq e_v$). This gives a direct, independent correctness check with a known tolerance, reusing `code/compare_smt_sandvik.py`'s existing SMT eq. (3) root-finder (§3.4, "Alternative closed-form: SMT eq. (3)").

**Recommended procedure:**
1. **Spherical sanity check first.** Run the §3.6 ODE at $e_v=p_v=0$ (spherical) with small $\delta_i=0.04215$ at $z_\mathrm{start}=40$ (EdS background, $\Omega_m=1,\Omega_\Lambda=0$, matching SMT's own test setup exactly). Extract $\bar a_c^\mathrm{sph}$, the expansion factor at 1-axis freeze-out, and compute $\delta_i\cdot\bar a_c^\mathrm{sph}/\bar a(t_0)$. **This does NOT reproduce $\Delta_c=1.686$ to sub-percent** — BM96 (1996) Appendix A state directly that their freeze-out device with $f_r=0.18$ gives a linear threshold of "1.61, not 1.69, which translates into a 5% rise in the virialization redshift over the usual value adopted" (their own worked example, for the $\Lambda\neq0$ "cold collapse" case). The correct target for this check is therefore **BM96's own quoted $\approx1.61$, not $1.686$**; a correct implementation should land within about 1% of $1.61$ (confirmed: a from-scratch reimplementation got $1.604$, and independently reproduced $1.61$ via the closed-form Kepler/cycloid reduction in the $\delta_i\to0$ limit — the raw ODE dynamics and Zel'dovich initial conditions are exact, and the $\sim5\%$ gap from $1.686$ is *entirely* the freeze-out approximation's known, documented undershoot, not a bug). **A large deviation from $\approx1.61$ indicates an ODE or freeze-out bug; a large deviation from $1.686$ does not** — fix before proceeding only in the former case.
2. **Grid scan in $(e_v,p_v)$.** For a grid of $(e_v,p_v)$ within SMT's tested range ($e_v\lesssim0.4$, $|p_v|\leq e_v$ — the same range already used as the "core" sub-range in the SMT-vs-Sandvik comparison), run the same fixed-$\delta_i$, EdS setup, extract $\bar a_c(e_v,p_v)$, and compute
$$\delta_{cc}^\mathrm{ODE}(e_v,p_v) = \Delta_c\cdot\frac{\bar a_c(e_v,p_v)}{\bar a_c^\mathrm{sph}}$$
(normalizing by the spherical run rather than by $\delta_i$ directly cancels any residual freeze-out normalization offset).
3. **Compare to SMT eq. (3).** Root-find $\delta_{cc}^\mathrm{SMT}(e_v,p_v)$ from eq. (3) at the same grid points (reusing `smt_residual` from `code/compare_smt_sandvik.py`) and compute $|\delta_{cc}^\mathrm{ODE}-\delta_{cc}^\mathrm{SMT}|/\delta_{cc}^\mathrm{SMT}$.
4. **Interpretation.** Agreement to within SMT's stated ~10% over this range confirms the ODE implementation. Systematic disagreement exceeding that — restricted to this range where SMT itself validated the fit against the same dynamics — points to a bug (a likely candidate given the caveats in §3.6: sign or normalization error in $b_i'$, incorrect external-tide scaling, or a freeze-out/event-detection error), not a genuine BM96-vs-SMT physics discrepancy.
5. **Unit test independent of the full dynamics**: verify $\sum_i b_i(a_1,a_2,a_3) = 2$ (§3.6) for several representative $(a_1,a_2,a_3)$ triples — this isolates the Carlson-$R_D$ evaluation from the time integration and freeze-out logic.

**Caveat on step 2's normalization.** Fixing $\delta_i=0.04215$ and normalizing by the spherical run ($\Delta_c\cdot\bar a_c(e_v,p_v)/\bar a_c^\mathrm{sph}$) reproduces SMT's own literal test recipe but is only approximate away from the spherical point, and its fixed, small $\delta_i$ means most of the $(e_v,p_v)$ wedge never collapses at all (only ~28% of SMT's own tested grid collapses under this recipe), sharply limiting the comparison's coverage. §12.7 uses the more rigorous [`shape_delta_coll`](../src/EllipsoidalCollapse.jl) instead — bisecting the trace linearly extrapolated to today at fixed shape, the same convention `build_collapse_table` uses — for the definitive accuracy comparison. Use this section (12.6) only for the initial correctness check against SMT's own numbers; use §12.7 for anything quantitative.

### 12.7 SMT eq. (3) and Sandvik Accuracy over the Relevant $e_v$ Range

**This section was corrected after an initial version overstated both fits' inaccuracy** (see `notebooks/validate_bm96_ode.ipynb` and `notebooks/bm96_table_convention_comparison.ipynb` for the full derivations and diagnostic cells). Two independent issues were found and fixed:

1. **A normalization bug in the original procedure.** `shape_delta_coll(e_v,p_v)` — the low-level function that runs the raw BM96 ODE at fixed shape — was compared *directly*, un-normalized, against `smt_delta_cc`/`sandvik_delta_cc`. But `shape_delta_coll(0,0)` is **not** $\Delta_c=1.686$: it is $\approx1.599$ (Planck2015) / $\approx1.603$ (EdS), the same $f_r$-truncation undershoot documented in §12.6 item 1 (BM96's own "1.61, not 1.69"). SMT/Sandvik, by contrast, are self-contained closed forms algebraically anchored to exactly $\Delta_c$ at zero shape by their own construction. Comparing the two directly therefore stacked a spurious, constant $\sim5\%$ offset on top of the genuine shape-dependent disagreement, inflating every reported error. The fix is to self-normalize the ODE side first: $\delta_{cc}^\mathrm{ODE}(e_v,p_v) \equiv \Delta_c\cdot\mathrm{shape\_delta\_coll}(e_v,p_v)/\mathrm{shape\_delta\_coll}(0,0)$, guaranteed to equal $\Delta_c$ exactly at $(0,0)$ — the same device already used correctly for `delta_cc_ode_table` in the ODE-vs-SMT solver check (§12.6) and for the production $T(u,s)$ table itself (§3.6 "Spherical renormalization").

2. **A methodology mismatch for Sandvik specifically, found after fixing (1).** Even the corrected, self-normalized $\delta_{cc}^\mathrm{ODE}(e_v,p_v)$ is not quite the right comparison for Sandvik's accuracy, because it is inherently a *fixed-shape* quantity — "what trace does a shape need to just collapse" — obtained by solving `sandvik_delta_cc`'s implicit equation self-consistently for the trace at fixed $(e_v,p_v)$. **Production code never does this.** `DeformationBarrier`/`compute_delta_ell!` evaluates the Sandvik polynomial as a direct, explicit function of a cell's already-known $(u,s)$ (from its actual deformation-tensor eigenvalues) — no self-consistent solving anywhere in the pipeline (the same is true of `ODETableBarrier`/`t_e2_fit`). The fixed-shape comparison is unavoidable for SMT eq. (3), which has no other natural parametrization, but for Sandvik the fair comparison is direct: evaluate the Sandvik formula at each $(u,s)$ on the production table's own grid and compare against $\Delta_c\cdot T(u,s)$ — exactly what `ODETableBarrier` looks up, with no self-consistent solve or shape-space reparametrization involved.

**Procedure A — fixed-shape, self-normalized** (`notebooks/validate_bm96_ode.ipynb`; the fair comparison for SMT, and useful context for Sandvik):
1. For a grid of $e_v\in[0.02,0.65]$ at fixed $p_v\in\{0,0.25,-0.25\}$, compute $\delta_{cc}^\mathrm{ODE}(e_v,p_v)=\Delta_c\cdot\mathrm{shape\_delta\_coll}(e_v,p_v)/\mathrm{shape\_delta\_coll}(0,0)$ in both EdS ($\Omega_m=1$, matching SMT/Sandvik's calibration) and Planck2015 ($\Omega_m=0.3175$, FRMF's actual cosmology).
2. Compute $\delta_{cc}^\mathrm{SMT}$ and $\delta_{cc}^\mathrm{Sandvik}$ (self-consistent) at the same grid points.
3. Compare: cosmology-only effect (Planck-ODE vs. EdS-ODE), and each closed form against both ODE cosmologies.

**Procedure B — direct $(u,s)$-space, production-matching** (`notebooks/bm96_table_convention_comparison.ipynb`, "authoritative accuracy metric" section; the number to quote for Sandvik):
1. Evaluate the Sandvik polynomial directly at each $(u,s)$ on the production $100\times200$ table grid ($u\in[0,4]$, $s\in[0,8]$): $\delta_\mathrm{Sandvik}(u,s)=\Delta_c[1+0.2809(\Delta_c u)^{1.3557}+0.070(\Delta_c s)^{1.41205}]$.
2. Compare against $\Delta_c\cdot T(u,s)$, the production table's own (spherically renormalized) value at that grid point.
3. Report separately for the full domain and for the "core" typical-peak region $u+s\le1.6$ (roughly $e_v\lesssim0.4$ at the trace where a shape actually collapses — the same region `t_e2_fit`'s own accuracy is quoted over, §3.6).

**Findings:**
- **Cosmology barely matters for the ODE itself**: EdS vs. Planck2015 agree to within ~1% (max 1.6%) across the full range at all three $p_v$ values — the growth-factor extrapolation absorbs almost all of the cosmology dependence. The EdS-vs-Planck cosmology mismatch is *not* a significant source of SMT/Sandvik's inaccuracy.
- **Procedure A (fixed-shape, self-normalized)**, SMT vs. Planck-ODE, and Sandvik vs. Planck-ODE for context:

| $p_v$ | SMT, full range ($e_v\lesssim0.5$) | SMT, restricted to $e_v\le0.4$ | Sandvik, full range | Sandvik, restricted to $e_v\le0.4$ |
|---|---|---|---|---|
| $0.0$ | mean $+5\%$, max $17\%$ | mean $+4\%$, max $12\%$ | mean $+1\%$, max $23\%$ | mean $-1\%$, max $5\%$ |
| $0.25$ | mean $-2\%$, max $15\%$ | mean $-5\%$, max $15\%$ | mean $+5\%$, max $24\%$ | mean $+3\%$, max $9\%$ |
| $-0.25$ | mean $+17\%$, max $22\%$ | mean $+17\%$, max $22\%$ | mean $+6\%$, max $39\%$ | mean $+6\%$, max $39\%$ |

  $p_v=-0.25$ remains SMT's worst case even *inside* its own tested range ($e_v\le0.4$) — SMT's stated "~10% or so" does not hold uniformly in $p_v$. Sandvik does not compensate for SMT's weak spot: it is worse than SMT at $p_v=0.25$ (where SMT is closest to the ODE) and only better at $p_v=-0.25$ (where SMT is worst) — the two fits fail in different, non-overlapping parts of shape space.
- **Procedure B (direct $(u,s)$-space, the number that should be quoted for Sandvik)**: over the full table domain ($u\le4$, $s\le8$), Sandvik has mean error $5.3\%$ (max $16.0\%$) against the production table. Restricted to the core, typical-peak region ($u+s\le1.6$), Sandvik has mean error $2.0\%$ (max $8.0\%$) with **essentially zero signed bias** (mean signed error $+0.07\%$) — i.e. scatter, not a systematic over- or under-estimate. `t_e2_fit` (Method E2/P4's fit to the same table) is more accurate still by construction (mean $0.3$–$0.4\%$, max $\sim1.3\%$, both regions — it was fit directly to this table), but Sandvik's own accuracy in the region that matters for most halos is much better than Procedure A's fixed-shape numbers suggest.

**Conclusion (corrected)**: Method E2's ODE table remains measurably more accurate than the Sandvik polynomial (§3.6: $\sim0.3\%$ vs. $\sim2\%$ mean error in the core region, by the production-matching Procedure B), and clearly more accurate than SMT eq. (3) (which is not even used in production — solver-validation only). But the case is a modest, few-percent-level accuracy improvement in the core, not the originally claimed "10–30%+ systematic overestimate" — that number conflated a $\sim5\%$ normalization bug with genuine fit error, and additionally used a fixed-shape self-consistent-solve comparison that does not match how Sandvik is actually evaluated in production. Sandvik's accuracy is close to unbiased for typical peaks; both fits' errors grow toward the tail of the domain (highly elongated, rare shapes), where Method E2/P4's table lookup is the more clearly justified choice.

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
| **E2** | NG field (any phase) | Same as Method E, but $\delta_\mathrm{ell}$ replaced by a table lookup $T(u,s)$ precomputed from the BM96 ellipsoidal-collapse ODE (§3.6); solver validated against SMT eq. (3) (§12.6), fit accuracy quantified against Sandvik (§12.7) | $R(M,z)$ using a collapse threshold accurate to the ODE ($\sim0.3\%$ mean error) vs. Sandvik's $\sim2\%$ mean error in the core, typical-peak region (§12.7) |
| P1–P4 | Gaussian or NG field | 26-neighbor peak test (§3.5) restricted to unclaimed cells; barrier test (constant / ESPτ / Sandvik-SMT / $T(u,s)$ table); spherical patch claim with discard-vs-reduce threshold $f_\mathrm{min}$ (§5.5) | $n_P(M,z)$; tests whether the peak ensemble (vs. all-positions) accounts for part of $a=0.707$ (§12.5); P4 additionally tests Method E2's table evaluated only at peaks |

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
| $a_i(t)$, $\bar a(t)$ | BM96 ellipsoid principal-axis scale factors and background scale factor (§3.6); $X_i(t)=a_i(t)R_\mathrm{pk}$ |
| $\delta_\mathrm{nr}(t) = \bar a^3/(a_1a_2a_3)-1$ | Nonlinear density contrast during ellipsoidal collapse (§3.6, BM96 eq. 2.22) |
| $b_i(t)$, $b_i'=b_i-2/3$ | Ellipsoid self-energy integrals (BM96 eq. 2.23), evaluated via Carlson's $R_D$; satisfy $\sum_ib_i=2$ exactly (§3.6) |
| $F_\mathrm{pk}$, $e_v$, $p_v$, $\lambda_{vi}$ | BM96 linear trace, shear ellipticity, prolateness, and eigenvalues (eq. 2.20); $\lambda_{vi}\equiv\lambda_i$, same convention as Method E's $\lambda_1\leq\lambda_2\leq\lambda_3$ (§3.6) |
| $f_r=0.18$ | BM96 radial freeze-out factor; axis $i$ freezes when $a_i=f_r\bar a$ during infall (§3.6) |
| $T(u,s)$ | Method E2 ODE-table collapse threshold, $\delta_\mathrm{coll}(u,s)/\delta_c$ (§3.6, §5.5) |
