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

---

## 13. Summary of Algorithms

| Phase | Input | Key operation | Output |
|-------|-------|---------------|--------|
| 1 | $(N, L, N_\mathrm{real}, z)$ | Method A: $2\langle\mathbf{1}[\delta_R>\delta_c]\rangle$ (≡ PS for Gaussian); Method B: shoreline first-upcrossing (BCEK top-hat, ~20% off PS) | $n(M, z)$ vs PS |
| 2 | Grid survey | Vary $(N, L, N_\mathrm{real})$ | Convergence maps |
| 3 | + $f_\mathrm{NL}$ | $\Phi_\mathrm{NG} = \phi_G + f_\mathrm{NL}(\phi_G^2 - \langle\phi_G^2\rangle)$ | $R(M,z)$ vs LV/MVJ/Grossi |
| 4 | + $F(k) = $ tanh model | $\hat\phi_\mathrm{corr} = F(k)\widehat{\phi_G^2}$, IFFT, add to $\phi_G$ | $R(M,z)$ vs Baldi |
| 5 | + arbitrary $F(k)$ | Same as Phase 4 with general $F(k)$ | $R(M,z)$ for any local model |
| 5B | + pairing | $\Phi^\pm$ from $\pm\eta$, same $f_\mathrm{NL}(\phi_G^2-\langle\phi_G^2\rangle)$; average pair HMFs | VSF$(M)$, signal preservation check |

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
