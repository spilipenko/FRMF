
This is a modified version of Peak-Patch method (Peak-Radius). It is 
aimed at reproducing BM96 idea that each peak gets not the smoothing 
radius, but the maximal radius at which it is above the barrier.

1. Initialize `Claimed[x] = False` for all $N^3$ cells.
2. Initialize `Rmax[x] = 0` for all cells.
3. Choose a decreasing sequence of smoothing radii $R_1 > R_2 > \cdots > R_{N_R}$ (log-spaced), as in Method B.
4. For each $R_i$ in decreasing order:
   a. Compute $\delta_{R_i}(\mathbf{x})$ (§5.4), and $\Psi_{ij}(\mathbf{x})$ (§3.4) if using P2, P3, or P4.
   b. Compute `IsPeak[x]` via the 26-neighbor test (§3.5) over the full field; restrict candidates to cells with `Claimed[x] = False`.
   c. **Barrier test** — compute barrier for all cells `[y]`:
      - **P1 — constant barrier** (matches the original Paranjape & Sheth 2012 ESP model): $\delta_{R_i}(\mathbf{x}) > \delta_c/D(z)$. No shape information needed — only $H_{ij}$ for peak-finding. This is the cleanest isolation of the "ensemble effect": same threshold as Method B, only the ensemble (peaks vs. all cells) differs.
      - **P2 — ESPτ barrier** (matches Castorina, Paranjape, Hahn & Sheth 2016): $\delta_{R_i}(\mathbf{x}) > [\delta_c + \tilde\beta\,\sigma_{0,T}(R_i)\,\tau(\mathbf{x})]/D(z)$, $\tilde\beta=\beta\sqrt{(1-\gamma^2)/5}$, $\beta=0.5$, $\tau(\mathbf{x})$ from §3.5. Needs only $\Psi_{ij}$'s trace-free quadratic invariant, not a full eigendecomposition.
      - **P3 — deformation-tensor barrier** (matches Method E): $\delta_{R_i}(\mathbf{x}) > \delta_\mathrm{ell}(\lambda_1,\lambda_2,\lambda_3)/D(z)$ (Sandvik polynomial or SMT eq. (3) root-find, both §3.4), eigenvalues of $\Psi_{ij}(\mathbf{x})$ evaluated only at candidate cells.
      - **P4 — ODE-table barrier** (matches Method E2): $\delta_{R_i}(\mathbf{x}) > \delta_c\,T\!\big(v(\mathbf{x})D(z)/\delta_c,\ w(\mathbf{x})D(z)/\delta_c\big)/D(z)$, using the precomputed $T(u,s)$ lookup table (§3.6) evaluated at the peak's $\Psi_{ij}$ eigenvalues $v=\lambda_2-\lambda_1$, $w=2\lambda_3-\lambda_2-\lambda_1$. The one-time ODE-table precompute cost (§3.6, §5.5 Method E2) is unchanged; the per-realization lookup cost drops relative to Method E2 since only peak candidates are queried, not every cell.
    If a cell `[y]` passes a barrier and for it `Rmax[y]<R_i`, set `Rmax[y]=R_i`
   d. Accept peak candidate `[x]` if `Rmax[x]>0`.
   e. Process accepted candidates at this scale in descending 
$\delta_{R_{max}}$ order (largest local density first, approximating Bond & Myers/SMT's "largest predicted mass first" global ordering within a scale bin). For each: mark `Claimed[x] = True` for only the currently **unclaimed** cells within Euclidean distance $R_\mathrm{max}[\mathbf{x}]$ (spherical exclusion, §3.5) — the peak's own maximal barrier-clearing radius, not the current filter scale. Do not extend the patch outward to compensate for cells already claimed by an earlier (equal-or-larger) peak — the true patch boundary between competing peaks is set by that competition, not by a fixed radius computed in isolation.
   f. Let $V = \frac43\pi R_\mathrm{max}[\mathbf{x}]^3/\Delta x^3$ be the nominal patch volume in cells, and $n_\mathrm{new}$ the number of cells newly marked in step d. If $n_\mathrm{new}/V < f_\mathrm{min}$ (discard-vs-reduce threshold, a tunable parameter — §12.5), discard the candidate: revert its cells to `Claimed = False` and do not record a halo. Otherwise record the **actual assigned mass** $M = \bar\rho_m\, n_\mathrm{new}\, \Delta x^3$ — not the nominal $\frac43\pi\bar\rho_m R_\mathrm{max}[\mathbf{x}]^3$, which would overstate the mass whenever overlap occurred.
5. Bin the recorded $(M, \mathbf{x}_\mathrm{peak})$ list into $n_P(M,z)$.