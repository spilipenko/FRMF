
This is a modified version of Peak-Patch method (Peak-Radius). It is 
aimed at reproducing BM96 idea that each peak gets not the smoothing 
radius, but the maximal radius at which it is above the barrier.

1. Initialize `Claimed[x] = False` for all $N^3$ cells.
2. Initialize `Rmax[x] = 0` and `crit_prev[x] = undefined` for all cells. `crit_prev` holds the barrier *margin* (step 4c) at the previous, larger smoothing radius, and is what makes the sub-grid interpolation possible.
3. Choose a decreasing sequence of smoothing radii $R_1 > R_2 > \cdots > R_{N_R}$ (log-spaced), as in Method B.
4. For each $R_i$ in decreasing order:
   a. Compute $\delta_{R_i}(\mathbf{x})$ (§5.4), and $\Psi_{ij}(\mathbf{x})$ (§3.4) if using P2, P3, or P4.
   b. Compute `IsPeak[x]` via the 26-neighbor test (§3.5) over the full field; restrict candidates to cells with `Claimed[x] = False`.
   c. **Barrier test** — compute barrier for all cells `[y]`:
      - **P1 — constant barrier** (matches the original Paranjape & Sheth 2012 ESP model): $\delta_{R_i}(\mathbf{x}) > \delta_c/D(z)$. No shape information needed — only $H_{ij}$ for peak-finding. This is the cleanest isolation of the "ensemble effect": same threshold as Method B, only the ensemble (peaks vs. all cells) differs.
      - **P2 — ESPτ barrier** (matches Castorina, Paranjape, Hahn & Sheth 2016): $\delta_{R_i}(\mathbf{x}) > [\delta_c + \tilde\beta\,\sigma_{0,T}(R_i)\,\tau(\mathbf{x})]/D(z)$, $\tilde\beta=\beta\sqrt{(1-\gamma^2)/5}$, $\beta=0.5$, $\tau(\mathbf{x})$ from §3.5. Needs only $\Psi_{ij}$'s trace-free quadratic invariant, not a full eigendecomposition.
      - **P3 — deformation-tensor barrier** (matches Method E): $\delta_{R_i}(\mathbf{x}) > \delta_\mathrm{ell}(\lambda_1,\lambda_2,\lambda_3)/D(z)$ (Sandvik polynomial or SMT eq. (3) root-find, both §3.4), eigenvalues of $\Psi_{ij}(\mathbf{x})$ evaluated only at candidate cells.
      - **P4 — ODE-table barrier** (matches Method E2): $\delta_{R_i}(\mathbf{x}) > \delta_c\,T\!\big(v(\mathbf{x})D(z)/\delta_c,\ w(\mathbf{x})D(z)/\delta_c\big)/D(z)$, using the precomputed $T(u,s)$ lookup table (§3.6) evaluated at the peak's $\Psi_{ij}$ eigenvalues $v=\lambda_2-\lambda_1$, $w=2\lambda_3-\lambda_2-\lambda_1$. The one-time ODE-table precompute cost (§3.6, §5.5 Method E2) is unchanged; the per-realization lookup cost drops relative to Method E2 since only peak candidates are queried, not every cell.
    Write the test in *margin* form, $g_i(\mathbf{y}) \equiv \delta_{R_i}(\mathbf{y}) - B_{R_i}(\mathbf{y})$, where $B$ is whichever right-hand side above applies; the cell clears the barrier when $g_i > 0$. Because $\delta_R$ at a peak rises monotonically as $R$ falls, each cell crosses $g=0$ exactly once, and the crossing is what we want to locate.

   **Sub-grid interpolation of $R_\mathrm{max}$.** Storing $R_\mathrm{max}[\mathbf{y}] = R_i$ at the first grid radius where $g_i>0$ *floors* the true crossing radius $R_*$ to the grid, so every patch comes out systematically too small. Since $M\propto R^3$ and both grids are log-uniform with $\mathrm{d}\ln M = 3\,\mathrm{d}\ln R$, one grid step is exactly one mass bin — at $n_R=30$ a mass factor of 1.47, which at the $z=5$ logarithmic slope $a\simeq2$ is a factor $\sim2$ in $n(M)$. The flooring bias is therefore a leading-order error, and it shrinks only as $1/n_R$.

   So instead, for each cell `[y]` with `Rmax[y] == 0` (not yet assigned):
   - If $g_i(\mathbf{y}) > 0$, the crossing lies between $R_i$ and the previous (larger) radius $R_{i-1}$, where $g_{i-1}\le 0$. Interpolate $g$ linearly in $\ln R$ and solve $g=0$:
     $$t = \frac{g_{i-1}}{g_{i-1}-g_i},\qquad \ln R_\mathrm{max}[\mathbf{y}] = \ln R_{i-1} + t\,(\ln R_i - \ln R_{i-1})$$
     with $g_{i-1}$ read from `crit_prev[y]`. Since $g_{i-1}\le0<g_i$ we have $t\in[0,1]$ and hence $R_i \le R_\mathrm{max}[\mathbf{y}] \le R_{i-1}$ — the assigned radius is never smaller than the floored value, and never larger than one grid step above it.
   - At the first (largest) radius $R_1$ there is no previous sample. A cell already above the barrier there has $R_* > R_1$, outside the grid; assign $R_\mathrm{max}[\mathbf{y}] = R_1$ and accept that the very largest patches remain floored.
   - Then set `crit_prev[y] = `$g_i(\mathbf{y})$ for the next step, for every cell.

   Note what is **not** interpolated: the ordering key of step 4e stays $\delta_{R_i}$ at the grid radius where the crossing was *detected*. The interpolated $\delta$ at $R_*$ is equal to the barrier by construction, so it carries no ordering information at all (for P1 it would be identical for every peak).
   d. Accept peak candidate `[x]` if `Rmax[x]>0`.
   e. Process accepted candidates at this scale in descending 
$\delta_{R_{max}}$ order (largest local density first, approximating Bond & Myers/SMT's "largest predicted mass first" global ordering within a scale bin). For each: mark `Claimed[x] = True` for only the currently **unclaimed** cells within Euclidean distance $R_\mathrm{max}[\mathbf{x}]$ (spherical exclusion, §3.5) — the peak's own maximal barrier-clearing radius, not the current filter scale. Do not extend the patch outward to compensate for cells already claimed by an earlier (equal-or-larger) peak — the true patch boundary between competing peaks is set by that competition, not by a fixed radius computed in isolation.
   f. Let $V = \frac43\pi R_\mathrm{max}[\mathbf{x}]^3/\Delta x^3$ be the nominal patch volume in cells, and $n_\mathrm{new}$ the number of cells newly marked in step d. If $n_\mathrm{new}/V < f_\mathrm{min}$ (discard-vs-reduce threshold, a tunable parameter — §12.5), discard the candidate: revert its cells to `Claimed = False` and do not record a halo. Otherwise record the **actual assigned mass** $M = \bar\rho_m\, n_\mathrm{new}\, \Delta x^3$ — not the nominal $\frac43\pi\bar\rho_m R_\mathrm{max}[\mathbf{x}]^3$, which would overstate the mass whenever overlap occurred.
5. Bin the recorded $(M, \mathbf{x}_\mathrm{peak})$ list into $n_P(M,z)$.