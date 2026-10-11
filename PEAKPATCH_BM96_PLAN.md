# Plan: a BM96-faithful peak-patch implementation

Status: **S1 built; gate NOT passed, cause identified** (2026-10-11). See S7. This file is the reference for the rewrite;
update it when a decision is made rather than letting the decision live only in a commit
message or a chat log.

Companion reading: `1996ApJS..103....1B.md` (Bond & Myers 1996) in the repo root.

---

## 1. Why

`compute_pp` claims a sphere of the **smoothing** radius at **every step of a fixed R grid**.
Two measured consequences:

- **Not converged in its own discretisation.** The f(nu) adjacent-redshift ratio for Method P1
  moves 0.727 -> 0.686 -> 0.465 as n_R goes 30 -> 59 -> 117, measured on exactly nested mass
  grids (`scripts/drift_mechanism_tests.jl`). Production uses n_R=30.
- **A redshift-dependent mass function.** f(nu) should be one curve at all z; instead it loses
  13-18% per redshift step, while the simulations lose 5-11% and SMT is flat
  (`scripts/gaussian_mf_audit.jl`). The shoreline method, which has no peak-patch exclusion,
  barely drifts (1.045/0.851/0.958 against 0.691/0.672/0.727), localising the defect.
  Claimed volume runs from 2% of the box at z=5 to 54% at z=0 (`scripts/claiming_analysis.jl`),
  so an artefact in the claiming is weighted ~30x more at z=0 and *cannot* help but produce a
  z-dependent n(M).

BM96 do something structurally different (S3.1, S3.2, S4, App. E): the filter hierarchy emits
**candidate points only**; each candidate's Lagrangian radius R_pk is **root-found on a single
near-unfiltered field**; exclusion runs **once afterwards**, mass-ordered. The filter grid
therefore sets candidate sampling density, not mass -- which is why they can say 25 filters
"could be halved and still get excellent results" (S4.1.1), and why dropping the threshold
from 1.686 to 0 leaves n(M) "indistinguishable" (their Fig. 13).

---

## 2. Architecture

**New module `src/PeakPatchBM.jl`, entry point `compute_pp_bm96`. `compute_pp` is NOT touched** --
every P1-P4 result in `results/` came from it, and running both on identical fields is the best
validation available.

**Output is a catalogue**, not bins: per halo `(x, y, z, R_pk, M_pk, Fbar, e_v, p_v)`. Binning
becomes a separate function. This also lifts the standing limitation that survey outputs cannot
be re-binned.

**The collapse criterion is pluggable from the start.** The project's goal has broadened from
"predict the mass function for NG models" to "investigate and compare collapse criteria", so the
criterion is an argument, not a branch: spherical, Sandvik, `t_e2_fit`, ESPtau, ... Stage 2 asks
it a single question per shell -- *has this region collapsed by z?* -- given `(Fbar, e_v, p_v)`.

| Stage | What | Parallelism | Cost |
|---|---|---|---|
| 0 | FFT F (minimal smoothing R_G = 0.49 a_L) + 3 displacement components s_i | FFT | 4 FFTs, **once** |
| 1 | per filter scale: smooth, 26-neighbour peaks above f_l, append with de-dup | FFT + parallel scan | n_filters FFTs |
| 2 | per candidate: march shells, accumulate Fbar and e_ij, bracket the crossing, interpolate in R^3 | **embarrassingly parallel** | <= 2x stage 1 |
| 3 | sort by descending M_pk; one exclusion pass, sum-of-radii test + binary reduction | serial over a *list* | needs spatial binning |

Stage 0 replaces `compute_psi_tensor!`'s six FFTs *per R step* (180 at n_R=30) with four in
total, and the 24 GiB Psi_ij scratch at N=1024 disappears. Stage 2 is parallel, replacing the
current serial claim loop.

Key cost property (App. E, Eqs. E1-E3): the radius search is **not** a bisection. Fbar(<R) is
built by a trapezoidal recurrence over stored per-shell means, so each cell is read **once**,
marching inward is free, and the crossing is interpolated in R^3 between bracketing shells with
**no refinement iterations**.

---

## 3. Open questions

Q1, Q2, Q6 and the sizing for Q7 all fall out of **one instrumented diagnostic run**: for a few
hundred candidates, sweep shells to R_max and store the full Fbar(<R) and e_ij(<R) profiles.

| # | Question | Why it matters | How to decide |
|---|---|---|---|
| Q1 | Seed radius for the R_pk search. App. E: "choose a radius at which to start", never says which. | Bad seed wastes cell reads; a seed past a crossing may find the wrong one. | From the profile dataset: seed at R ~ 2 R_G (their own relation), measure how often the march must go inward and the read-count penalty vs always marching outward from a_L. |
| Q2 | "Largest" collapsing radius (S3.1) vs **first** crossing (Eq. E3). | Different masses; "largest" forces a full sweep to R_max on every candidate, the one thing that could blow up the cost. | Count multi-crossing profiles and measure Delta(R_pk). If rare and small, take first-crossing and document. **Decide before S1 finishes -- it shapes the stage-2 interface.** |
| Q3 | Binary reduction: one pass (S3.2 "sum all pairwise reductions") or iterate (S4.1.3 "until overlaps are removed")? Original or already-reduced radii in pair tests? | Sets masses directly. | Both behind a flag; compare n(M) and check **mass conservation** (Sum M_pk vs rho L^3) -- a physical acceptance test, since BM96 motivate exclusion by mass non-conservation. |
| Q4 | Is binary reduction preceded by a half-exclusion pass? S4.1.3 and Fig. 9d say yes; the S3.2 recipe reads self-contained. | Changes which peaks survive. | Same flag mechanism; compare qualitatively against their Fig. 9d. |
| Q5 | Chain ordering for >2 overlapping peaks ("some sensible order", unspecified). | Unknown sensitivity. | Strict mass-descending-sequential vs simultaneous-pairwise. If n(M) moves >few %, the ambiguity must be documented, not hidden. |
| Q6 | Spline interpolation (Eq. E4, R_h = a_L, 27 points) for getting s_i onto the shell. | 27x per shell. Subdominant at large r (shells ~r^2, volume ~r^3) but comparable at the ~6-cell end where most halos live. | Compare spline vs direct shell averaging for e_ij on a test field: accuracy and cost. **Measure, do not assume.** |
| Q7 | De-duplication rule: "do not include peaks listed at a larger filter" -- same cell, or within a distance? | Sets candidate count. | Exact-cell vs within-one-cell. BM96's threshold test predicts n(M) should NOT care, so this doubles as a **method self-check**: sensitivity here means stage 2 or 3 is wrong. |
| Q8 | S3.1 appears to divide by D(z_pk) twice ("f_c = 1.686/D" then "Fbar = f_c/D with f_c = 1.686"). | Exactly the shape of the stray-D(z) bug just fixed in P2. | No experiment: step V.B is unambiguous (grow the field, keep f_c = 1.686). Adopt it and **pin it with a test**. |
| Q9 | Collapse criterion interface: BM96 bracket z_c(Fbar,e_v,p_v) >= z_pk; we have `t_e2_fit(u,s)`. | Shapes the stage-2 interface. | Reuse `t_e2_fit`, bracketing on Fbar against its threshold at fixed z -- equivalent for single-z calls and reuses validated code. Verify equivalence on an (u,s) grid. **Decide before S1 finishes.** |
| Q10 | Deliberate omissions: ultra-long-wavelength background modes (our box *is* the volume), Zel'dovich displacement, Eulerian merging ("not crucial", S4 VII.C). `f_min` has no BM96 analogue and disappears. | Scope. | Omit; documented here. |
| Q11 | Exclusion neighbour search: naive pairwise is 1e8-1e10 at 1e4-1e5 candidates. | Performance only. | Cell list keyed on max R_pk. |

---

## 4. Acceptance criteria

Test for the two things this exists to fix:

1. **n_R independence (headline).** n(M) stable as filter count varies 15 -> 30 -> 60. Currently
   moves tens of percent. BM96 claim 25 -> 13 changes nothing.
2. **f(nu) collapse.** Adjacent-redshift ratios -> 1.0 (currently 0.66-0.77).
3. **Mass conservation.** Sum M_pk <= rho L^3 and sensible.
4. **Against the simulations.** z = 0, 1.5, 3, 5 against the 8 Gaussian boxes already extracted
   (`results/comparison/gaussian_audit.h5`).

---

## 5. Staging, with gates

- **S1** -- stages 0+1+2, spherical criterion, **full** exclusion (keep the most massive of an
  overlapping set). Enough to test n_R independence and f(nu) collapse.
  **Gate: if those two do not improve here, stop and re-diagnose before writing binary reduction.**
- **S2** -- binary reduction + half-exclusion variants; settle Q3-Q5.
- **S3** -- spline interpolation if Q6 says it is needed.
- **S4** -- performance: thread/GPU stage 2, spatial binning for stage 3.
- **S5** -- re-run the method comparison (P1-P4, E2) against the simulations on the new engine.

---

## 6. Risks

- **This invalidates every P1-P4 number produced so far**, including the committed survey and
  comparison plots. That is the point, but it is a lot of recompute.
- **BM96 is genuinely under-specified** in Q3-Q5. The honest outcome is a *documented variant*,
  not "the" method; measuring sensitivity to each choice is what keeps that defensible.
- **It might not fix it.** The drift is *consistent* with claim-during-scan -- it tracks claimed
  volume and n_R -- but that is correlation, not proof. The S1 gate exists so we learn this
  after ~a week rather than a month.


---

## 7. S1 result: gate not passed, and the cause is full exclusion

Built: shell geometry, the Eq. (E1)-(E3) radius search, stage-1 candidates with de-dup, full
exclusion, catalogue output + `bin_catalog`. `src/PeakPatchBM.jl`, `compute_pp_bm96`.
Gate script `scripts/bm96_gate.jl`, data `results/comparison/bm96_gate.h5`.

**Validated in parts.** The shell table reproduces the sphere volume to 0.5% (4169 cells within
r=10 vs 4189) and BM96's per-shell counts (1, 6, 12, 8, 6, 24). The radius search recovers the
analytic R_pk for a spherical top-hat -- Fbar(<R) = A(R0/R)^3 so R_pk = R0 (A/f_c)^(1/3) -- to
0.2-0.7%, which is lattice discreteness.

**Geometry.** The first attempt used N=256/L=50, where only ONE redshift pair has a nu overlap.
The limiting factor is halo counts at the massive end, i.e. **volume**, not the sigma dynamic
range (which is 5.2 even in that small box, against the 2.02 the z=1.5/0 pair needs). N=512/L=100
gives all three pairs, at the same overlaps as the Gaussian audit.

**The gate, at matched geometry and matched collapse criterion** (6 realizations, 20 filters;
`compute_pp` P1 uses ConstantBarrier = spherical, the same criterion S1 uses -- the audit's
0.786/0.808/0.837 are P4 and are NOT a fair reference):

| pair | nu overlap | BM96 S1 | compute_pp P1 |
|---|---|---|---|
| z=5.00 / z=3.00 | 2.61-3.20 | **0.694** | 0.812 |
| z=3.00 / z=1.50 | 1.75-2.49 | **0.743** | 0.852 |
| z=1.50 / z=0.00 | 1.11-1.55 | **0.688** | 0.843 |

S1 is **consistently worse**, by 0.12-0.16 on every pair. Restoring the two-stage structure did
not fix the drift.

**Cause found: full exclusion has its own, stronger redshift dependence.** Its rejection rate
is not a constant:

| z | candidates | collapsed | kept | rejected |
|---|---|---|---|---|
| 4.999 | 17305 | 17282 | 8194 | **52.6%** |
| 3.000 | 97600 | 97513 | 26181 | 73.2% |
| 1.499 | 228854 | 228657 | 33623 | 85.3% |
| 0.000 | 370898 | 370694 | 25263 | **93.2%** |

Candidate density grows steeply towards low z, so the fraction removed by a binary keep-or-kill
rule grows with it -- 53% to 93%. That is a *larger* z-dependent effect than compute_pp's
claiming (2% to 54% of volume). So S1 did not remove the old artefact; it substituted a worse one.

**This is reading 1 of the three, and it was predictable from the paper.** BM96 do not use full
exclusion: S4.1.3 and their Fig. 9d show it giving a lower mass function than the binary
reduction they adopt as standard, which *shrinks* overlapping masses by a plane partition
instead of discarding whole peaks. S1 deliberately implemented the crudest variant to get a
cheap gate; the gate did its job by showing the variant matters more than expected.

**Consequence for the plan: S2 is now the test of the hypothesis, not a refinement.** The
original diagnosis -- that claiming during the filter scan is the defect -- is neither confirmed
nor refuted by S1, because S1 replaced one z-dependent volume-removal rule with another. Only
binary reduction, which removes mass continuously rather than in whole-peak units, can separate
them.

Secondary issue to fix alongside S2: radii below one cell appear in the catalogue (R_pk = 0.17
cells), i.e. marginal candidates whose Fbar falls through f_c inside the first shell. The
candidate threshold is applied to the *filtered* field while the radius search runs on the
*minimally smoothed* one, so a peak can qualify at one scale and fail immediately. BM96's filter
range is 2-8 h-1 Mpc and never reaches 3 cells.
