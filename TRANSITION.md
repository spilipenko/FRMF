# Transition table: old → new names

Source of truth for the public-release renaming. Checked against the code on 2026-11-16.
Old names were internal exploration-stage labels; new names are the public API. The
letter-based "Method A/E2/P4/..." scheme is being dropped entirely.

## Entry points (functions)

| Old | New | Notes |
|---|---|---|
| `compute_frmf(N,L,z,c; shoreline=false)` | `compute_exceedance(N,L,z,c; ...)` | "Method A" (constant barrier) / "Method C" (any barrier) |
| `compute_frmf(N,L,z,c; shoreline=true, barrier=B)` | `compute_shoreline(N,L,z,c; barrier=B)` | "Methods B / D / E / E2" |
| `compute_pp(...)` — peak-patch, claims the **smoothing** radius | *(removed)* | "Methods P1–P4"; superseded by peak-radius |
| `compute_pr(...)` — peak-radius, claims each peak's maximal `Rmax` | `compute_pp(...)` | "Methods PR1–PR4" |
| `compute_pp_bm96(...)`, `shell_table`, `bin_catalog` | *(removed)* | refuted rewrite; see `PEAKPATCH_BM96_PLAN.md` |

The `shoreline` kwarg disappears (the two paths become two functions).

## Method letter names (in docs, comments, notebooks, scripts)

Each old letter is a *(engine, barrier)* pair; the new form is a descriptive sentence.

| Old letter | Barrier | New description |
|---|---|---|
| A | (none — fixed `δ_c`) | exceedance, constant barrier |
| B | `ConstantBarrier` | shoreline, constant barrier |
| C | `STBarrier` / `DiffusingBarrier` | exceedance, ST / diffusing barrier |
| D (D-ST) | `STBarrier` | shoreline, ST barrier |
| D-diff (D+D) | `DiffusingBarrier` | shoreline, diffusing barrier |
| E | `DeformationBarrier` | shoreline, Sandvik asphericity threshold |
| E2 | `ODETableBarrier` | shoreline, BM96 ODE-table threshold |
| P1–P4 | (peak-patch engine, retired) | *no new equivalent* |
| PR1–PR4 | `Constant` / `ESPTau` / `Deformation` / `ODETable` | `compute_pp` with that barrier |

## Barrier symbol API (removed)

| Old symbol | New object |
|---|---|
| `:constant` | `ConstantBarrier()` |
| `:ST` | `STBarrier()` |
| `(:diffusing, D_B)` | `DiffusingBarrier(D_B)` |
| `:deformation` | `DeformationBarrier()` |

(`ESPTauBarrier` and `ODETableBarrier` had no symbol; object-only, unchanged.)

## Trap to remember (P vs PR)

"Method P4" (old `compute_pp` = peak-patch claiming the smoothing radius) and
`compute_pp(ODETableBarrier())` (the **new** `compute_pp`, formerly "PR4" = peak-radius
claiming `Rmax`) are **different methods**. Only peak-radius survives under the name
`compute_pp`; the old peak-patch engine is deleted.

## Barrier classes (unchanged)

`ConstantBarrier`, `STBarrier`, `DiffusingBarrier`, `DeformationBarrier` (Sandvik),
`ESPTauBarrier`, `ODETableBarrier` (BM96 ODE table). Class names stay as-is; the two
elliptical-collapse barriers (`DeformationBarrier` vs `ODETableBarrier`) are disambiguated
in their docstrings.
