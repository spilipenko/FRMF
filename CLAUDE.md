# CLAUDE.md — FRMF Project

## Behavioral Guidelines

Behavioral guidelines to reduce common LLM coding mistakes.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

### 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them — don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it — don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: every changed line should trace directly to the user's request.

### 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

## Project: FRMF — Field Realization of Mass Function

**Goal (broadened 2026-10-10).** FRMF began as a tool to predict the halo mass function for
non-Gaussian models. It is now equally a tool to **investigate and compare collapse criteria**
— spherical, Sandvik, BM96 ODE-table, ESPτ, and whatever comes next — against simulations and
against each other. There is close to enough material for a paper on that comparison. Two
consequences for how to work here: new code should treat the collapse criterion as a pluggable
argument rather than a branch, and a result is not finished until it is comparable *across*
criteria, not just accurate for one.

Physics and mathematics specification: `FRMF_project.md`.
Peak-patch rewrite plan and its open questions: `PEAKPATCH_BM96_PLAN.md`.  
Run tests: `julia --project=. test/runtests.jl`  
Always run with `--project=.` from the repo root.

### Public-Release Cleanup Plan (active on branch `cleanup-public`)

`master` is tagged `pre-cleanup` (the stabilized pre-refactor state). Old-vs-new output is
checked by running the test suite and a dump-and-diff script against `pre-cleanup` in a
`git worktree` (`../FRMF-old`). One commit per step, in this order:

1. **Rename the three entry points** (behavior-preserving; `TRANSITION.md` is the old→new map):
   `compute_frmf(shoreline=false)` → `compute_exceedance`, `compute_frmf(shoreline=true)` →
   `compute_shoreline`, `compute_pr` → `compute_pp`. Remove old `compute_pp` (peak-patch),
   `compute_pp_bm96`, and the `shoreline` kwarg. All three take `barrier::AbstractBarrier`
   only (drop the `:constant`/`:ST`/`(:diffusing,D_B)`/`:deformation` symbol API).
   `compute_exceedance` gains full barrier support (FRMF_project §5.5 "Method C", ×2).
   Verify: test suite passes and matches `pre-cleanup` output for the same parameters.
2. **Remove stale code/artifacts**: `src/PeakPatchBM.jl`, `src/.ipynb_checkpoints/`, retired
   notebooks, `FRMF_project_old.md`. Decide whether to keep or drop `PEAKPATCH_BM96_PLAN.md`.
3. **Write clean usage notebooks** on the new API (replace the phase/exploration notebooks).
4. **Rewrite `FRMF_project.md`** as an AI-rebuildable spec + full algorithm documentation;
   reconcile it against the current code and list every divergence (forgotten nuances).
5. **Purge letter-based method names** ("Method A/E2/P4/...") from code, comments, notebooks,
   and docs, using `TRANSITION.md` (which must be double-checked before steps 3-5).

### Code Structure

```
FRMF/
├── README.md                    # GitHub README: install, usage, examples
├── Project.toml                 # dependencies: FFTW, QuadGK, SpecialFunctions,
│                                #   PythonPlot, IJulia, Statistics, Random, ProgressMeter,
│                                #   LoopVectorization, HDF5
├── Manifest.toml
├── src/
│   ├── FRMF.jl                  # top-level module; includes and re-exports all submodules
│   ├── Cosmology.jl             # CosmologyParams struct, planck2015(), rho_bar_m, hubble_E
│   ├── PowerSpectrum.jl         # transfer_function, tophat_window, power_spectrum,
│   │                            #   sigma_R, sigma_R_box, normalize_amplitude, sigma_R_deriv_lnM,
│   │                            #   poisson_kernel
│   ├── GrowthFactor.jl          # growth_factor (Heath integral), delta_c
│   ├── EllipsoidalCollapse.jl   # BM96 ellipsoidal-collapse ODE, T(u,s) table build/save/load,
│   │                            #   t_e2_fit closed-form fit; see EllipsoidalCollapse section below
│   ├── PressSchechter.jl        # ps_hmf, ps_exceedance,
│   │                            #   ps_hmf_box, ps_exceedance_box (box-limited σ variants),
│   │                            #   smt_hmf (Sheth-Mo-Tormen, q=0.707 p=0.3 A≈0.3222)
│   ├── GridField.jl             # make_k_grid/make_k_grids, generate_field (rfft), smooth_field,
│   │                            #   exceedance_fraction, generate_ng_field, measure_skewness,
│   │                            #   measure_rms, shore_update!, shore_update_barrier!, st_barrier,
│   │                            #   apply_tophat_window!, symmetric3x3_eigenvalues, compute_delta_ell!,
│   │                            #   compute_delta_ell_e2!, compute_psi_tensor!, compute_esptau_threshold!
│   │                            #   GPU AbstractArray dispatch via _tophat_w32
│   ├── Barrier.jl               # AbstractBarrier + 6 concrete types; see Barrier section below
│   ├── MassFunction.jl          # mass_from_R, R_from_mass, compute_frmf,
│   │                            #   save_frmf_result, load_frmf_result (HDF5)
│   ├── PeakPatch.jl             # compute_pp (Method P1-P4), is_local_max26, bin_halo_catalog
│   ├── NonGaussian.jl           # skewness_integral_I, reduced_skewness_s3, s3_deriv_dlnsig,
│   │                            #   ratio_lv, ratio_mvj, ratio_grossi; make_fnl_* constructors
│   └── ICs.jl                   # ng_whitenoise, write_ginnungagap_wn; see ICs section below
├── notebooks/
│   ├── phase1-gaussian-mf-single.ipynb   # Phase 1 analysis: FRMF vs PS, N=128, L=60 h⁻¹Mpc
│   ├── phase2-convergence.ipynb          # Phase 2 convergence study
│   ├── phase3-skewness.ipynb             # Phase 3 skewness: measured S3 vs Biagetti fit, paired noise floor
│   ├── phase3-non-gaussian-mf.ipynb      # Phase 3 HMF: FRMF n_NG/n_G vs LV/MVJ/Grossi, fNL=±100
│   ├── phase3-multiz-plots.ipynb         # Plots from multi-z run; loads results/multiz.jls
│   ├── phase4-running-fnl.ipynb          # Phase 4: Baldi tanh model S3 and HMF ratio
│   ├── phase5-running-fnl.ipynb          # Phase 5: step/powerlaw/Gaussian F(k) models
│   ├── phase6-shoreline-convergence.ipynb # Phase 6: Method B vs PS, n_R convergence (N=512)
│   ├── phaseP1-peak-patch.ipynb          # Method P1 (peak-patch, constant barrier) vs PS/SMT
│   ├── validate_bm96_ode.ipynb           # BM96 ODE vs SMT eq.(3)/Sandvik: diff maps, cross-sections,
│   │                                     #   EdS vs Planck2015 (Sec 12.6/12.7)
│   ├── bm96_table_convention_comparison.ipynb # Focused BM96 ODE vs closed forms in the table's own
│   │                                     #   (u,s) convention; the authoritative Sandvik/t_e2_fit accuracy metric
│   ├── Compare_Stahl24.ipynb             # Comparison with Stahl et al. 2404.03244 simulations
│   ├── Compare_Simulations.ipynb         # FRMF vs Rockstar sim catalogs: Stahl/Baldi, all shoreline barriers
│   ├── Compare_Simulations_PP.ipynb      # FRMF vs Rockstar sim catalogs: Method P1-P4 peak-patch barriers
│   └── FRMF_vs_others.ipynb              # Method P4 (the default method, see Phases table) vs simulation
│                                         #   and analytical LV/MVJ/Grossi, 3 PNG models, z~1.45 and z=0
│                                         #   (Stahl from sim_mf.h5 snap 8/12, Baldi from sim_mf2.h5 snap 4/8)
├── scripts/                              # Non-interactive runners for remote/HPC use
│   ├── run_multiz.jl                     # Multi-z FRMF run; saves results via Serialization
│   ├── benchmark.jl                      # Timing benchmark for N=256..2048
│   ├── benchmark_pipeline.jl             # Per-step pipeline breakdown for a single realization
│   ├── benchmark_pp_gpu.jl               # CPU vs GPU wall-time benchmark for compute_pp (Method P1/P2/P3);
│   │                                     #   verifies GPU path reproduces CPU catalog exactly before timing
│   ├── benchmark_deformation_reduction.jl # Isolates six-FFT tensor vs eigenvalue+polynomial reduction cost,
│   │                                     #   CPU vs GPU, for DeformationBarrier/ODETableBarrier (Sec below)
│   ├── make_ics.jl                       # Ginnungagap white-noise ICs: Stahl et al. and Baldi et al. setups
│   │                                     #   tabulated P(k) by default since 2026-10-15;
│   │                                     #   FRMF_IC_PK=bbks reproduces the historical ICs
│   ├── build_collapse_table.jl           # One-time T(u,s) table precompute (Sec 3.6/5.5 Method E2)
│   ├── validate_bm96_ode.jl              # Sec 12.6 BM96 ODE solver validation report
│   ├── compare_e_e2_p3_p4.jl             # Gaussian-IC sanity check: E vs E2 (compute_frmf) and
│   │                                     #   P3 vs P4 (compute_pp), N=512/L=200/z=0, GPU
│   ├── sim_compare_e2.jl                 # (superseded by rebuild_frmf_full.jl) originally extended
│   │                                     #   frmf_{stahl,baldi}_full.h5 with the E2 groups only, GPU
│   ├── sim_compare_p3_p4.jl              # (superseded by rebuild_pp_full.jl) originally extended
│   │                                     #   pp_{stahl,baldi}_full.h5 with the P3/P4 groups only, GPU
│   ├── rebuild_frmf_full.jl              # Full rebuild of frmf_{stahl,baldi}_full.h5, all 7 barrier
│   │                                     #   groups, GPU throughout (2026-08-24 redshift-dependence fix)
│   ├── rebuild_pp_full.jl                # Full rebuild of pp_{stahl,baldi}_full.h5, all 4 P1-P4 groups,
│   │                                     #   GPU throughout (2026-08-24 redshift-dependence fix)
│   ├── check_p2_z145.jl                  # One-off diagnostic: P2 vs simulation at z=1.45, used to confirm
│   │                                     #   the redshift-dependence fix before the full rebuild
│   ├── frmf_vs_others_precompute.jl      # Precompute for FRMF_vs_others.ipynb: Method P4, 3 paired
│   │                                     #   realizations, 3 PNG models, z~1.45 and z=0, GPU
│   ├── make_ics_baldi_extra.jl           # Extra Baldi white-noise ICs: 4 unpaired seeds s2-s5
│   ├── make_ics_baldi_tab.jl             # Baldi RE-RUN ICs: tabulated P(k), N=768, L=100, seeds 1-4,
│   │                                     #   unpaired, 3 variants (see "Tabulated Power Spectrum")
│   ├── job_baldi_nonlocal.jl             # One (amplitude, realization) unit of the Baldi non-local
│   │                                     #   survey over all redshifts; --status / --collect modes
│   ├── run_job_baldi_nonlocal.sh         # Driver for that survey; re-run to resume after a reboot
│   └── test_p4_scaling.jl                # Commissioning benchmark: P4 at a given N, GPU or CPU
├── results/                              # Output files from scripts (tracked in git, except
│                                         #   results/simulations/ -- 10GB+ Rockstar catalogs, gitignored);
│                                         #   collapse_table.h5 is the production T(u,s) table (Method E2);
│                                         #   Planck_z99.dat is the tabulated P(k) the simulations use
└── test/
    └── runtests.jl              # unit tests covering all submodules
```

### Scripts

Scripts in `scripts/` are designed to run non-interactively on remote machines:

```
julia --project=. scripts/run_multiz.jl [output.jls]
JULIA_NUM_THREADS=4 julia --project=. scripts/benchmark.jl
FFTW_NUM_THREADS=4 julia --project=. scripts/benchmark_pipeline.jl
JULIA_NUM_THREADS=8 julia --project=. scripts/make_ics.jl [output_dir]
```

Two hard rules for all scripts:
- **ASCII only**: no UTF-8 box-drawing, arrows, superscripts, or special symbols — the remote terminal writes stdout to a log file and corrupts non-ASCII bytes.
- **No progress bars**: `show_progress=false` (the default); `ProgressMeter` bars produce ANSI escape sequences that clutter log files.

### Module Responsibilities

| Module | Key exports | Notes |
|---|---|---|
| `Cosmology` | `CosmologyParams`, `planck2015`, `rho_bar_m`, `hubble_E`, `with_pk_table`, `AbstractPkTable` | Planck 2015 defaults; immutable struct. `CosmologyParams` carries an optional `pk_table` (default `nothing` = analytic BBKS); `with_pk_table(cosmo, tb)` returns a copy with a tabulated P(k) attached. The 6-argument positional constructor still works everywhere. `AbstractPkTable` is declared here (not in `PowerSpectrum`) only because the include order puts Cosmology first |
| `PowerSpectrum` | `sigma_R`, `sigma_R_box`, `normalize_amplitude`, `poisson_kernel`, `PkTable`, `load_pk_table`, `save_pk_table` | All integrals in log-k via QuadGK; `poisson_kernel` M(k) = 2k²T(k)×3000²/(3Ω_m). Everything funnels through `power_spectrum_unnorm`, so attaching a `PkTable` switches σ_R, `normalize_amplitude`, field generation and `poisson_kernel` together — see "Tabulated Power Spectrum" below |
| `GrowthFactor` | `growth_factor`, `delta_c` | Heath (1977) integral; D(z=0)=1 |
| `EllipsoidalCollapse` | `ellipsoid_freeze_abar`, `shape_delta_coll`, `bisect_delta_coll`, `build_collapse_table`, `save_collapse_table`/`load_collapse_table`, `t_e2_fit`, `eds_cosmology`, `smt_delta_cc`, `sandvik_delta_cc` | BM96 (1996) ellipsoidal-collapse ODE (7-state, OrdinaryDiffEq.jl `Tsit5`, per-axis `VectorContinuousCallback` freeze-out at `a_i=f_r*abar`) for Method E2/P4's `T(u,s)` collapse-threshold table (FRMF_project.md §3.6). `ellipsoid_freeze_abar` is the low-level integrator (`Fpk0` = actual trace at `z_start`, not extrapolated); `table_trial_collapsed`/`bisect_delta_coll` build the table (trace extrapolated to today, shape drifts during bisection); `shape_delta_coll` holds shape fixed instead (extrapolated-trace bisection at fixed `(e_v,p_v)`, directly comparable to `smt_delta_cc`/`sandvik_delta_cc`) — used for §12.6/§12.7 validation, not the table itself. **`t_e2_fit(u,s)`**: 9-parameter closed-form fit to the production table (Levenberg-Marquardt; worst-case 3.3% error over `u∈[0,4],s∈[0,8]`) — this is what `Barrier.ODETableBarrier` actually evaluates per cell, not a runtime table lookup. `results/collapse_table.h5` is the production 100×200 table (built via `scripts/build_collapse_table.jl`); `save_collapse_table`/`load_collapse_table` round-trip it to/from HDF5 if a different resolution is needed. **Do not** grow `Fpk0` directly at `z_start` to probe large ellipticities — breaks the Zel'dovich linear-IC formula; always extrapolate a small `z_start` trace through the growth factor instead (see `shape_delta_coll`'s docstring). |
| `PressSchechter` | `ps_hmf`, `ps_exceedance`, `ps_hmf_box`, `ps_exceedance_box`, `smt_hmf` | `_box` variants use σ integrated over [k_min, k_Nyq]. `smt_hmf(M,z,A,cosmo; q,p,A_smt)`: Sheth-Mo-Tormen (2001) MF; q=0.707, p=0.3, A≈0.3222; reduces to PS when q=1,p=0,A=0.5 |
| `GridField` | `generate_field`, `smooth_field`, `exceedance_fraction`, `generate_ng_field`, `generate_fk_field`, `measure_skewness`, `measure_rms`, `shore_update!`, `shore_update_barrier!`, `st_barrier`, `make_k_grids`, `apply_tophat_window!`, `symmetric3x3_eigenvalues`, `compute_delta_ell!`, `compute_delta_ell_e2!`, `compute_psi_tensor!`, `compute_esptau_threshold!` | Uses `rfft`/`irfft` throughout; normalization factor N^{3/2}/L^{3/2} applied after IFFT. `generate_ng_field`: constant f_NL. `generate_fk_field(N,L,A,cosmo,F)`: scale-dependent F(k). Both accept `anti::Bool=false`. **GPU dispatch**: `smooth_field_into!`, `exceedance_fraction`, `measure_skewness`, `measure_rms` have `AbstractArray` overloads. `make_k_grids` returns kx/ky/kz component grids for Method E/E2/P2/P3/P4. `apply_tophat_window!` refills work_hat without irfft (used by `DeformationBarrier`/`ODETableBarrier`/`ESPTauBarrier`). `symmetric3x3_eigenvalues`: inline Cardano solver (Float64, no allocs). `compute_psi_tensor!`: shared six-FFT Ψ_ij(x) computation for Method E/E2/P2/P3/P4. `compute_delta_ell!(...; factor=1.0)`: Sandvik asphericity formula per cell, δ_c = 1.686*`factor`; `Threads.@threads`-parallelized (was the dominant single-threaded cost of `DeformationBarrier` — ~85% of per-R-step wall time at N=512 before threading; ~5x faster with 8 threads). `compute_delta_ell_e2!(...; factor=1.0)`: same structure, but the per-cell reduction calls `EllipsoidalCollapse.t_e2_fit(u,s)` instead of the Sandvik polynomial (Method E2/P4; see `EllipsoidalCollapse` row — Sec 12.7 found this more accurate than Sandvik, mean ~0.3% vs ~2% error against the production table in the core, typical-peak region). `compute_esptau_threshold!`: Method P2's trace-free shear invariant. |
| `Barrier` | `AbstractBarrier`, `ConstantBarrier`, `STBarrier`, `DiffusingBarrier`, `DeformationBarrier`, `ESPTauBarrier`, `ODETableBarrier`; `setup!`, `reset!`, `compute_step!`, `barrier_name` | Barrier strategy pattern; see Barrier section below. Each subtype owns its scratch arrays. `setup!(b,N,L,sigma_arr)` allocates once per `compute_frmf`/`compute_pp` call. `reset!(b,r,seed)` resets mutable state per realization. `compute_step!` returns `Float32` (scalar, for Constant/ST) or `Array{Float32,3}` (per-cell, for Diffusing/Deformation/ESPTau/Deformation/ODETable). Legacy symbol API (`:constant`, `:ST`, `(:diffusing,D_B)`, `:deformation`) still works via `_resolve_barrier` (uses `factor=1.0` for `:deformation`); `ESPTauBarrier`/`ODETableBarrier` are object-API only (no legacy symbol). `DeformationBarrier(factor=1.0)`: rescales the Sandvik threshold to `1.686*factor`; forwarded to `compute_delta_ell!` every step. `ODETableBarrier(factor=1.0)`: same structure (shares `compute_psi_tensor!` with `DeformationBarrier`), but forwards to `compute_delta_ell_e2!` (the `t_e2_fit` closed form) instead — Method E2, and via `compute_pp` Method P4. `barrier_name` includes the factor, e.g. `"deformation(factor=0.84)"`, `"odetable(factor=0.84)"`. |
| `MassFunction` | `compute_frmf`, `save_frmf_result`, `load_frmf_result` | `compute_frmf` returns NamedTuple with R, M, f, n, **n_std**, sigma_M, sigma_M_box, sigma_M_measured, s3_mean, s3_std, nu, A, dc, k_min, k_nyq. `n_std` is sample std of n across realizations; divide by √Nreal for error on mean. Accepts `generator`, `paired`, `fftw_threads`, `to_device`, `shoreline`, `barrier`. **Barrier kwarg**: accepts `AbstractBarrier` objects (preferred) or legacy symbols. `_shore_loop` dispatches to `compute_step!` — adding new barriers requires no changes here. **TODO**: decide whether `barrier` should apply to `shoreline=false` (Method A/C); currently ignored. `save_frmf_result(dest, result)`/`load_frmf_result(src)`: round-trip the full NamedTuple to/from HDF5 (`dest`/`src` is a file path, or an open `HDF5.File`/`HDF5.Group` — e.g. `create_group(file, "barrier/variant")` — to store several results in one file). Scalar fields (`A`, `k_min`, `k_nyq`) become HDF5 attributes; everything else is a dataset. |
| `NonGaussian` | `skewness_integral_I`, `reduced_skewness_s3`, `s3_deriv_dlnsig`, `ratio_lv`, `ratio_mvj`, `ratio_grossi`; `make_fnl_tanh`, `make_fnl_step`, `make_fnl_powerlaw`, `make_fnl_gaussian`; `skewness_integrals_running`, `reduced_skewness_s3_running`, `s3_deriv_dlnsig_running`, `ratio_lv_running`, `ratio_mvj_running`, `ratio_grossi_running` | Constant-fNL functions (Phase 3) and running-F(k) variants (Phase 4/5). `make_fnl_tanh(fnl_max, fnl0, cosmo)` returns a closure for the Baldi tanh model. `make_fnl_step/powerlaw/gaussian` are Phase 5 F(k) constructors. Running integrals: `2(I_A+2*I_B)/σ^4`; agree with constant-fNL result to ~5% on a finite k-grid. |
| `ICs` | `ng_whitenoise`, `write_ginnungagap_wn` | PNG initial condition generation for N-body codes; see ICs section below. |

### Key Physics Conventions

- **Units**: distances in h⁻¹ Mpc, masses in h⁻¹ M⊙. `rho_bar_m = 2.775e11 × Ω_m` in h²M⊙/Mpc³ = (h⁻¹M⊙)/(h⁻¹Mpc)³.
- **Power spectrum**: BBKS transfer function; normalized so σ(R=8 h⁻¹Mpc) = σ₈ = 0.834 via continuous k-integral.
- **FFT**: `rfft`/`irfft` (real FFT, half memory). Field normalization N^{3/2}/L^{3/2} ensures Var[δ_R] = σ_R² in the continuum limit.
- **Mass function**: `n(M,z) = −2 ρ̄_m/M × ∂f/∂lnM`. Factor of 2 is the Press-Schechter cloud-in-cloud correction (same factor as √(2/π) in the analytical formula), ensuring ∫ n(M) M/ρ̄_m dlnM = 1.
- **Collapse threshold**: EdS value Δ_c = 1.686; δ_c(z) = Δ_c/D(z).

### Finite-Box Effects (important for comparisons)

The FRMF field contains only modes in [k_min = 2π/L, k_Nyq = πN/L]. Comparing FRMF against analytical PS therefore involves two biases:
1. **IR (finite-box)**: missing modes k < k_min underestimate σ_R for large R. `ps_hmf_box`/`ps_exceedance_box` (which integrate σ only over [k_min, k_Nyq]) approximate this correction for analytical comparisons.
2. **Sample variance**: at high masses, only a few modes fall inside W(kR), so a single realization is not ergodic. Multiple realizations (Phase 2) are required.

**Important**: `ps_hmf_box` is **not** the correct Gaussian reference when comparing with `compute_frmf` results. The Pen (1997) density field construction (rfft pipeline with top-hat smoothing) already incorporates the finite-box convolution implicitly, so `ps_hmf_box` double-counts that effect. Use a Gaussian `compute_frmf` run instead (see below).

### Non-Gaussian Field Generation (Phase 3)

The local f_NL pipeline in `generate_ng_field`:
1. Generate φ_G with spectrum P_Φ(k) = P(k)/M(k)² (gravitational potential field)
2. Apply quadratic correction in real space: Φ_NG = φ_G + f_NL(φ_G² − ⟨φ_G²⟩)
3. Convert to density via Poisson kernel: δ̂_NG(k) = M(k) × FFT[Φ_NG](k) / norm

`generate_ng_field` returns the same signature as `generate_field`; f_NL=0 is algebraically
identical to the Gaussian pipeline (verified to Float32 precision). Aliasing from φ_G² is
O(0.1%) for |f_NL| ≤ 100. Set `zero_pad=true` to zero-pad φ̂_G to (2N)³ before squaring
(suppresses aliasing, costs 8× memory and ~8× compute for the NG step).

The reduced skewness S₃(R) = ⟨δ³⟩/⟨δ²⟩² is measured per-realization by `measure_skewness`
and accumulated in `compute_frmf` → fields `s3_mean` and `s3_std` (sample std, Bessel-corrected;
zero for Nreal=1). The noise in S₃ scales as ~√(15/N_eff)/σ_R where N_eff ≈ (L/R)³,
so S₃ becomes unreliable at large R (few independent patches).

Reference: Biagetti et al. 2022 empirical fit: S₃(M,z) ≈ 1.8×10⁻⁴ f_NL / (σ_M^0.838 D^0.162).

### Comparing n_NG / n_G with FRMF

**Always use a matched Gaussian `compute_frmf` run as the denominator**, not `ps_hmf_box`:

```julia
r_gauss = compute_frmf(N, L, z, cosmo; Nreal=Nreal, paired=paired, seed=seed)
r_ng    = compute_frmf(N, L, z, cosmo; Nreal=Nreal, paired=paired, seed=seed, generator=gen_ng)
ratio   = r_ng.n ./ r_gauss.n
```

**Why**: the NG and Gaussian runs share the same random seeds, so large-scale mode fluctuations are correlated. In the ratio these fluctuations cancel almost exactly, dramatically reducing sample variance. This gives high-precision n_NG/n_G even when `paired=false`. Using `ps_hmf_box` as the denominator instead misses this cancellation and double-counts finite-box effects.

The analytical ratio functions (`ratio_lv`, `ratio_mvj`, `ratio_grossi`) are the correct comparison for n_ng.n / r_gauss.n.

### Analytical HMF Ratio Formulas (§10)

`NonGaussian.jl` provides three analytical predictions for n_NG/n_G:
- `ratio_lv`: LoVerde et al. (2008) Edgeworth expansion; valid for |S₃|σ ≲ 0.1.
- `ratio_mvj`: MVJ saddle-point (Baldi et al. 2024 Eq. 4.1); preferred for large negative f_NL. Returns NaN when 1 - Δ_c S₃/3 ≤ 0.
- `ratio_grossi`: Grossi et al. (2007) all-orders integral; preferred for large positive f_NL.

All three take `(M, z, fNL, A, cosmo)` and accept `q` (fudge factor), `Nk`, `Nmu` kwargs. All return 1.0 at fNL=0 (Gaussian limit).

The triple integral uses a log-k grid [1e-4/R, 1e4/R] (Nk=100 points) and Nmu=20 Gauss-Legendre points for the μ ∈ [-1,1] angle. GL nodes are computed via Golub-Welsch (LinearAlgebra.eigen, stdlib, no new dependency).

### Phases (from FRMF_project.md)

| Phase | Status | Description |
|---|---|---|
| 1 | Complete | Gaussian field, single realization, FRMF vs PS |
| 2 | Complete | Convergence study: vary N, L, N_real |
| 3 | Complete | Constant f_NL: field generation, skewness, analytical ratios, FRMF n_NG/n_G notebook done; correct comparison methodology established (Gaussian FRMF denominator) |
| 5B | Complete | Paired realizations (Angulo & Pontzen 2016): implemented in compute_frmf (`paired=true`); integrated into phase3 notebooks |
| 4 | Complete | Running f_NL (Baldi et al. 2024 tanh model): `generate_fk_field`, `make_fnl_tanh`, running S3 integrals (I_A, I_B), `ratio_*_running`; notebook phase4-running-fnl.ipynb |
| 5 | Complete | General running non-Gaussianity (arbitrary F(k)): `make_fnl_step`, `make_fnl_powerlaw`, `make_fnl_gaussian`; notebook phase5-running-fnl.ipynb |
| 6 | Complete | Method B (shoreline) vs PS, n_R convergence: notebook phase6-shoreline-convergence.ipynb; barriers D-ST and D-diff implemented (`barrier=:ST` / `barrier=(:diffusing, D_B)`) |
| Method E/E2 | Complete | Deformation-tensor (`DeformationBarrier`, Sandvik polynomial) and BM96 ODE-table (`ODETableBarrier`, `t_e2_fit`) shoreline barriers (§3.4/§3.6/§5.5); GPU-accelerated (CUDA/AMDGPU via `to_device`); production `T(u,s)` table built (`results/collapse_table.h5`, `scripts/build_collapse_table.jl`) and validated against the BM96 ODE (`notebooks/validate_bm96_ode.ipynb`, `notebooks/bm96_table_convention_comparison.ipynb`, §12.6/§12.7). Sandvik is close to unbiased for typical peaks (~2% mean error); `t_e2_fit` is more accurate still (~0.3% mean) — see §12.7 (corrected 2026-08-22: an earlier version of this comparison had a δc-normalization bug that inflated Sandvik's apparent error to a spurious "10-30%+ systematic overestimate"). E2 also validated against Stahl/Baldi Rockstar catalogs alongside E, both as original (factor=1.0) and rescaled (factor=0.84) threshold variants (`notebooks/Compare_Simulations.ipynb`, `results/frmf_{stahl,baldi}_full.h5` groups `odetable_orig`/`odetable_mod`, produced by `scripts/sim_compare_e2.jl` on GPU) — E2 tracks E closely (within a few % through the bulk of the mass range, growing to ~10-20% in the noisy few-halo high-mass tail), consistent with a Gaussian-IC E-vs-E2 sanity check at N=512/L=200/z=0 (`scripts/compare_e_e2_p3_p4.jl`, `results/compare_e_e2_p3_p4.h5`) run before committing to the full sim comparison |
| Method P (P1-P4) | Complete | Peak-patch shoreline (`PeakPatch.jl`, `compute_pp`), restricting halo candidates to local density maxima (§5.5, §12.5); P1 (constant barrier), P2 (ESPτ), P3 (Sandvik), P4 (`ODETableBarrier`, Method E2's `t_e2_fit`) all validated against Stahl/Baldi Rockstar catalogs (`notebooks/phaseP1-peak-patch.ipynb` for P1-P3 on Gaussian ICs; `notebooks/Compare_Simulations_PP.ipynb` for all four vs simulations, `results/pp_{stahl,baldi}_full.h5` groups `P1`-`P4`; `results/peak_patch_p{1,2,3}_*.pdf`); P2/P3/P4 GPU-accelerated (`scripts/benchmark_pp_gpu.jl` for P2/P3; P4 computed on GPU via `scripts/sim_compare_p3_p4.jl` and the P3/P4 Gaussian-IC sanity run `scripts/compare_e_e2_p3_p4.jl`). P4 tracks P3 closely (same magnitude of agreement/high-mass-tail noise as E vs E2 above) and neither systematically beats the other against Stahl/Baldi at the snapshot/mass resolution available — see `Compare_Simulations_PP.ipynb`'s discussion cell. **P4's default status is UNDER REVIEW (2026-10-10)** — see `PEAKPATCH_BM96_PLAN.md`; `compute_pp`'s peak-patch machinery is not converged in `n_R` and carries a redshift-dependent deficit that is independent of the barrier, so no Method P variant should be treated as settled until the rewrite lands. Original note: **P4 adopted as FRMF's default method (2026-08-25)**: after the redshift-dependence fix, P3 and P4 give nearly identical and the best-matching n_NG/n_G predictions among all barrier variants tested — see `notebooks/FRMF_vs_others.ipynb` (P4 vs Stahl fNL-step -600, Baldi tanh ±1e4, vs simulation and analytical LV/MVJ/Grossi, z~1.45 and z=0, 3 paired realizations; Baldi sims there now average 4 boxes from `results/sim_mf2.h5`, which halves the Poisson band and exposes ~10% P4-vs-sim offsets at z~1.45 that the single-box band used to absorb). `compute_pp` gained a `paired::Bool=false` kwarg for this (previously undocumented as "deferred"), mirroring `compute_frmf`'s Angulo & Pontzen (2016) convention (`Nreal` counts pairs; each pair averages the field and its anti-field's independently-claimed halo catalogs post-binning). The `barrier` kwarg's own default is unchanged (`ConstantBarrier()`, so existing P1-specific tests/scripts keep working unless they opt in) — "default method" here is a project-level recommendation for new analysis, not a function-signature change. |

### GPU Acceleration

The smoothing loop (top-hat multiply + irfft + reductions) can run on GPU by passing `to_device` to `compute_frmf`. Field generation always runs on CPU. `to_device` is also forwarded to the barrier's `setup!` (fixed 2026-08-24 — previously `compute_frmf` always allocated barrier state on CPU regardless of `to_device`, unlike `compute_pp`, which already forwarded it), so `DeformationBarrier`/`ODETableBarrier`/`ESPTauBarrier`'s six-FFT Ψ_ij tensor computation and per-cell reduction (`compute_delta_ell!`/`compute_delta_ell_e2!`/`compute_esptau_threshold!`) run on GPU too, not just the smoothing loop. Measured on an AMD Radeon 8060S at N=512: tensor computation ~2.5-2.6x faster on GPU (2.4-2.5s CPU vs 0.3s GPU), the per-cell reduction ~35-65x faster (0.9-1.7s CPU vs 0.02-0.03s GPU) — this reduction step is what the redshift-dependence fix below now calls once per (R,z) pair instead of once per R, so the GPU path matters more than before.

```julia
using CUDA                 # or: using AMDGPU (then to_device=ROCArray)
result = compute_frmf(N, L, z, cosmo; to_device=CuArray)
```

**How it works** — dispatch on array type, no GPU packages in FRMF's own dependencies:
- `to_device` wraps `delta_hat` and `k_mag` into GPU arrays once per realization/run.
- `smooth_field_into!(AbstractArray, ...)` uses `@. work_hat = delta_hat * _tophat_w32(k_mag * R)` — Julia fuses this into one GPU kernel; no LUT needed because GPU sin/cos are hardware-native.
- `exceedance_fraction`, `measure_skewness`, `measure_rms` on `AbstractArray` use `mapreduce`, which dispatches to cuBLAS/rocBLAS reduction kernels automatically.
- `_make_irfft_plan(w::Array, N)` uses `FFTW.MEASURE`; `_make_irfft_plan(w::AbstractArray, N)` uses plain `plan_irfft` (dispatches to cuFFT/rocFFT via AbstractFFTs).
- CPU path (`to_device=identity`) is unchanged: `Array{Float32,3}` methods with `@tturbo` reductions and LUT-based window loop still dispatch correctly.
- For `DeformationBarrier`/`ODETableBarrier`/`ESPTauBarrier`: `compute_frmf`'s shoreline loop passes the device-resident field/k-grid (not a CPU-downloaded copy) into `compute_step!`/`compute_threshold!`, matching the barrier's own `setup!(...; to_device=to_device)` allocation — mirrors `compute_pp`'s existing device handling. Only the nonlinear per-cell threshold array is downloaded to CPU, right before the CPU-only `shore_update_barrier!` call.

**CUDA/AMDGPU are not in Project.toml** — they are loaded by the user. Adding them via `Pkg.add` would make them hard dependencies (requiring GPU hardware on every machine). Instead, install them in your global Julia environment once and load before calling `compute_frmf`.

**Approximate VRAM** (`compute_frmf`'s own arrays): N=256 ~230 MB, N=512 ~1.85 GB,
N=1024 ~15 GB. **Method P4/E2 needs far more**, because the barrier adds six Ψ_ij real
arrays plus k-grids and Fourier scratch: ~58 GiB of device arrays at N=1024 (24 GiB of it
the Ψ_ij tensors, 14 GiB `compute_pp` itself). That fits imba2's 124 GiB pool but not the
54 GiB it had before the BIOS retune. If a larger grid is ever needed, ~6 GiB is recoverable
in code — the barrier's `work_hat` duplicates `compute_pp`'s and `k_sq_3d` is derivable from
kx/ky/kz.

### Tabulated Power Spectrum

FRMF defaults to the analytic BBKS transfer function. The simulations instead use a tabulated
P(k) (`results/Planck_z99.dat`), and FRMF can read it:

```julia
cosmo = with_pk_table(planck2015(), load_pk_table("results/Planck_z99.dat"))
```

Every spectrum consumer routes through `power_spectrum_unnorm`, so that one call switches
`sigma_R`, `normalize_amplitude`, `generate_field`/`generate_fk_field` and `poisson_kernel`
together. `transfer_function` derives T from the table as `sqrt(P/(C k^n_prim))`, with C
anchored at the first row so T → 1 below the table.

**File format**: header `# nrows n_s_primordial n_high`, then two columns `k P(k)`. Outside
the tabulated range the spectrum continues as a power law — `k^n_s_prim` below the first row
(the primordial spectrum) and `k^n_high` above the last. Both indices come from the header,
not from `CosmologyParams`, since they describe the table. Interpolation is linear in log-log.
`save_pk_table` writes the same format, which is how the implementation is tested (round-trip
the analytic BBKS spectrum and compare the two pipelines: in-range P(k) to 3e-5, σ_R to 5e-6).

**Only the shape is used.** `normalize_amplitude` rescales to σ₈ regardless, so the table's
absolute amplitude does not matter — which is also why a z=99 table is fine for a z=0
spectrum (linear growth is scale-independent).

**Units of `Planck_z99.dat`: k in h Mpc⁻¹, P in (h⁻¹ Mpc)³** — FRMF's native units, no
conversion. Verified three independent ways, since a factor-h error here corrupts everything
silently:
1. BAO spacing in P(k) is 2π/r_s (*not* π/r_s — P ∝ T², but at small wiggle amplitude T²
   keeps T's frequency rather than doubling it) = 0.0624 h Mpc⁻¹; measured 0.0640, ratio
   1.026. Read as Mpc⁻¹ it would be off by 53%.
2. Turnover at k=0.0165 matches the expected Planck peak (~0.016-0.017 h Mpc⁻¹, k_eq=0.0159).
   BBKS is useless as a peak reference here — its own turnover sits at 0.0206 h Mpc⁻¹.
3. The file's own amplitude, grown from z=99, gives σ₈(z=0) = 0.8417 against Planck's 0.834;
   the Mpc⁻¹ reading gives 0.6301.

**σ₈ caveat.** That 0.8417-vs-0.834 gap is 0.9%, which is ~3% in n(M) at 1e13 and ~10% at
1e14 — comparable to the discrepancies usually under investigation. Whichever normalization
the IC code used is the one FRMF comparison runs must adopt; measure it rather than assume
(see `exploration/verify_ic_density.jl`).

**Why the existing Baldi/Stahl simulations cannot validate the tabulated path.** Their ICs
were deconvolved with BBKS (`ng_whitenoise` in `scripts/make_ics.jl`, before tables existed --
that script now defaults to the table, with `FRMF_IC_PK=bbks` to reproduce the old behaviour)
and Ginnungagap then re-applied the tabulated spectrum, so what they evolved is
`delta_hat_NG(BBKS) * sqrt(P_tab/P_BBKS)` — a BBKS-imprinted bispectrum wearing a tabulated
power spectrum, not a self-consistent PNG field. For the **Gaussian** runs this is harmless
(the two cancel exactly, giving a clean tabulated Gaussian field); only the **NG** runs are
hybrids. Measured consequence at N=512/L=100/z=1.45 against those sims: switching FRMF to the
tabulated spectrum halves the Gaussian MF *shape* error (7.1% → 2.7% scatter) but doubles the
n_NG/n_G error (9.3% → 19.7%). `scripts/make_ics_baldi_tab.jl` regenerates the ICs with the
table so the deconvolution and Ginnungagap's transfer agree and this artifact disappears;
`scripts/make_ics_stahl_tab.jl` does the same for the Stahl step model (N=512, L=500,
f_NL_0 = -600, 4 unpaired seeds). Directly measured at N=64: switching `make_ics.jl` between
BBKS and the table leaves the Gaussian white noise identical to 9.5e-7 (the spectrum cancels
exactly) while changing the NG white noise by ~11% rms -- which is both the size of the
artifact and a confirmation that only the NG runs were ever affected.

### Simulation Halo Catalogs (Rockstar `.list` format)

N-body runs seeded from `scripts/make_ics.jl` are halo-found with Rockstar; catalogs live in
`results/simulations/out_<case>/out_id_<snap>.list` (gitignored, not checked in). The
snapshot-index-to-redshift mapping is specific to how each run was configured and must be
reconfirmed (not assumed) for every new run — it has already changed once:

- **Original runs** (Stahl and Baldi, `scripts/make_ics.jl`): snapshot ids 5-12, z = 4.39,
  3.14, 2.19, 1.45, 0.886, 0.450, 0.116, 0 — so **`out_id_12.list` is the z=0 snapshot**.
- **Extra Baldi runs** (seeds s2-s5, `scripts/make_ics_baldi_extra.jl`): renumbered snapshot
  ids 0-8, z = 6.00, 4.39, 3.14, 2.19, 1.45, 0.886, 0.450, 0.116, 0 — so **`out_id_8.list`
  is the z=0 snapshot** and z~1.45 is `out_id_4.list`.

Binned mass functions from these catalogs are stored in `results/sim_mf.h5` (original runs;
groups `{stahl,baldi}_{gaussian,...}` with `M`, `z`, `n`, and an `L` attribute) and
`results/sim_mf2.h5` (extra Baldi runs; same layout plus `snap`, `seeds`, and a per-seed
`n_seed` of shape (seed, z, M) — note `n` there is a NaN-skipping mean over seeds, so pool
`n_seed` counts instead if empty high-mass bins matter).

**Format**: ASCII, whitespace-delimited, one halo per line. Comment lines start with `#`;
the first line is the column-name header (also `#`-prefixed). ~15 header lines precede the
data, including box size and particle mass — **always parse these from the file, don't
hardcode**, since they differ per run (e.g. Stahl-style runs: 500 h⁻¹Mpc/512³; Baldi-style
runs: 100 h⁻¹Mpc/512³).

Key columns (1-indexed, from the header row):
- **`Mvir_all`** (column 20): halo mass in M⊙/h — **use this column for the mass function**,
  not `Mvir` (column 3). Both are the same convention as FRMF's h⁻¹M⊙ (no conversion needed),
  but `Mvir_all` gives better precision (`Mvir` applies a stricter spherical-overdensity cut
  that discards unbound/substructure mass at the virial radius; `Mvir_all` retains it).
- **`PID`** (column 42, last column): `-1` marks an isolated/host halo; any other value is
  the ID of the host halo it is a subhalo of. Filter `PID == -1` to get distinct halos
  (avoids double-counting subhalos as separate objects in the mass function).
- **`Np`** (column 8): explicitly documented in the file's own header as "an internal
  debugging quantity" — **do not** use it for a particle-count/resolution cut. If a
  resolution cut is needed, use `Mvir_all / particle_mass` instead (particle mass from the
  header comment line).

**Building a mass function from a catalog**: bin `Mvir_all` (filtered to `PID==-1`) into
log-uniform mass bins and divide by box volume and bin width in ln M:
`n(M) = counts_in_bin / (V * dlnM)`, `V = L³` with `L` from the header. To compare directly
against a `compute_frmf` run, use the same log-uniform grid `compute_frmf` builds internally
(`R` from `3*cell_size` to `L/4`, `mass_from_R.(R_arr, cosmo)`) as the bin centers, so
simulation and FRMF points line up on the same M grid and ratios can be taken bin-by-bin.
See `notebooks/Compare_Simulations.ipynb` for the reference implementation
(`read_rockstar_isolated_mvir`, `read_rockstar_boxsize`, `binned_mass_function`).

### Temporary Notes

Scratch space for things worth writing down but not stable enough for the sections above.
Prune entries here once they're either resolved or promoted into the relevant section.

**Barrier sensitivity scales as nu^2 (2026-10-12).** The mass function's logarithmic response
to the collapse threshold is `d ln n / d ln B = -nu^2` (excursion-set, up to a prefactor term),
and this is measured, not just expected: at the same halo mass (1.1e11 h-1 Msun, N=512/L=100,
P1 as the T=1 control) the response is -8.2 at z=5 (nu=2.74) against -0.5 at z=0 (nu=0.58).
Consequences for the collapse-criterion comparison: (a) z=0 agreement is weak evidence -- all of
P1-P4 land within ~20% of the simulations there despite spanning T=1.0 to 1.9, so the low-nu mass
function cannot discriminate between barriers, and the earlier idea of calibrating the
halo-definition offset at z=0 and carrying it to high z has no discriminating power to calibrate
against; (b) high redshift is the measurement -- the factor-of-three fan-out at z=5 is the signal;
(c) P4's z=5 deficit is a 12%-level barrier excess (<T>=1.12), amplified to a factor 2.6, so
matching high-z simulations demands few-percent barrier accuracy. P4's `t_e2_fit` is never
extrapolated (~100% of halos inside its validated u in [0,4], s in [0,8] box at both redshifts),
so the fit is not the culprit. Because u,s carry an explicit D(z), P4 is nearly spherical where
the mass function is most barrier-sensitive. Full write-up:
`results/comparison/p4_us_summary.txt`; data/plots
`results/comparison/p4_us{.h5,_scatter.pdf,_marginals.pdf}`; produced by
`scripts/p4_us_distribution.jl` + `scripts/plot_p4_us.jl`.

**b_phi = dln n/dln sigma_8 measurement (started 2026-10-24).** Measures the amplitude
response of the mass function for every method, following Desjacques, Jeong & Schmidt
1711.06745 Eq. (1.3), b_phi = 2 dln n/dln A_s = dln n/dln sigma_8. The reason to run it across
methods rather than for one: that paper's Eq. (3.10) says the consistency relation
b_phi = b_1^L delta_c holds *iff* the collapse barrier carries no explicit sigma_8 dependence,
which would split our methods into a predicted-to-violate and a predicted-to-satisfy set.
Reference curve: for a universal f(nu) the amplitude enters only through nu, giving
b_phi = -dln[nu f(nu)]/dln nu, exactly nu^2-1 for Press-Schechter -- the same thing Eq. (1.5)
gives with b_1^L = (nu^2-1)/delta_c.

**COMPLETE 2026-10-24 (210 units, 6h30m, 0 failures) -- and the Eq. (3.10) framing above was
wrong; see `results/comparison/bphi/FINDINGS.md`.** Comparing b_phi to nu^2-1 assumes the
Press-Schechter b_1^L, so a departure conflates "non-PS f(nu)" with "violates the relation";
adjudicating Eq. (3.10) needs an independently measured b_1^L (separate-universe response to a
long-wavelength mode), which this pipeline does not do. D+D is the concrete trap: its a_eff =
0.59 sits near the ST value 1/(1+D_B) = 0.707 implied by its own D_B = 0.41, so its large
departure is a non-PS f(nu), not a broken relation. PR2 was also misclassified -- its tau is a
local FIELD quantity that scales with the field, so in sigma_8 units it is a constant barrier
plus amplitude-independent scatter, unlike D's B_ST(sigma_R) which depends on a cosmological
parameter. What the run does establish: Method A returns nu^2-1 to <1% at all four redshifts
(the external validation); b_phi is strongly PNG-dependent (2.74 / 6.53 / 15.41 at M=1.1e11,
z=5 for f_NL = +1e4 / 0 / -1e4); each criterion is summarised by one redshift-stable a_eff over
z=5-1.5; and barrier height enters as nu -> f nu, so f_c propagates as f_c^2 (PR4(0.95)
measured 0.79 vs 0.80 predicted). z=0 is uninformative because nu^2 ~ 0.33 there.

The one thing that is easy to get wrong: sigma_8 must be changed by REBUILDING the field at the
new amplitude with f_NL fixed (`generate_fk_field` on a cosmology whose sigma8 is scaled), not by
rescaling an existing delta. The physical d/dln A_s sends phi -> (1+e) phi, so the f_NL phi^2 term
scales as (1+e)^2 while the linear term scales as (1+e); a uniform rescale moves both together and
changes S_3 by 1/(1+e) instead of leaving the model alone.

Pipeline: `scripts/bphi_scan.jl` (+ `run_bphi_scan.sh`, 210 units, resumable) ->
`scripts/analyze_bphi.jl` -> `scripts/plot_bphi.jl`, all under `results/comparison/bphi/`.
Nreal=4 because the +-d runs share white noise, so cosmic variance cancels in the ratio. A
convergence sub-study (Gaussian x PR4(0.95), delta in 0.02..0.20) validates the 0.05 step against
data. `FRMF_BP_OUT` relocates the data directory; the reduction was checked by injecting a known
b_phi = 3.0 into a synthetic ladder and recovering 3.00 in every cell.

Simulation counterpart: `scripts/make_ics_bphi.jl`. sigma_8 enters N-body ICs in two places and
both are needed -- the white-noise file (only through the sqrt(A) f_NL residual, since the linear
part reduces to amplitude-independent xi) and Ginnungagap's `modelSigma8`. Setting only the
latter evolves a quadratic term at sqrt(A A') rather than A'. Because xi is sigma_8-independent,
the Gaussian runs REUSE the existing `baldi_tab_gaussian_s<seed>.h5` with only modelSigma8
changed; `--ini-table` prints the values. Not yet generated at production size.

**Remote compute machines.** There are two. Both keep a project copy at `~/work/FRMF`,
updated by rsync (see below), with `AMDGPU.jl` in the *global* Julia environment rather than
the project — see "GPU Acceleration" above for why.

- **`fedora`** — IP varies with the network; currently `ssh 192.168.1.70` (as of 2026-08-24;
  was `192.168.1.14`). Passwordless key auth set up. 32 cores / 124 GiB unified memory, AMD
  GPU with ROCm, AMDGPU.jl v2.5.1, Julia 1.12.6.
- **`imba2`** — `ssh imba2` (commissioned 2026-10-04). Fedora 44, hostname `fewm-asc`,
  32 cores, 124 GB RAM, Radeon 8060S iGPU (gfx1151), AMDGPU.jl v2.8.0, Julia 1.12.7 via
  juliaup. **Default to this one** — it runs Method P4 at N=1024 on GPU in 4.5 min vs 26 min
  on CPU (5.8x), and reproduces the CPU halo catalog exactly.

Use either for heavy `compute_frmf`/`compute_pp` runs, N-body IC generation and Rockstar
halo-finding, and GPU benchmarking (`scripts/benchmark_pp_gpu.jl`).

**imba2 specifics worth knowing before using it:**
- **ROCm shim.** `export ROCM_PATH=$HOME/rocm` is already in `~/.bashrc` and is required.
  Fedora ships only versioned `libamdhip64.so.7`, but AMDGPU.jl's discovery probes for the
  *unversioned* name and silently disables HSA/HIP/everything without it; rocFFT/rocBLAS are
  not installed system-wide either. `~/rocm/lib` holds unversioned symlinks plus the roc*
  libraries extracted from Fedora RPMs (`dnf download` + `rpm2cpio`, all user-space, no sudo).
- **GPU memory is 124 GiB** after a BIOS/kernel retune (VRAM carveout 1 GiB,
  `amdgpu.gttsize=126976 ttm.pages_limit=32505856`). Before that it capped at 54 GiB and P4
  at N=1024 — which needs 58 GiB of device arrays — OOMed in `setup!(ODETableBarrier)`.
  Budget ~107 GB of the 124 GB for such a run: it fits with no swap but leaves no room for a
  second large job.
- **A GPU OOM leaves a hung process** still pinning its allocation, which will OOM-kill the
  next job. `pkill` it before relaunching.
- **Script stdout is block-buffered** into a log, so a healthy long run can look frozen for
  tens of minutes. `kill -USR1 <pid>` makes Julia dump a live backtrace; `stdbuf -oL` avoids
  the problem entirely.
- The ssh jump host is flaky and drops connections mid-command, so always detach long runs
  with `setsid nohup ... < /dev/null &`.

**Syncing the copies.** A remote is *not* a git clone kept in sync by pushing/pulling —
it's updated by `rsync` from the local machine's working tree, e.g.:
```
rsync -avz --progress \
  --exclude='.git/' --exclude='.CondaPkg/' --exclude='.ipynb_checkpoints/' \
  --exclude='.claude/' --exclude='results/simulations/' --exclude='results/ics*/' \
  /path/to/local/FRMF/ 192.168.1.70:~/work/FRMF/
```
Both copies can independently accumulate **uncommitted** work (e.g. a Method P4 simulation
run started remotely while the local copy is mid-edit on something else) — before rsyncing,
diff/checksum anything that looks like it might have changed on both sides rather than
assuming local is authoritative; `results/simulations/` (Rockstar output, 10GB+) only exists
on the local machine's runs so far and should stay excluded from any sync in either direction
unless a specific catalog is actually needed elsewhere. `results/ics*/` is excluded for the
same reason: IC white-noise cubes are many GB (21 GB for the N=768 Baldi re-run set) and are
cheaply regenerated from their script and seed. Do not include `--delete` — each
machine can have its own local-only scratch/result files at any given time (e.g. an
in-progress notebook or a benchmark output not yet copied back) that a mirrored delete
would destroy. When a sync finds a file that differs on both ends (not just newer/older —
genuinely different, uncommitted content), back up the side about to be overwritten first
(e.g. into a `.rsync_backup_<date>/` folder) rather than clobbering it silently — this
happened on 2026-08-22 with `validate_bm96_ode.ipynb`/`bm96_table_convention_comparison.ipynb`,
both edited independently on local and remote the same day; the remote's pre-sync versions
are backed up at `~/work/FRMF/.rsync_backup_20260822/` there.
