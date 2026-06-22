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

Physics and mathematics specification: `FRMF_project.md`.  
Run tests: `julia --project=. test/runtests.jl`  
Always run with `--project=.` from the repo root.

### Code Structure

```
FRMF/
├── README.md                    # GitHub README: install, usage, examples
├── Project.toml                 # dependencies: FFTW, QuadGK, SpecialFunctions,
│                                #   PyPlot, IJulia, Statistics, Random, ProgressMeter, LoopVectorization
├── Manifest.toml
├── src/
│   ├── FRMF.jl                  # top-level module; includes and re-exports all submodules
│   ├── Cosmology.jl             # CosmologyParams struct, planck2015(), rho_bar_m, hubble_E
│   ├── PowerSpectrum.jl         # transfer_function, tophat_window, power_spectrum,
│   │                            #   sigma_R, sigma_R_box, normalize_amplitude, sigma_R_deriv_lnM,
│   │                            #   poisson_kernel
│   ├── GrowthFactor.jl          # growth_factor (Heath integral), delta_c
│   ├── PressSchechter.jl        # ps_hmf, ps_exceedance,
│   │                            #   ps_hmf_box, ps_exceedance_box (box-limited σ variants)
│   ├── GridField.jl             # make_k_grid, generate_field (rfft), smooth_field,
│   │                            #   exceedance_fraction, generate_ng_field, measure_skewness,
│   │                            #   measure_rms; GPU AbstractArray dispatch via _tophat_w32
│   ├── MassFunction.jl          # mass_from_R, R_from_mass, compute_frmf
│   └── NonGaussian.jl           # skewness_integral_I, reduced_skewness_s3, s3_deriv_dlnsig,
│                                #   ratio_lv, ratio_mvj, ratio_grossi; make_fnl_* constructors
├── notebooks/
│   ├── phase1-gaussian-mf-single.ipynb   # Phase 1 analysis: FRMF vs PS, N=128, L=60 h⁻¹Mpc
│   ├── phase2-convergence.ipynb          # Phase 2 convergence study
│   ├── phase3-skewness.ipynb             # Phase 3 skewness: measured S3 vs Biagetti fit, paired noise floor
│   ├── phase3-non-gaussian-mf.ipynb      # Phase 3 HMF: FRMF n_NG/n_G vs LV/MVJ/Grossi, fNL=±100
│   ├── phase3-multiz-plots.ipynb         # Plots from multi-z run; loads results/multiz.jls
│   ├── phase4-running-fnl.ipynb          # Phase 4: Baldi tanh model S3 and HMF ratio
│   └── phase5-running-fnl.ipynb          # Phase 5: step/powerlaw/Gaussian F(k) models
├── scripts/                              # Non-interactive runners for remote/HPC use
│   ├── run_multiz.jl                     # Multi-z FRMF run; saves results via Serialization
│   ├── benchmark.jl                      # Timing benchmark for N=256..2048
│   └── benchmark_pipeline.jl             # Per-step pipeline breakdown for a single realization
├── results/                              # Output files from scripts (gitignored except .gitkeep)
└── test/
    └── runtests.jl              # unit tests covering all submodules
```

### Scripts

Scripts in `scripts/` are designed to run non-interactively on remote machines:

```
julia --project=. scripts/run_multiz.jl [output.jls]
JULIA_NUM_THREADS=4 julia --project=. scripts/benchmark.jl
FFTW_NUM_THREADS=4 julia --project=. scripts/benchmark_pipeline.jl
```

Two hard rules for all scripts:
- **ASCII only**: no UTF-8 box-drawing, arrows, superscripts, or special symbols — the remote terminal writes stdout to a log file and corrupts non-ASCII bytes.
- **No progress bars**: `show_progress=false` (the default); `ProgressMeter` bars produce ANSI escape sequences that clutter log files.

### Module Responsibilities

| Module | Key exports | Notes |
|---|---|---|
| `Cosmology` | `CosmologyParams`, `planck2015`, `rho_bar_m`, `hubble_E` | Planck 2015 defaults; immutable struct |
| `PowerSpectrum` | `sigma_R`, `sigma_R_box`, `normalize_amplitude`, `poisson_kernel` | All integrals in log-k via QuadGK; `poisson_kernel` M(k) = 2k²T(k)×3000²/(3Ω_m) |
| `GrowthFactor` | `growth_factor`, `delta_c` | Heath (1977) integral; D(z=0)=1 |
| `PressSchechter` | `ps_hmf`, `ps_exceedance`, `ps_hmf_box`, `ps_exceedance_box` | `_box` variants use σ integrated over [k_min, k_Nyq] for finite-box comparison |
| `GridField` | `generate_field`, `smooth_field`, `exceedance_fraction`, `generate_ng_field`, `generate_fk_field`, `measure_skewness`, `measure_rms`, `shore_update!`, `shore_update_barrier!`, `st_barrier` | Uses `rfft`/`irfft` throughout; normalization factor N^{3/2}/L^{3/2} applied after IFFT. `generate_ng_field`: constant f_NL (Phase 3). `generate_fk_field(N,L,A,cosmo,F)`: scale-dependent F(k) (Phase 4/5); applies F(k)·FFT[φ_G²] in Fourier space then adds to φ_G. Both accept `anti::Bool=false`. **GPU dispatch**: `smooth_field_into!`, `exceedance_fraction`, `measure_skewness`, `measure_rms` all have `AbstractArray` overloads (GPU path) alongside the `Array{Float32,3}` methods (`@tturbo` CPU path). `_tophat_w32` is a GPU-callable Float32 top-hat kernel used in the AbstractArray path. `st_barrier(s)` returns the Sheth-Tormen barrier height at variance s (hardcoded a=0.707, b=0.485, c=0.615). `shore_update_barrier!` is the per-cell-threshold variant of `shore_update!`. |
| `MassFunction` | `compute_frmf` | Returns NamedTuple with R, M, f, n, **n_std**, sigma_M, sigma_M_box, sigma_M_measured, s3_mean, s3_std, nu, A, dc, k_min, k_nyq. `n_std` is sample std of n across realizations; divide by √Nreal for error on mean. Accepts `generator` (must support `anti::Bool=false` kwarg when `paired=true`); `paired=true` for Angulo-Pontzen variance suppression; intra-realization parallelism via Julia threads and FFTW threads. **Multi-z**: `z` may be scalar or `AbstractVector`; scalar gives 1D arrays (backward compatible), vector gives 2D (n_R × n_z) for `f`, `n`, `n_std`, `nu`, `dc`, plus `z` field in returned tuple; expensive field generation and smoothing run only once. **GPU**: `to_device=identity` (default, CPU); pass `CuArray` or `ROCArray` to run the smoothing loop on GPU — see GPU section below. **Barrier**: `barrier=:constant` (default), `:ST` (Sheth-Tormen Method D-ST), or `(:diffusing, D_B)` (random-walk barrier Method D-diff, default D_B=0.41). Only active when `shoreline=true`; silently ignored for Method A. **TODO**: decide whether `barrier` should also apply to Method A (shoreline=false) — currently ignored; discuss before implementing. |
| `NonGaussian` | `skewness_integral_I`, `reduced_skewness_s3`, `s3_deriv_dlnsig`, `ratio_lv`, `ratio_mvj`, `ratio_grossi`; `make_fnl_tanh`, `make_fnl_step`, `make_fnl_powerlaw`, `make_fnl_gaussian`; `skewness_integrals_running`, `reduced_skewness_s3_running`, `s3_deriv_dlnsig_running`, `ratio_lv_running`, `ratio_mvj_running`, `ratio_grossi_running` | Constant-fNL functions (Phase 3) and running-F(k) variants (Phase 4/5). `make_fnl_tanh(fnl_max, fnl0, cosmo)` returns a closure for the Baldi tanh model. `make_fnl_step/powerlaw/gaussian` are Phase 5 F(k) constructors. Running integrals: `2(I_A+2*I_B)/σ^4`; agree with constant-fNL result to ~5% on a finite k-grid. |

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
| 6 | In progress | Method B (shoreline) vs PS, n_R convergence: notebook phase6-shoreline-convergence.ipynb; barriers D-ST and D-diff implemented (`barrier=:ST` / `barrier=(:diffusing, D_B)`) |

### GPU Acceleration

The smoothing loop (top-hat multiply + irfft + reductions) can run on GPU by passing `to_device` to `compute_frmf`. Field generation always runs on CPU.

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

**CUDA/AMDGPU are not in Project.toml** — they are loaded by the user. Adding them via `Pkg.add` would make them hard dependencies (requiring GPU hardware on every machine). Instead, install them in your global Julia environment once and load before calling `compute_frmf`.

**Approximate VRAM**: N=256 ~230 MB, N=512 ~1.85 GB, N=1024 ~15 GB.
