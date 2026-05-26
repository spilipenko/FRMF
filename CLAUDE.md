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
├── Project.toml                 # dependencies: FFTW, QuadGK, SpecialFunctions,
│                                #   PyPlot, IJulia, Statistics, Random
├── Manifest.toml
├── src/
│   ├── FRMF.jl                  # top-level module; includes and re-exports all submodules
│   ├── Cosmology.jl             # CosmologyParams struct, planck2015(), rho_bar_m, hubble_E
│   ├── PowerSpectrum.jl         # transfer_function, tophat_window, power_spectrum,
│   │                            #   sigma_R, sigma_R_box, normalize_amplitude, sigma_R_deriv_lnM
│   ├── GrowthFactor.jl          # growth_factor (Heath integral), delta_c
│   ├── PressSchechter.jl        # ps_hmf, ps_exceedance,
│   │                            #   ps_hmf_box, ps_exceedance_box (box-limited σ variants)
│   ├── GridField.jl             # make_k_grid, generate_field (rfft), smooth_field, exceedance_fraction
│   └── MassFunction.jl          # mass_from_R, R_from_mass, compute_frmf
├── notebooks/
│   └── phase1-gaussian-mf-single.ipynb   # Phase 1 analysis: FRMF vs PS, N=128, L=60 h⁻¹Mpc
└── test/
    └── runtests.jl              # 36 unit tests covering all submodules
```

### Module Responsibilities

| Module | Key exports | Notes |
|---|---|---|
| `Cosmology` | `CosmologyParams`, `planck2015`, `rho_bar_m`, `hubble_E` | Planck 2015 defaults; immutable struct |
| `PowerSpectrum` | `sigma_R`, `sigma_R_box`, `normalize_amplitude` | All integrals in log-k via QuadGK |
| `GrowthFactor` | `growth_factor`, `delta_c` | Heath (1977) integral; D(z=0)=1 |
| `PressSchechter` | `ps_hmf`, `ps_exceedance`, `ps_hmf_box`, `ps_exceedance_box` | `_box` variants use σ integrated over [k_min, k_Nyq] for finite-box comparison |
| `GridField` | `generate_field`, `smooth_field`, `exceedance_fraction` | Uses `rfft`/`irfft` throughout; normalization factor N^{3/2}/L^{3/2} applied after IFFT |
| `MassFunction` | `compute_frmf` | Returns NamedTuple with R, M, f, n, sigma_M, sigma_M_box, sigma_M_measured, nu, A, dc, k_min, k_nyq |

### Key Physics Conventions

- **Units**: distances in h⁻¹ Mpc, masses in h⁻¹ M⊙. `rho_bar_m = 2.775e11 × Ω_m` in h²M⊙/Mpc³ = (h⁻¹M⊙)/(h⁻¹Mpc)³.
- **Power spectrum**: BBKS transfer function; normalized so σ(R=8 h⁻¹Mpc) = σ₈ = 0.834 via continuous k-integral.
- **FFT**: `rfft`/`irfft` (real FFT, half memory). Field normalization N^{3/2}/L^{3/2} ensures Var[δ_R] = σ_R² in the continuum limit.
- **Mass function**: `n(M,z) = −2 ρ̄_m/M × ∂f/∂lnM`. Factor of 2 is the Press-Schechter cloud-in-cloud correction (same factor as √(2/π) in the analytical formula), ensuring ∫ n(M) M/ρ̄_m dlnM = 1.
- **Collapse threshold**: EdS value Δ_c = 1.686; δ_c(z) = Δ_c/D(z).

### Finite-Box Effects (important for comparisons)

The FRMF field contains only modes in [k_min = 2π/L, k_Nyq = πN/L]. Comparing FRMF against analytical PS therefore involves two biases:
1. **IR (finite-box)**: missing modes k < k_min underestimate σ_R for large R. Use `ps_hmf_box`/`ps_exceedance_box` (which integrate σ only over [k_min, k_Nyq]) to isolate this from statistical noise.
2. **Sample variance**: at high masses, only a few modes fall inside W(kR), so a single realization is not ergodic. Multiple realizations (Phase 2) are required.

### Phases (from FRMF_project.md)

| Phase | Status | Description |
|---|---|---|
| 1 | Complete | Gaussian field, single realization, FRMF vs PS |
| 2 | Planned | Convergence study: vary N, L, N_real |
| 3 | Planned | Constant f_NL non-Gaussianity |
| 4 | Planned | Running f_NL (Baldi et al. 2024 tanh model) |
| 5 | Planned | General running non-Gaussianity (arbitrary F(k)) |
