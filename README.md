# FRMF — Field Realization of Mass Function

A Julia package for measuring the halo mass function (HMF) directly from realizations of the
linear density field, with support for primordial non-Gaussianity (PNG), scale-dependent
f_NL models, GPU acceleration, and paired realizations for variance suppression.

## What it does

The FRMF pipeline:
1. Generates a Gaussian (or non-Gaussian) density field on an N³ grid via rfft
2. Top-hat smooths it at a range of radii R(M) corresponding to halo masses
3. Applies a collapse barrier and counts cells (or peaks) above it
4. Converts the counting to the halo mass function dn/d ln M

FRMF provides three mass-function methods — **exceedance** (`compute_exceedance`),
**shoreline** (`compute_shoreline`), and **peak-patch** (`compute_pp`) — sharing one
interface and all compatible with any of six collapse barriers: constant, Sheth–Tormen,
diffusing (Maggiore–Riotto), Sandvik deformation-tensor, ESPτ shear, and the BM96 ODE table.
The full physics and mathematics specification is in `FRMF_project.md`. The description
of results and rating of barriers and methods in the paper (in preparation).

## Features

- **Gaussian fields** — rfft pipeline, normalized to match σ₈; Planck 2015 defaults
- **Constant f_NL** — local PNG via Φ_NG = φ_G + f_NL(φ_G² − ⟨φ_G²⟩)
- **Running f_NL models** — Baldi et al. tanh, step function, power law, log-k Gaussian
- **Analytical HMF ratios** — LoVerde (2008), MVJ/Baldi (2024), Grossi (2007)
- **Paired realizations** — Angulo & Pontzen (2016) variance suppression (~4×)
- **Multi-redshift** — single field generation, exceedance counted at multiple z
- **GPU acceleration** — pass `to_device=CuArray` (CUDA) or `to_device=ROCArray` (AMDGPU)

## Installation

Requires Julia 1.9+.

```bash
git clone https://github.com/spilipenko/FRMF
cd FRMF
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

`Pkg.instantiate()` is a **one-time step per machine** — it downloads and precompiles all
dependencies into `~/.julia`. Run it from a terminal, not from inside a notebook.

### Jupyter/IJulia setup

To use the notebooks in `notebooks/`, register a kernel that launches pre-activated in the
FRMF project, so notebooks never need `Pkg.activate`/`Pkg.instantiate` calls themselves:

```julia
using IJulia
installkernel("Julia FRMF", "--project=/absolute/path/to/FRMF")
```

Select "Julia FRMF" as the kernel (Kernel → Change Kernel) — `include("src/FRMF.jl"); using .FRMF`
should then just work. Putting `Pkg.activate`/`Pkg.instantiate()` in the notebook instead is an
anti-pattern: if the activated path isn't identical on every kernel start, Julia treats it as a
different environment and recompiles all packages from scratch every time.

If packages still recompile on every kernel start after switching to a dedicated kernel:
- Check `julia -e 'println(DEPOT_PATH)'` points at a persistent directory (not reset between
  sessions, e.g. by an ephemeral container `$HOME`).
- Make sure `Manifest.toml` is committed and unchanged — if `Pkg.instantiate()` re-resolves
  different package versions each run, the precompile cache is invalidated every time.
- Check that `.CondaPkg/` (PythonPlot's Python/matplotlib environment) persists between
  sessions.

## Quick start

### Gaussian HMF

```julia
include("src/FRMF.jl")
using .FRMF

cosmo  = planck2015()
result = compute_shoreline(256, 200.0, 0.0, cosmo; Nreal=4, paired=true)

result.M      # halo masses [h⁻¹ M⊙]
result.n      # dn/d ln M  [h³ Mpc⁻³]
result.n_std  # sample std across realizations (divide by √Nreal for error on mean)
```

### Non-Gaussian HMF (constant f_NL)

Always compare NG to a matched Gaussian run with the same seeds — sample variance
cancels almost exactly in the ratio.

```julia
fNL    = 100.0
gen_ng = (N, L, A, c; seed=42, anti=false) ->
             generate_ng_field(N, L, A, c, fNL; seed=seed, anti=anti)

r_g  = compute_shoreline(256, 200.0, 0.0, cosmo; Nreal=4, paired=true)
r_ng = compute_shoreline(256, 200.0, 0.0, cosmo; Nreal=4, paired=true, generator=gen_ng)

ratio = r_ng.n ./ r_g.n          # n_NG / n_G
```

Compare against analytical predictions:

```julia
A = normalize_amplitude(cosmo)
M = result.M
ratio_lv_vals    = [ratio_lv(m,    0.0, fNL, A, cosmo) for m in M]
ratio_mvj_vals   = [ratio_mvj(m,   0.0, fNL, A, cosmo) for m in M]
ratio_grossi_vals = [ratio_grossi(m, 0.0, fNL, A, cosmo) for m in M]
```

### Running f_NL

```julia
# Step function rising from 0 to fNL=600 around k ≈ 0.15 h/Mpc (UV default)
F_step  = make_fnl_step(600.0)

# Power law: f_NL(k) = 10 × (k / 0.04)²
F_pl    = make_fnl_powerlaw(10.0, 2.0; k_pivot=0.04)

# Log-k Gaussian bump centred at k₀=2, width σ_lnk=0.1
F_gauss = make_fnl_gaussian(1200.0, 2.0; sigma_lnk=0.1)

gen = (N, L, A, c; seed=42, anti=false) ->
          generate_fk_field(N, L, A, c, F_step; seed=seed, anti=anti)

result = compute_shoreline(256, 64.0, 0.25, cosmo; Nreal=4, paired=true, generator=gen)
```

The analytical ratio functions (`ratio_lv_running`, `ratio_mvj_running`,
`ratio_grossi_running`) accept any F(k) callable for comparison.

### GPU acceleration

```julia
using CUDA                    # or: using AMDGPU (then to_device=ROCArray)

result = compute_shoreline(512, 100.0, 0.0, cosmo;
                      Nreal=4, paired=true, to_device=CuArray)
```

Field generation always runs on CPU. The smoothing loop — top-hat window multiply,
irfft, and scalar reductions — runs on GPU. CUDA/AMDGPU are not FRMF dependencies;
load whichever package you need before calling `compute_shoreline`.

**Approximate VRAM requirements:**

| N    | VRAM   |
|------|--------|
| 256  | ~230 MB |
| 512  | ~1.85 GB |
| 1024 | ~15 GB |

### Multi-redshift

```julia
result = compute_shoreline(256, 200.0, [0.0, 1.0, 3.0], cosmo; Nreal=4, paired=true)

result.n       # (n_R × n_z) matrix
result.n_std   # (n_R × n_z) matrix
result.z       # [0.0, 1.0, 3.0]
```

## Running scripts

Non-interactive runners for remote/HPC use (ASCII output, no progress bars):

```bash
# Timing benchmark, N = 256 … 2048
JULIA_NUM_THREADS=4 FFTW_NUM_THREADS=4 julia --project=. scripts/benchmark.jl

# Per-step pipeline benchmark for a single realization
FFTW_NUM_THREADS=4 julia --project=. scripts/benchmark_pipeline.jl

# One-time BM96 collapse-table precompute (input to ODETableBarrier)
julia --project=. scripts/build_collapse_table.jl

# Validate the BM96 ODE solver against SMT eq. (3)
julia --project=. scripts/validate_bm96_ode.jl
```

## Tests

```bash
julia --project=. test/runtests.jl
```

## Module structure

| Module | Key exports |
|--------|-------------|
| `Cosmology` | `CosmologyParams`, `planck2015`, `rho_bar_m`, `hubble_E` |
| `PowerSpectrum` | `sigma_R`, `normalize_amplitude`, `power_spectrum`, `poisson_kernel` |
| `GrowthFactor` | `growth_factor`, `delta_c` |
| `PressSchechter` | `ps_hmf`, `ps_exceedance`, `ps_hmf_box`, `ps_exceedance_box` |
| `GridField` | `generate_field`, `generate_ng_field`, `generate_fk_field`, `smooth_field_into!`, `exceedance_fraction`, `measure_skewness`, `measure_rms` |
| `MassFunction` | `compute_exceedance`, `compute_shoreline`, `mass_grid` |
| `PeakPatch` | `compute_pp`, `is_local_max26`, `bin_halo_catalog` |
| `Barrier` | `ConstantBarrier`, `STBarrier`, `DiffusingBarrier`, `DeformationBarrier`, `ESPTauBarrier`, `ODETableBarrier` |
| `EllipsoidalCollapse` | `build_collapse_table`, `t_e2_fit` |
| `NonGaussian` | `ratio_lv/mvj/grossi`, `make_fnl_tanh/step/powerlaw/gaussian`, `skewness_integrals_running`, `ratio_*_running` |

The full physics and mathematics specification is in `FRMF_project.md`.

## References

- Press & Schechter (1974)
- Bardeen, Bond, Kaiser & Szalay (1986) — BBKS transfer function
- Heath (1977) — linear growth factor integral
- LoVerde et al. (2008) — Edgeworth HMF ratio
- Matarrese, Verde & Jimenez (2000) — MVJ saddle-point formula
- Grossi et al. (2007) — all-orders PNG HMF integral
- Angulo & Pontzen (2016) — paired realizations for variance suppression
- Baldi et al. (2024, JCAP) — tanh running f_NL model and MVJ Eq. (4.1)
- Bezanson et al. (2017) — Julia: A fresh approach to numerical computing
- Frigo & Johnson (2005) — The design and implementation of FFTW3
- Rackauckas & Nie (2017) — DifferentialEquations.jl
- The HDF Group — Hierarchical Data Format version 5
- Karpathy (2026) — LLM Wiki: a pattern for building personal knowledge bases using LLMs

## Software

FRMF is implemented in the Julia programming language (Bezanson et al. 2017), making use of
FFTW (Frigo & Johnson 2005) for fast Fourier transforms, OrdinaryDiffEq.jl (Rackauckas & Nie
2017) for the ellipsoidal-collapse ODE integration, and HDF5 (The HDF Group) for data storage.
Other Julia packages used include QuadGK, LoopVectorization, SpecialFunctions, ProgressMeter,
PythonPlot and IJulia.

## AI usage

FRMF was developed with assistance from large language models. For transparency, the models and
harnesses used are recorded here:

- **Claude Opus 5** and **Claude Sonnet 4.6** (Anthropic), via **Claude Code** — used for code
  generation, refactoring, debugging, tests, documentation, and gathering related literature
  (using the [LLM Wiki](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
  pattern, Karpathy 2026) during the bulk of the project's development.
- **DeepSeek V4 Pro**, via the **OpenCode** agent harness — used for the final public-release
  preparation (accuracy tables, comparison figures, and release cleanup).

All model output was reviewed, tested, and corrected by the project author before being committed;
the models acted as coding assistants rather than as independent authors.

## License

FRMF is free software, distributed under the GNU General Public License, version 3 or (at your
option) any later version:

    Copyright (C) 2026 Sergey Pilipenko

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
