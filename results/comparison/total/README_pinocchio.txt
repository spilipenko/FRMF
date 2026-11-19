PINOCCHIO re-run on the tabulated-P(k) ICs (2026-10-18)
========================================================
PINOCCHIO V5.1 on the same 24 Baldi realisations the N-body used (gaussian / +1e4 / -1e4,
seeds 1-8, tabulated ICs), binned on FRMF's mass grid: results/comparison/total/pin_mf_tab.h5.
Scripts: scripts/pinocchio/{parameter_file_tab.template, outputs_tab, run_all_tab.sh,
build_pin_mf_tab.jl}.  Runs on the minipc: ~290 s each, 24/24, zero failures.

This repeats the 2026-09-27 study, which used the pre-fix ICs. Three things were wrong there
and are corrected here.

1. ICs. The old runs used the original baldi_* white noise, whose non-Gaussian variants carry a
   BBKS-imprinted bispectrum under a tabulated power spectrum. These use baldi_tab_*, where the
   deconvolution and ginnungagap's transfer agree.

2. Cosmology -- NOT previously noticed, and it affected the old study independently of the ICs.
   The template carried Omega0 0.307115, OmegaLambda 0.692885, OmegaBaryon 0.048206,
   Hubble100 0.6777, while the Gadget runs and FRMF use 0.3175 / 0.6825 / 0.049 / 0.6711.
   Omega_m off by 3.4% and h by 1% shifts rho_bar_m, the mass-radius relation and D(z), so
   PINOCCHIO was computing a mass function for a different universe than its comparison.
   The template's own header claimed it matched the Gadget runs; it did not.

3. Spectrum normalisation. The old runs used Pk.input_z0.dat at sigma_8 = 0.8288. The tabulated
   ICs were made with modelSigma8 = 0.834 (the ginnungagap .ini), so the spectrum is now
   Planck_z99 normalised to 0.834 at z=0. Verified three ways: FRMF gives 0.83400, an
   independent trapezoid integral of the written file 0.83403, and PINOCCHIO itself reports
   "Normalization of the provided P(k): Sigma8=0.834003".

Two setup traps worth recording: PINOCCHIO reads parameter lines into a 100-character buffer
(SBLENGTH) and skips a line only if its FIRST token starts with # or %, so a 100-char
ExternalKDensityFile path was truncated and the leftover "s" parsed as a tag ("Tag s is
unknown") -- fixed with a relative path. And the spectrum file is read with fscanf(" %lg %lg "),
which stops at the first non-numeric line, so a # header silently yields zero rows.

A fourth error was mine: the first attempt wrote catalogues at the ORIGINAL snapshot redshifts
(4.3852, 3.1429, 1.4513) rather than the tabulated runs' (4.99898, 2.99992, 1.49935). Only z=0
coincided and z=5 was off by 10% in (1+z). Redone with outputs_tab; build_pin_mf_tab.jl now
asserts the match rather than assuming it.

Gaussian mass function, PINOCCHIO / N-body
--------------------------------------------------------------------------
  variant     z=5     z=3     z=1.5   z=0
  gaussian    1.474   1.199   1.024   0.979
  +1e4        0.866   0.770   0.793   0.915
  -1e4        2.472   2.607   1.825   1.070

PINOCCHIO reproduces the Gaussian mass function to 2% at z=0 and 2% at z=1.5 -- its usual
accuracy -- but overpredicts by 20% at z=3 and 47% at z=5. For comparison the peak-radius
ODE-table method (pp x odetable) gives 0.67 at z=5 and 0.95 at z=0 on the same bins.

Non-Gaussian response, (method response)/(simulated response), paired per seed
--------------------------------------------------------------------------
  variant   z=5     z=3     z=1.5   z=0
  +1e4      0.592   0.650   0.749   0.952
  -1e4      1.771   2.179   1.728   1.127

The 2026-09-27 claim was that the high-mass response is INVERTED. That claim survives the
corrections, but only at low redshift, and the picture is now sharper:

  at z=5 the sign is RIGHT and the magnitude too weak. Response vs mass, +1e4:
     simulation 3.1 -> 7.6 across the grid, PINOCCHIO 2.0 -> 3.2 (both rising, both > 1)
     and for -1e4 simulation 0.067 -> 0.25, PINOCCHIO 0.112 -> 0.071 (both strongly < 1).

  at z=1.5 the sign is WRONG, exactly as reported at z=1.45. +1e4:
     simulation 1.12 -> 1.28 -> 1.08 (an enhancement at every mass)
     PINOCCHIO  0.92 -> 0.98 -> 0.76 (a suppression at every mass)
     and -1e4 inverts the other way: simulation 0.74 -> 0.87, PINOCCHIO 1.18 -> 1.68.

So the inversion is not an artifact of the old ICs, the old cosmology or the old normalisation:
with all three fixed it is still there at z <= 1.5. What the corrections do change is the
high-redshift behaviour, where PINOCCHIO now gets the sign right and merely underestimates the
response by about a factor two in ln.

Where PINOCCHIO sits among the methods
--------------------------------------------------------------------------
Mean |ln(method/simulation)| of the response at z1 (lower is better; PINOCCHIO covers only the
two Baldi variants, so the MEAN is used rather than a sum, which would flatter it). The FRMF
side is now the 3 x 6 grid (see README_ratio.txt for the full table):

  pp_deformation 0.237 | shoreline_constant 0.249 | pp_odetable 0.251 | pp_constant 0.281 |
  pp_esptau 0.318 | LV 0.394 | pp_st 0.421 | exceedance_deformation 0.513 |
  shoreline_deformation 0.536 | PINOCCHIO 0.550 | exceedance_odetable 0.596 |
  shoreline_odetable 0.618 | Grossi 0.629 | exceedance_esptau 0.735 | shoreline_esptau 0.753 |
  exceedance_diffusing 0.957 | shoreline_diffusing 1.580 | pp_diffusing 1.703 | MVJ 3.896

PINOCCHIO is mid-table, close to the shoreline deformation method and the Grossi formula, and
well behind the peak-radius methods. It is ~100x faster than the N-body end to end, which is its
purpose; for the non-Gaussian response at these |f_NL| it is not competitive with peak-radius.

Caveats
--------------------------------------------------------------------------
- Baldi box only; PINOCCHIO was not run for the Stahl L=500 set.
- MinHaloMass = 10 particles, so the lowest bins of the grid are near PINOCCHIO's own
  resolution limit.
- |f_NL| = 1e4 is far outside the regime PINOCCHIO's fragmentation model was calibrated in;
  the Gaussian comparison is the fair test of the code, the response is a test of the model.
