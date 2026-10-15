Stahl-type ICs: tabulated P(k), N=512, L=500 h-1 Mpc, f_NL_0 = -600
====================================================================
Generated 2026-10-15 on sergey@192.168.1.14. Now in ~/work/FRMF-gadget-hip/ICs/ (moved there
2026-10-15 to sit in the same pipeline imba2 uses; checksums verified across the move). The
.ini files reference their white noise by bare filename, so the two must stay side by side.
Scripts: scripts/make_ics_stahl_tab.jl, scripts/verify_ics_stahl.jl,
         scripts/make_ginnungagap_ini.sh

Files (8 x 537 MB)
--------------------------------------------------------------------------
  stahl_tab_gaussian_s{1,2,3,4}.h5          Gaussian
  stahl_tab_fnl_step_m600_s{1,2,3,4}.h5     make_fnl_step(-600.0)
  main_stahl_tab_*_s{1..4}.ini              Ginnungagap drivers (Box=500.0)

Seeds 1-4 are SHARED between the two variants and unpaired, so the Gaussian run is the matched
denominator for the NG one and large-scale modes cancel in n_NG/n_G.

The model
--------------------------------------------------------------------------
f_NL(k) = -600/(1+a) * (a + tanh((k - 0.15)/0.1)), a = 1   (Stahl et al. 2404.03244 step)
  k=0.01 -> -34.4     k=0.15 -> -300.0     k=1.0 -> -600.0      (k_Nyq = 3.22 h/Mpc)
So the non-Gaussianity is concentrated at high k and -600 is the asymptotic value, not the
value at all scales.

Tabulated P(k) -- the reason this is a new script
--------------------------------------------------------------------------
The original Stahl ICs (scripts/make_ics.jl) were deconvolved with analytic BBKS while
Ginnungagap re-applied the tabulated spectrum, so the simulations evolved
delta_hat_NG(BBKS) * sqrt(P_tab/P_BBKS) -- a BBKS bispectrum wearing a tabulated power
spectrum. These ICs deconvolve with the SAME tabulated P(k) Ginnungagap re-applies (the
template's powerSpectrumFileName is Planck_z99.dat), so the two cancel and the simulation
evolves a self-consistent PNG field. Same fix as the Baldi re-run.

Zero-padding is ON for the NG variant. Measured for this model at L=500, padded vs unpadded:
rms differs by <1e-5 and S3 by <1.3e-4 for R >= 5 h-1 Mpc, reaching ~1% only at R = 2 h-1 Mpc,
below the grid's own resolution (cell = 0.977 h-1 Mpc). So padding was not strictly needed;
it is on because it was cheap and removes the aliasing rather than bounding it.

Verification performed
--------------------------------------------------------------------------
1. Gaussian deconvolution returns unit-variance white noise: sigma = 0.99997, 1.00007,
   0.99983, 1.00006 across the four seeds. Any departure would mean generate_field and
   ng_whitenoise disagree about P(k) -- the exact failure this script exists to prevent.
   The NG files sit at 1.0015-1.0017, the small excess power from the phi^2 term.
2. Round trip from the FILE: reading the HDF5 back and re-applying sqrt(P) reproduces the
   generator's own field to max|diff|/max|field| = 6.2e-5, i.e. Float32 precision. This checks
   generation, deconvolution, write and read together.
3. The non-Gaussianity is present and has the right sign and shape. Measured S3 of the
   reconstructed field (seed 1) against FRMF's independent analytic running-F(k) prediction:

     R      sigma_R   S3 measured   S3 predicted   meas/pred   const-f_NL S3
     5.0    1.1285    -0.096675     -0.105875      0.913       -0.126683
     10.0   0.7121    -0.096605     -0.113246      0.853       -0.186909
     20.0   0.4070    -0.097078     -0.092391      1.051       -0.302915

   Agreement is 9-15%, consistent with the finite-k-grid accuracy of the analytic integral
   (~5%) plus single-realization scatter. The Gaussian field gives S3 = 0.006, 0.011, -0.012
   at the same radii, consistent with zero.

   The last column is the diagnostic that matters: a CONSTANT f_NL = -600 would give an S3
   growing in magnitude with R as sigma falls. The measurement is flat because the step model's
   F(k) drops toward low k and cancels that growth. So these files carry the step model
   specifically, not a constant-f_NL field mislabeled.

   (At R = 40 h-1 Mpc the Gaussian S3 is -0.55. That is the known noise floor, ~sqrt(15/N_eff)/
   sigma with N_eff = (L/R)^3 = 1953, i.e. ~0.45 -- so it is ~1 sigma of noise, not a signal.)

Normalization caveat
--------------------------------------------------------------------------
normalize_amplitude rescales the table to sigma_8 = 0.834; the table at face value implies
0.8417, a 0.9% gap worth ~3% in n(M) at 1e13. It cancels exactly for the Gaussian variant and
rescales the effective f_NL by <0.5% for the NG one. What matters is that Ginnungagap and the
later FRMF comparison runs agree; measure it from Ginnungagap's density field with
exploration/verify_ic_density.jl rather than assuming, as was done for the Baldi re-run.

Ginnungagap settings
--------------------------------------------------------------------------
[ICs] Box = 500.0, meshes = 512, startMesh = 512, zInit = 99
[WN]  wnStartFile = <name>.h5, wnStartType = hdf5
[files] velPrefix = g9p_<name>
powerSpectrumFileName = Planck_z99.dat
The .ini files were templated from main_baldi_gaussian_s2.ini, changing exactly those three
fields (Box, wnStartFile, velPrefix) and inheriting everything else, so they cannot silently
diverge from how the previous runs were configured. Verify the snapshot/redshift list before
launching -- it has changed between run generations before, and CLAUDE.md records that the
mapping must be reconfirmed per run, never assumed.
