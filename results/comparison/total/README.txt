All FRMF methods vs all current simulation sets
================================================
125 FRMF runs on imba2 (GPU), ~6 h, zero failures. Everything recomputed from scratch rather
than reused, so every method sees an identical field: same seeds, geometry, n_R=30, tabulated
P(k), and the same IC model the corresponding simulation evolved.

Data:  frmf_baldi.h5, frmf_stahl.h5 (+ parts/ for the per-unit files)
       sim_*.h5 (simulation mass functions, binned on the same grid)
Plots: total_{baldi,stahl}_{gaussian,p1e4,m1e4,m600}.pdf (+ .png)
Scripts: scripts/total_comparison.jl, run_total_comparison.sh, plot_total_comparison.jl

Methods (12)
--------------------------------------------------------------------------
  A        exceedance,  constant barrier        compute_frmf(shoreline=false)
  B        shoreline,   constant barrier        ConstantBarrier()
  D        shoreline,   ST moving barrier       STBarrier()
  D+D      shoreline,   diffusing barrier       DiffusingBarrier()   (D_B = 0.41)
  E        shoreline,   Sandvik deformation     DeformationBarrier(1.0)
  E2       shoreline,   BM96 ODE table          ODETableBarrier(1.0)
  E2(0.84) shoreline,   rescaled ODE table      ODETableBarrier(0.84)
  P1       peak-patch,  constant barrier        compute_pp
  PR1-PR4  peak-radius, constant / ESPtau / Sandvik / ODE-table   compute_pr, Rmax interpolated

Simulation sets
--------------------------------------------------------------------------
  baldi  N=512 L=100, 8 unpaired seeds, z = 4.99898, 2.99992, 1.49935, 0
         gaussian, fnl_tanh +1e4, fnl_tanh -1e4; no zero-padding (as the ICs were made)
  stahl  N=512 L=500, 4 unpaired seeds, z = 2.99992, 1.49865, 0
         gaussian, fnl_step -600; zero-padded (as the ICs were made)
z=5 is absent for stahl: at L=500 the mass grid starts at 9.3e12 and the box holds almost
nothing that massive then (see ../stahl_sim_mf_summary.txt).

Median ratio to the simulation (bins with >=50 simulated halos)
--------------------------------------------------------------------------
D and D+D below are POST-FIX (2026-10-17); see the next section.

Baldi, Gaussian
  z      A      B      D      D+D     E      E2     E2.84  P1     PR1    PR2    PR3    PR4
  5.00   0.682  0.346  0.418  3.323   0.117  0.097  0.417  1.250  1.747  0.579  0.789  0.671
  0.00   1.444  0.974  0.556  1.161   0.475  0.471  0.504  1.074  1.326  1.053  0.943  0.953

Baldi, f_NL tanh +1e4
  5.00   0.927  0.484  0.561  1.062   0.219  0.199  0.414  1.423  1.914  1.073  1.251  1.175
  0.00   1.208  0.936  0.601  1.116   0.503  0.502  0.524  1.018  1.202  1.047  0.953  0.964

Baldi, f_NL tanh -1e4
  5.00   0.660  0.336  0.390  51.09   0.091  0.071  0.607  1.983  3.012  0.532  0.887  0.745
  0.00   1.797  1.077  0.521  1.283   0.464  0.457  0.506  1.273  1.590  1.110  0.957  0.952

Stahl, Gaussian
  3.00   0.419  0.210  0.488  6.036   0.064  0.050  0.494  1.404  2.592  0.538  0.951  0.756
  0.00   0.911  0.489  0.323  0.949   0.208  0.194  0.300  0.966  1.149  0.740  0.721  0.704

Stahl, f_NL,0 = -600
  3.00   0.346  0.173  0.514  9.111   0.042  0.030  0.596  1.419  2.790  0.403  0.887  0.653
  0.00   0.907  0.483  0.312  0.971   0.197  0.183  0.297  0.992  1.182  0.745  0.732  0.709

Methods D and D+D: a redshift-scaling bug, found and fixed
--------------------------------------------------------------------------
As first run, D collapsed to ~0 at high redshift and D+D overshot by 1-2 orders of magnitude:

  case                 D before   D after    D+D before  D+D after
  Baldi gaussian z=5   0.000      0.418      17.73       3.323
  Baldi +1e4    z=5    0.013      0.561       4.183      1.062
  Baldi -1e4    z=5    0.000      0.390     205.7       51.09
  Stahl gaussian z=3   0.003      0.488      92.08       6.036
  Stahl -600     z=3   0.000      0.514     101.9        9.111
  (every z=0 value is unchanged, as the fix is the identity at z=0)

Cause. compute_frmf treated a spatially uniform barrier as "value at z=0, divided by D(z)",
which is correct only for a CONSTANT barrier. The ST barrier
    B_ST(s) = sqrt(a) dc [1 + b (s/(a dc^2))^c]
carries delta_c inside the bracket, so rescaling the whole z=0 expression also rescales that
term. The consistent form evaluates it at dc(z) = Delta_c/D(z) throughout. Measured
implemented/consistent: 1.73 at z=5, 1.60 at z=3, 1.000 at z=0 -- which is why the error hid.
The diffusing barrier failed the same way from the other side: it was drawn around 1.686 and
then divided by D(z), inflating the per-cell SCATTER by 1/D(z) = 4.8 at z=5 as well as the mean.

Fix. STBarrier and DiffusingBarrier now return `nothing` from compute_step! and implement
compute_threshold!(b, i, sigma_arr, R, Dz) -- the mechanism already used by the deformation and
ODE-table barriers for exactly this reason. ST evaluates `st_barrier_z(s, Dz)` at dc(z);
the diffusing barrier accumulates the walk alone and adds dc(z) at threshold time, leaving the
scatter unscaled. compute_frmf / compute_pp / compute_pr were extended to accept a scalar from
compute_threshold!, so a uniform-but-z-dependent barrier needs no N^3 array.

Verification: the growth-consistency test. n(M) at redshift z with sigma_8 must equal n(M) at
z=0 in a cosmology with sigma_8 -> sigma_8*D(z), since the seed fixes the white noise and the
z=0 field is then exactly D times the z field. Before the fix D failed (median off by 6.6x,
max relative difference 1.0) and D+D failed badly (max 1.4e3). After the fix all seven
compute_frmf methods -- A, B, D, D+D, E, E2, E2(0.84) -- agree BIT-FOR-BIT, max relative
difference 0.00e+00. A, B, E and E2 passed both before and after, confirming the change touched
only what it should. The test is now in test/runtests.jl alongside the P1-PR4 version, with a
sensitivity check (sigma_8*D^2 must break the match) so it cannot pass vacuously.

What is NOT fixed, because it is not a bug. D+D still overshoots at high redshift (3.3x on
Baldi Gaussian at z=5, 51x on -1e4) and the excess GROWS with mass. That is the documented
pathology of a per-cell stochastic barrier, not a scaling error: the low tail of the barrier
distribution lets rare cells upcross at large R and manufactures spuriously massive halos, and
the effect is worst where delta_c(z) is large compared with the walk's scatter. FRMF_project.md
Sec 3.3.2 and the DiffusingBarrier docstring both already warn that this barrier dilutes the
non-Gaussian signal by a^{7/2} and is "useful for testing the Gaussian HMF; not recommended for
n_NG/n_G". The growth test now certifies its redshift scaling; it says nothing about whether
the model is a good one, and at high nu it is not.

What the rest shows
--------------------------------------------------------------------------
- At z=0 nearly everything is within a factor ~2 of the simulations, and the catalogue methods
  are tightest: PR3/PR4 land at 0.94-0.96 on Baldi and 0.70-0.73 on Stahl, P1 at 0.97-1.27.
  Consistent with the earlier finding that low-nu mass functions cannot discriminate barriers.
- At high redshift the methods fan out by more than an order of magnitude, which is where the
  comparison has power. The shoreline family (B, E, E2) falls far below the simulations
  (0.03-0.5), while the peak-patch/peak-radius family brackets them (0.4-3.0).
- E and E2 track each other closely everywhere (0.117/0.097 at Baldi z=5, 0.475/0.471 at z=0),
  confirming the two collapse criteria behave almost identically inside the shoreline.
  E2(0.84) is the clear improvement at high z (0.417 vs 0.097) and makes little difference at
  z=0 -- the nu^2 sensitivity result again.
- PR1 is systematically the highest of the catalogue methods and PR2 the lowest; PR3 and PR4
  sit close together, as the earlier P3/P4 comparison found.
- The Stahl set is harder for everything at z=0 (0.70-0.73 for PR3/PR4 vs 0.94-0.96 for Baldi),
  which is the halo-definition/resolution difference between an L=500 and an L=100 box and not
  a property of the methods.

Caveats
--------------------------------------------------------------------------
- 8 realizations (Baldi) and 4 (Stahl), unpaired; simulation error bands are the box-to-box
  standard error of 8 and 4 boxes respectively.
- The medians above use bins with >=50 simulated halos; the high-mass ends of the z1 panels are
  noisier than the median suggests.
- n_R=30 throughout. The peak-patch family is not converged in n_R (see
  ../nr_convergence_pr4_summary.txt); PR* use the interpolated Rmax, which removes the
  systematic part of that.
- No attempt was made to tune any barrier to these simulations; every method runs at its
  default except E2(0.84), which is included precisely as the tuned variant.
