Best barrier height factor f_c for pp x odetable and shoreline x odetable, fitted to the mass-function amplitude
=====================================================================================
97 FRMF runs on imba2. f_c nodes: 0.80, 0.90, 0.95, 1.00, 1.10 for pp x odetable; 0.60, 0.70, 0.80,
0.84, 0.90, 1.00, 1.10 for shoreline x odetable (1.00 and 0.84 reused from results/comparison/total).
Same geometry, seeds, n_R=30, tabulated P(k) and IC models as the main comparison.

Data: fit_fc.h5, parts/   Plot: fit_fc.pdf (+ .png)
Scripts: scripts/fc_scan.jl, run_fc_scan.sh, fit_fc.jl, plot_fit_fc.jl

The question
--------------------------------------------------------------------------
shoreline x odetable is known to need f_c ~ 0.84 to be acceptable. That number is the Sheth-Mo-Tormen
calibration sqrt(a) = sqrt(0.707) = 0.8408, which SMT introduced as a fit to simulations
because an ellipsoidal barrier is always >= spherical and an uncalibrated ellipsoidal threshold
therefore yields too few halos. BM96 collapse is also ellipsoidal but was never calibrated this
way, and was never tested at low mass or high redshift. So: does the peak-radius machinery need
a smaller correction than the shoreline, i.e. does pp x odetable's best f_c sit closer to 1?

f_c is a pure barrier height multiplier, B = f_c*(Delta_c/D)*T(u,s), exactly f_c at every cell
and redshift (fixed 2026-10-17). Fitting under the older convention, which also rescaled the
shape coordinates, would have absorbed an artifact and not been comparable with SMT's number.

Metric
--------------------------------------------------------------------------
r_i(f_c) = ln(n_method,i(f_c)/n_sim,i);  chi2 = sum_i r_i^2/sigma_i^2, with sigma_i^2 the
quadrature sum of: simulation box-to-box standard error, simulation Poisson, FRMF realization
scatter, FRMF Poisson, and the interpolation error. ln n is interpolated quadratically in ln f_c
from the computed nodes; chi2 is then formed analytically, NOT interpolated.

No ad-hoc redshift weighting is applied, and none is needed: inverse-variance chi2 already
weights each bin by its response to f_c, so insensitive bins cannot pull the fit. Measured from
the shoreline x odetable f=1.0/f=0.84 pair, Baldi z=0 carries the most bins (20) and 0.3% of the constraining power.

Cuts: N_sim >= 100 halos per bin, N_FRMF >= 50, M >= 3*M_min (the resolution floor measured in
the N=1024 test), at least half the boxes occupied.

Interpolation accuracy was validated against an independent computed point -- the real shoreline x odetable (f_c=0.84)
runs, predicted from the 0.80/0.90/1.00/1.10 nodes: median per-bin error 2.3% at z=3, 0.67% at
z=1.5, 0.35% at z=0, against per-bin sigma of 1.2-7.3%. pp x odetable's minimum was then recomputed at
f_c=0.95 and shoreline x odetable's bracketed down to 0.60, so neither headline rests on extrapolation.

Result
--------------------------------------------------------------------------
set     variant   z      bins   pp x odetable f_c (chi2/dof)   shoreline x odetable f_c (chi2/dof)
baldi   gaussian  5.00   5      0.957 (0.3)          0.766 (0.3)
baldi   gaussian  3.00   9      0.946 (2.6)          0.674 (5.3)
baldi   gaussian  1.50   13     0.933 (4.7)          0.600 (48.1)
baldi   gaussian  0.00   17     0.975 (21.7)         0.600 (155.1)
baldi   p1e4      5.00   7      1.034 (2.4)          0.674 (16.6)
baldi   p1e4      3.00   10     1.008 (8.3)          0.600 (67.4)
baldi   p1e4      1.50   13     0.977 (16.9)         0.600 (255.3)
baldi   p1e4      0.00   17     1.144* (14.6)        0.643 (229.6)
baldi   m1e4      3.00   7      0.896 (1.1)          0.777 (0.3)
baldi   m1e4      1.50   13     0.916 (3.6)          0.707 (0.8)
baldi   m1e4      0.00   17     0.912 (6.2)          0.600 (52.1)
stahl   gaussian  1.50   5      0.978 (1.8)          0.713 (3.8)
stahl   gaussian  0.00   10     0.832 (129.7)        0.600 (413.3)
stahl   m600      1.50   4      0.977 (1.6)          0.736 (2.9)
stahl   m600      0.00   10     0.834 (120.2)        0.600 (385.7)
(* minimum outside the computed node range. shoreline x odetable values of exactly 0.600 are AT the lowest
computed node, i.e. chi2 was still falling there.)

  pp x odetable  global f_c = 0.948,  median 0.957, spread 0.832-1.144,  z>1: 0.967,  z<=1: 0.912
  shoreline x odetable   global f_c = 0.600,  median 0.643, spread 0.600-0.777,  z>1: 0.691,  z<=1: 0.600

The hypothesis is confirmed, and more strongly than expected
--------------------------------------------------------------------------
1. pp x odetable needs f_c = 0.95 +- 0.06, i.e. a 5% barrier reduction, not SMT's 16%. Several subsets sit
   on top of 1.0 (Baldi +1e4 at z=5 and z=3 give 1.034 and 1.008), and the requirement is nearly
   redshift-independent: 0.967 for z>1 against 0.912 for z<=1. So the BM96 ellipsoidal barrier
   inside the peak-radius machinery needs little or no SMT-style calibration, which is the
   expected behaviour if the calibration was compensating the shoreline rather than the collapse
   criterion.

2. shoreline x odetable does not merely need a different factor -- it needs MORE correction than 0.84 (median
   0.643), and no single value works at all. chi2/dof at the optimum is 48-413 at z <= 1.5
   against 0.3-8.3 for pp x odetable over the same bins. Evaluated at its own fitted f_c = 0.60, shoreline x odetable
   overshoots badly at high redshift and still undershoots at z=0:

     ratio to simulation at the fitted factor (median over fitted bins)
     set/variant/z            pp x odetable (f_c=0.95)   shoreline x odetable (f_c=0.60)
     baldi gaussian z=5       1.082            4.219
     baldi gaussian z=0       0.980            0.743
     baldi m1e4    z=3        0.615            4.679
     stahl gaussian z=1.5     1.285            2.976
     stahl gaussian z=0       0.876            0.709

   A factor low enough to lift shoreline x odetable's z=0 amplitude inflates its high-z amplitude by 3-5x. The
   shoreline's error is therefore in the SHAPE of the mass function, not its normalisation, and
   an amplitude rescale cannot repair it. This is why "0.84 makes shoreline x odetable acceptable" was always a
   weak claim: it was calibrated over a narrower range of mass and redshift than this.

3. pp x odetable at f_c = 0.95 is within 10% of the simulations in 9 of 15 subsets and within 30% in 12,
   from a single global parameter.

Caveats
--------------------------------------------------------------------------
- chi2/dof > 1 everywhere, so the formal error on f_c is meaningless: bins are correlated
  (peak-patch masses are quantised by the filter grid) and no method fits perfectly at any f_c.
  The quoted uncertainty is the spread across subsets, which is the honest one.
- Stahl z=0 is the outlier pulling pp x odetable's global value down (0.832-0.834, chi2/dof ~120-130).
  Dropping those two subsets tightens pp x odetable's spread to 0.896-1.144 and raises the median to
  0.967. That subset sat at only 0.70 of the simulation at f_c=1, which may be the L=500 box's
  resolution and halo-definition difference rather than the barrier -- the N=1024 test showed
  N=512 is 9-11% high near M_min and the Stahl grid starts at 9.3e12.
- The z=5 rows rest on 5-7 bins after the cuts; Baldi m1e4 at z=5 drops out entirely.
- Amplitude objective only. The non-Gaussian response (n_NG/n_G) was NOT fitted and may prefer a
  different f_c -- shoreline x odetable (f_c=0.84) previously matched the z=5 response to ~1% while delivering 0.39 of
  the Gaussian amplitude, so the two objectives are known to disagree for the shoreline.

pp x odetable (f_c=0.95) added to the total comparison plots (2026-10-17)
--------------------------------------------------------------------------
The fitted variant is now a curve in all five results/comparison/total figures, read straight
from parts/ here rather than copied into the total/ collection so there is one copy of those
runs. Median ratios to the simulation, on the plots' own looser bin selection (>=50 simulated
halos, NO resolution-floor cut):

  case                 pp x odetable (f_c=1)   pp x odetable (f_c=0.95)
  Baldi gaussian z=5   0.671         0.905
  Baldi gaussian z=0   0.953         0.986
  Baldi +1e4    z=5    1.175         1.406
  Baldi -1e4    z=5    0.745         1.469
  Stahl gaussian z=3   0.756         1.585
  Stahl gaussian z=0   0.704         0.771
  Stahl -600     z=3   0.653         1.651
  Stahl -600     z=0   0.709         0.774

Two of these look much worse than the fit implies, and the reason is that they were barely in
the fit at all. The resolution floor (M >= 3*M_min) removes EVERY Stahl z>=3 bin -- at L=500,
M_min is already 9.28e12 and the z=3 mass function reaches only ~7x it -- and every Baldi m1e4
z=5 bin. So pp x odetable (f_c=0.95) at Stahl z=3 is an out-of-sample prediction, and it overshoots.

The overshoot is NOT a low-mass resolution artifact; it spans the range. Stahl gaussian z=3,
pp x odetable (f_c=0.95)/simulation bin by bin:

  M           sim halos   ratio   M/M_min   passed the fit cuts?
  9.280e+12   3210        0.508   1.00      no (below the floor)
  1.368e+13   1166        1.582   1.47      no (below the floor)
  2.018e+13   391         1.588   2.17      no (below the floor)
  2.975e+13   99          1.758   3.21      no (99 halos, one short of 100)
  4.386e+13   12          2.125   4.73      no
  6.467e+13   3           0.750   6.97      no

Relaxing the floor to 1.5*M_min admits one Stahl z=3 bin, and it prefers f_c = 0.982 -- the same
direction as the overshoot, but a single bin constrains nothing.

Robustness of the global value to that cut:
  M >= 3.0*M_min   pp x odetable 0.948 (median 0.957, 157 bins, chi2/dof 43.9)   shoreline x odetable 0.600
  M >= 1.5*M_min   pp x odetable 0.944 (median 0.971, 175 bins, chi2/dof 67.4)   shoreline x odetable 0.600
  M >= 1.0*M_min   pp x odetable 0.898 (median 0.908, 211 bins, chi2/dof 505)    shoreline x odetable 0.600
The first two agree to 0.03, so the headline is robust. Removing the floor entirely drags f_c
down and inflates chi2/dof by an order of magnitude, which is the known N=512 resolution bias
(9-11% high near M_min, from the N=1024 test) entering the fit -- those bins should stay out.
shoreline x odetable is pinned at the lowest computed node regardless of the cut.

So the honest statement is: f_c = 0.95 +- 0.06 from the well-sampled data (z <= 3 for Baldi,
z <= 1.5 for Stahl), and the highest-redshift Stahl data -- too sparse to fit -- prefers a
slightly higher value and is overshot by ~1.6x at the global one. Settling that needs either a
smaller Stahl box or many more Stahl realizations, not a different f_c.
