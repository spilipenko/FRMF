Non-Gaussian response n_NG/n_G: 3 x 6 method/barrier grid vs simulation
=========================================================================
Regenerated 2026-11-19. Three figures, one per PNG variant (the Gaussian sets are the
denominators, so they have none): ratio_baldi_p1e4.pdf, ratio_baldi_m1e4.pdf,
ratio_stahl_m600.pdf (+ .png). Script: scripts/plot_total_ratio.jl.

Layout matches the mass-function figures: 4 rows x 3 columns (rows: response and its ratio to
the simulated response at z1/z0; columns: exceedance / shoreline / pp), six barrier curves
colour-coded per panel.

No new computation: these are the same runs as the mass-function comparison (168 units),
recombined. Each method's response uses ITS OWN Gaussian run as denominator, and the simulated
response is formed PER SEED and then averaged -- both variants share seeds, so large-scale modes
are common to numerator and denominator and cancel. A ratio of separately-averaged mass
functions would lose that cancellation.

Aggregate at z1: mean |ln(combo/sim)| over the three PNG variants (lower is better)
-----------------------------------------------------------------------------------
   pp_deformation 0.237    pp_constant 0.281     exceedance_deformation 0.513
   shoreline_constant 0.249  pp_esptau 0.318     shoreline_deformation 0.536
   pp_odetable 0.251      pp_st 0.421           exceedance_odetable 0.596
                                                shoreline_odetable 0.618
                                                exceedance_esptau 0.735
                                                shoreline_esptau 0.753
                                                exceedance_diffusing 0.957
                                                shoreline_diffusing 1.580
                                                pp_diffusing 1.703
   (analytic: LV 0.394, Grossi 0.629, MVJ 3.896)

What this shows
---------------
- The peak-radius method (pp) with the deformation/odetable barriers reproduces the simulated
  non-Gaussian response best (mean |ln| ~ 0.24), followed closely by the shoreline/exceedance
  with constant and deformation barriers.
- The diffusing barrier again fails the response by a large margin (1.0-1.7), the same
  a^{7/2} signal dilution documented in the mass-function README -- the per-cell barrier noise
  washes out the small f_NL modulation of the tail.
- The perturbative analytic predictions (LV/MVJ/Grossi) are evaluated through a guard: for
  |f_NL| = 1e4 at high z the Edgeworth expansion parameter |S_3|*sigma/D(z) exceeds its
  validity range, and the formulas return negative or absurd ratios that are dropped rather
  than plotted (see plot_total_ratio.jl).
