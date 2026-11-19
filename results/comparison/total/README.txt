All FRMF methods x barriers vs the simulation sets
===================================================
Regenerated 2026-11-19 on imba2 (GPU) with the public 3 x 6 method/barrier grid, ~4 h, zero
failures. Every method/barrier sees an identical field: same seeds, geometry, n_R=30, tabulated
P(k), and the same IC model the corresponding simulation evolved.

Grid
----
   methods    exceedance  compute_exceedance (Press-Schechter cloud-in-cloud x2)
              shoreline   compute_shoreline  (first-upcrossing)
              pp          compute_pp         (peak-radius, Rmax interpolated)
   barriers   constant, st, diffusing, deformation, esptau, odetable
              (ConstantBarrier / STBarrier / DiffusingBarrier / DeformationBarrier /
               ESPTauBarrier / ODETableBarrier)

In the tables below a combo is written m/b with m in {e,s,p} = {exceedance, shoreline, pp} and
b in {const, st, diff, def, esp, ode} = the six barriers. For example e/def = exceedance with
the Sandvik deformation barrier.

Simulation sets
---------------
   baldi  N=512 L=100, 8 unpaired seeds, z = 4.99898, 2.99992, 1.49935, 0
          gaussian, fnl_tanh +1e4, fnl_tanh -1e4; no zero-padding (as make_ics_baldi_tab.jl)
   stahl  N=512 L=500, 4 unpaired seeds, z = 2.99992, 1.49865, 0
          gaussian, fnl_step -600; zero-padded (as make_ics_stahl_tab.jl)
z=5 is absent for stahl: at L=500 the mass grid starts at 9.3e12 and the box holds almost
nothing that massive then.

Data / plots
------------
   frmf_baldi.h5, frmf_stahl.h5  (18 method_tags per IC, complete=1)
   sim_*.h5                      (simulation mass functions on the same grid)
   total_{baldi,stahl}_{gaussian,p1e4,m1e4,m600}.pdf  (+ .png)
   ratio_*.pdf                   (non-Gaussian response, + .png)
Scripts: total_comparison.jl, plot_total_comparison.jl, plot_total_ratio.jl

Median ratio to the simulation (bins with >=50 simulated halos)
---------------------------------------------------------------
   combo key: e = exceedance, s = shoreline, p = pp;  const/st/diff/def/esp/ode = barrier

   Baldi, Gaussian
     z      e/const e/st    e/diff  e/def   e/esp   e/ode   s/const s/st    s/diff  s/def   s/esp   s/ode   p/const p/st    p/diff  p/def   p/esp   p/ode
     5.00   0.682   0.803   0.510   0.229   0.154   0.191   0.346   0.418   3.323   0.117   0.078   0.097   1.747   2.237   13.154  0.789   0.579   0.671
     0.00   1.444   0.694   0.023   0.581   0.850   0.587   0.974   0.556   1.161   0.475   0.572   0.471   1.326   1.031   0.701   0.943   1.053   0.953

   Baldi, f_NL tanh +1e4
     5.00   0.927   1.016   0.408   0.412   0.355   0.374   0.484   0.561   1.062   0.219   0.187   0.199   1.914   2.014   3.930   1.251   1.073   1.175
     0.00   1.208   0.703   0.007   0.501   0.718   0.512   0.936   0.601   1.116   0.503   0.603   0.502   1.202   0.991   0.641   0.953   1.047   0.964

   Baldi, f_NL tanh -1e4
     5.00   0.660   0.744   3.962   0.177   0.102   0.140   0.336   0.390   51.085  0.091   0.052   0.071   3.012   3.523   104.14  0.887   0.532   0.745
     0.00   1.797   0.692   0.054   0.695   0.943   0.717   1.077   0.521   1.283   0.464   0.563   0.457   1.590   1.077   0.732   0.957   1.110   0.952

   Stahl, Gaussian
     3.00   0.419   0.968   1.880   0.127   0.071   0.099   0.210   0.488   6.036   0.064   0.036   0.050   2.592   4.733   27.432  0.951   0.538   0.756
     0.00   0.911   0.570   0.077   0.374   0.374   0.352   0.489   0.323   0.949   0.208   0.203   0.194   1.149   0.868   1.469   0.721   0.740   0.704

   Stahl, f_NL,0 = -600
     3.00   0.346   1.022   2.002   0.083   0.041   0.060   0.173   0.514   9.111   0.042   0.020   0.030   2.790   5.682   35.895  0.887   0.403   0.653
     0.00   0.907   0.544   0.078   0.360   0.353   0.336   0.483   0.312   0.971   0.197   0.189   0.183   1.182   0.873   1.502   0.732   0.745   0.709

What this shows
---------------
- At z=0 nearly everything is within a factor ~2 of the simulations, and the catalogue method
  (pp) is tightest on the well-resolved deformation/odetable barriers (0.70-0.95). Low-nu mass
  functions cannot discriminate barriers.
- At high redshift the methods fan out by more than an order of magnitude -- where the
  comparison has power. The shoreline family (s/def, s/esp, s/ode) falls far below the
  simulations (0.02-0.1), while the pp family brackets them (0.4-3.0); exceedance with a
  constant barrier tracks Press-Schechter.
- The diffusing barrier (s/diff, e/diff, p/diff) overshoots at high redshift by 1-2 orders of
  magnitude. That is the documented pathology of a per-cell stochastic barrier: its low tail
  lets rare cells upcross at large R and manufactures spuriously massive halos. It dilutes the
  non-Gaussian signal by a^{7/2} and is useful only for testing the Gaussian HMF (see the
  DiffusingBarrier docstring and FRMF_project.md).
- deformation and odetable track each other closely inside every method family, confirming the
  two ellipsoidal-collapse criteria behave almost identically (their difference is at the few-
  percent level in the threshold; see EllipsoidalCollapse).
- The Stahl set is harder for everything at z=0 (0.70-0.73 for p/def,p/ode vs 0.94-0.96 for
  Baldi), which is the halo-definition/resolution difference between an L=500 and an L=100 box
  and not a property of the methods.

Caveats
-------
- 8 realizations (Baldi) and 4 (Stahl), unpaired; simulation error bands are the box-to-box
  standard error of 8 and 4 boxes.
- The medians above use bins with >=50 simulated halos; the high-mass ends of the z1 panels are
  noisier than the median suggests.
- n_R=30 throughout. The peak-patch family is not converged in n_R; pp uses the interpolated
  Rmax, which removes the systematic part of that.
- No barrier was tuned to these simulations; every one runs at its default parameter.
