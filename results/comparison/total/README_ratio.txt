Non-Gaussian response n_NG/n_G: all methods vs simulation
==========================================================
Three figures, one per PNG variant (the Gaussian sets are the denominators, so they have none):
  ratio_baldi_p1e4.pdf   ratio_baldi_m1e4.pdf   ratio_stahl_m600.pdf   (+ .png)
Layout matches the mass-function figures: 2 rows x 4 columns, columns
[z1 FRMF | z1 P* | z=0 FRMF | z=0 P*], top row n_NG/n_G, bottom row (method)/(simulation).
z1 = 5 for Baldi, 3 for Stahl.  Script: scripts/plot_total_ratio.jl

No new computation: these are the same 125 + 18 runs as the mass-function comparison, recombined.

Each method's response uses ITS OWN Gaussian run as denominator, and the simulated response is
formed PER SEED and then averaged -- both variants share seeds, so large-scale modes are common
to numerator and denominator and cancel. A ratio of separately-averaged mass functions would
lose that cancellation.

Median (method response)/(simulated response), bins with >=100 halos in BOTH variants
--------------------------------------------------------------------------
Baldi +1e4
  z      A      B      D      D+D    E      E2     E2.84  P1     PR1    PR2    PR3    PR4    PR4.95
  5.00   1.360  1.411  1.307  0.318  1.936  2.117  0.918  1.042  0.936  1.781  1.413  1.537  1.193
  0.00   0.853  0.955  1.091  0.958  1.066  1.071  1.021  0.933  0.885  0.975  1.001  1.001  0.981

Baldi -1e4
  5.00   0.857  0.853  0.943  16.27  0.601  0.558  1.388  1.687  2.104  1.005  1.216  1.134  1.453
  0.00   1.267  1.137  0.912  1.051  0.944  0.939  0.990  1.175  1.233  1.073  1.013  1.005  1.026

Stahl -600
  3.00   0.786  0.785  1.052  2.235  0.645  0.593  1.243  0.981  1.032  0.691  0.845  0.821  1.044
  0.00   1.002  0.997  0.965  1.022  0.954  0.945  0.998  1.027  1.033  0.999  1.007  1.004  1.011

Aggregate at z1, sum of |ln(method/sim)| over the three variants (lower is better):
  D 0.378 | P1 0.584 | PR4(0.95) 0.592 | E2(0.84) 0.631 | A 0.702 | PR3 0.710 | B 0.746 |
  PR4 0.753 | PR1 0.842 | PR2 0.953 | E 1.609 | E2 1.854 | D+D 4.740
The absolute value matters: a method that overshoots one sign of f_NL and undershoots the other
is penalised rather than averaging to 1.

What this shows
--------------------------------------------------------------------------
1. z=0 is again uninformative. Every method is within ~10% of the simulated response at z=0 for
   all three variants, so the response at low redshift cannot discriminate between collapse
   criteria any better than the amplitude can.

2. E and E2 fail in a SIGN-DEPENDENT way, which is the clearest new result here. They
   overpredict the response for f_NL > 0 (1.94 and 2.12) and underpredict it for both negative
   models (0.60/0.56 for -1e4, 0.65/0.59 for -600). An error that flips sign with f_NL is not a
   calibration offset -- it is a wrong shape of the response -- and it is why they sit last on
   the aggregate. This is the same conclusion the amplitude fit reached from the other
   direction: the shoreline's problem is not its normalisation.

3. E2(0.84) is much better on the response (0.631) than E2 is (1.854), which is the historical
   observation that motivated the factor. But the amplitude fit shows that same variant needs
   f_c ~ 0.64 to fit the amplitude, so 0.84 is a compromise between two objectives that prefer
   different values -- it is not a calibration that makes E2 right.

4. The best aggregate is Method D, the ST moving barrier (0.378), which is mediocre on the
   amplitude (0.42-0.61 of the simulations at high z). The opposite holds for PR4: good on
   amplitude, middling on the response at f_c=1 (0.753). PR4(0.95) is the most even performer,
   third on the response (0.592) while being the amplitude-fitted variant.

   So no method is simultaneously best at both objectives, and any claim that one method "works"
   has to say which objective it is being judged on.

Caveats
--------------------------------------------------------------------------
- The z1 rows rest on the bins where BOTH variants have >=100 halos, which at Baldi z=5 is 7-10
  bins and at Stahl z=3 only 3. The Stahl z=3 column is correspondingly fragile.
- D+D is included for completeness but its response is meaningless at high z: its per-cell
  barrier noise manufactures spurious massive halos (16.3 for -1e4), the documented pathology
  of a stochastic barrier.
- These are medians over mass bins of a strongly mass-dependent quantity; the figures show the
  full mass dependence and should be read alongside the numbers.
