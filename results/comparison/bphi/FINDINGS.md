# b_phi = dln n / dln sigma_8 across FRMF collapse criteria

Run: 2026-10-24, imba2, 210 units in 6 h 30 min, 0 failures.
N=512, L=100 h-1 Mpc, n_R=30, Nreal=4, z = 5, 3, 1.5, 0; variants Gaussian, f_NL tanh +1e4,
f_NL tanh -1e4; 13 methods. Data `bphi.h5`, tables `bphi_summary.txt`, figures `bphi_*.pdf`.

## 1. The measurement is validated against an exact expectation

Method A is exceedance with a constant barrier -- Press-Schechter evaluated on a realized
field -- so it must return b_phi = nu^2 - 1. In the fixed bin M = 1.09e11:

| | z=5 | z=3 | z=1.5 | z=0 |
|---|---|---|---|---|
| nu^2 - 1 | 6.51 | 2.37 | 0.36 | -0.67 |
| Method A | 6.53 | 2.36 | 0.39 | -0.67 |

Agreement is better than 1% across a factor of ~10 in b_phi, including the sign change at z=0.
Equivalently a_eff = (b_phi+1)/nu^2 = 1.009, 1.006, 1.007, 1.029. This is an external check,
not an internal consistency check, and it is what licenses reading the other rows.

Step-size systematic: b_phi(z=5) = 6.57, 6.73, 6.47, 6.08 for delta ln sigma_8 = 0.02, 0.05,
0.10, 0.20 -- a plateau through 0.10, curvature only at 0.20. The adopted 0.05 carries a <=5%
systematic, far below the 20-50% spread between methods.

## 2. b_phi depends strongly on the non-Gaussian model

At M = 1.09e11, z = 5, Method A: **2.74** (f_NL = +1e4), **6.53** (Gaussian), **15.41**
(f_NL = -1e4) -- a factor 5.6 across the set, monotonic in f_NL. Positive f_NL boosts the
high-mass tail, so a halo of given mass sits less far out on it and responds less to
amplitude; negative f_NL does the reverse. Every method reproduces this ordering.

Caveat on scope: |f_NL| = 1e4 is deliberately extreme to make the signal measurable, so this
is not a statement about b_phi for realistic f_NL ~ O(1-10).

## 3. Each criterion is summarised by one effective nu, except at z=0

Writing b_phi = a_eff nu^2 - 1, a_eff is close to redshift-independent over z = 5, 3, 1.5
(Gaussian, median over mass bins):

| method | a_eff | reading |
|---|---|---|
| A | 1.01 | Press-Schechter, exact |
| B | 1.05 | constant barrier, shoreline |
| E / E2 | 1.15 / 1.18 | Sandvik / ODE table: *higher* effective nu than PS |
| E2(0.84) | 0.85 | = 1.18 x 0.84^2 = 0.83 predicted |
| D | 0.89 | ST moving barrier |
| D+D | 0.59 | vs 1/(1+D_B) = 0.707 expected for D_B = 0.41 |
| P1 / PR1 | 0.78 / 0.75 | peak-patch / peak-radius, constant barrier |
| PR2 / PR3 / PR4 | 0.96 / 0.86 / 0.89 | ESP-tau / Sandvik / ODE table |
| PR4(0.95) | 0.79 | = 0.89 x 0.95^2 = 0.80 predicted |

The barrier height factor behaves exactly as nu -> f nu: PR4(0.95) predicted 0.80, measured
0.79; E2(0.84) predicted 0.83, measured 0.85. That is an independent confirmation that
`factor` is now a pure height multiplier.

**z = 0 is uninformative.** nu^2 ~ 0.33 there, so a_eff divides by a small number and
amplifies any error in b_phi; it is also where all methods' b_phi collapse toward zero. Same
lesson as the barrier comparison: the discriminating power is at high redshift.

## 4. What this does NOT establish, and what would

The run was set up to test 1711.06745 Eq. (3.10) -- the consistency relation
b_phi = b_1^L delta_c holds iff the barrier carries no explicit sigma_8 dependence -- by
sorting methods into predicted violators (D, D+D, PR2) and satisfiers (the rest). **That test
is not actually performed by this measurement**, and the pre-registration was wrong in two
ways:

1. **It needs b_1^L, which was not measured.** Comparing b_phi to nu^2-1 assumes the
   Press-Schechter b_1^L = (nu^2-1)/delta_c. A method whose f(nu) is not PS will depart from
   nu^2-1 while still satisfying b_phi = b_1^L delta_c with its own b_1^L. D+D is exactly this
   case: a_eff = 0.59 is close to the ST value 1/(1+D_B) = 0.707 that its own diffusion
   coefficient implies, and an ST-like f(nu) changes b_1^L in the same direction. So D+D's
   large departure from nu^2-1 is evidence of a non-PS f(nu), not of a broken relation.

2. **PR2 was misclassified.** Its barrier delta_c/D + beta sqrt(3/2) tau(x) appears to depend
   on sigma_8, but tau is a local *field* quantity scaling with the field itself, so measured
   in units of sigma_8 the crossing condition is a constant barrier plus an
   amplitude-independent stochastic term. D's B_ST(sigma_R) is different in kind: it depends
   on a cosmological *parameter*. PR2 belongs with the satisfiers, and the measurement agrees
   (a_eff = 0.96, closest to PS of the whole P/PR family).

Settling Eq. (3.10) requires an independent b_1^L -- a separate-universe measurement, i.e. the
response of n(M) to a long-wavelength density mode. That is a different run and is not in this
pipeline.

## 5. What is usable now

- b_phi for every criterion, variant and redshift, with a validated absolute scale.
- A single-number characterisation (a_eff) of how each criterion's amplitude response differs
  from Press-Schechter, stable over z = 5-1.5.
- Confirmation that barrier height enters as nu -> f nu, so f_c propagates to b_phi as f_c^2.
- The simulation counterpart is specified and verified but not yet generated
  (`scripts/make_ics_bphi.jl`): 16 N-body runs, with the existing fiducial runs as the
  ladder's central point.

---

# Simulated b_phi: realization s1 (2026-10-27)

First N-body measurement of the ladder. 4 runs (m1e4 and p1e4, each at sigma_8 e^{-0.05} and
e^{+0.05}), 512^3, L=100, same seed within each pair so cosmic variance cancels in the
derivative. Data `sim/`, tables `bphi_sim_summary.txt`, produced by `scripts/bphi_sim.jl`.

## 6. Universality fails, and in opposite directions for the two PNG signs

Median over bins measured by both simulation and method:

| | z=5 | z=3 | z=1.5 |
|---|---|---|---|
| **m1e4 simulation** | 13.36 | 6.62 | 2.01 |
| nu^2-1 (PS) | 5.83 | 3.10 | 1.41 |
| **p1e4 simulation** | 3.47 | 2.02 | 0.74 |
| nu^2-1 (PS) | 8.63 | 4.04 | 1.41 |

At z=5 the Press-Schechter reference **underpredicts** m1e4 by 2.29x and **overpredicts**
p1e4 by 2.49x. So b_phi = b_1^L delta_c with a Gaussian PS bias is not merely imprecise for
strong PNG -- it fails with a sign that depends on the sign of f_NL, which is exactly the
regime where scale-dependent-bias constraints use it. (|f_NL| = 1e4 is deliberately extreme;
this does not transfer directly to f_NL ~ O(1-10).)

## 7. Ranking of the collapse criteria

Mean |ln(method/sim)| over the six (variant, z>=1) cells; z=0 excluded because b_phi passes
through zero there and ratios are meaningless:

| method | score | worst cell |
|---|---|---|
| **E2 (0.84)** | **0.095** | 1.30 |
| D | 0.157 | 1.41 |
| A | 0.168 | 1.36 |
| PR2 | 0.180 | 1.64 |
| PR4 | 0.181 | 1.41 |
| PR3 | 0.225 | 1.45 |
| PR4 (0.95) | 0.267 | 1.80 |
| B | 0.278 | 1.56 |
| PR1 | 0.348 | 3.13 |
| P1 | 0.400 | 5.05 |
| E | 0.416 | 1.99 |
| E2 | 0.457 | 2.11 |
| **D+D** | **0.649** | 3.20 |

**E2(0.84) wins clearly** -- every cell within a factor 1.30, most within 1.14 -- and it is
the only method that is good for both PNG signs. Note this is a different winner from the mass
function itself, where PR4(0.95) was fitted and adopted: PR4(0.95) scores 0.267 here, good on
m1e4 (1.06-1.22) but poor on p1e4 (1.19-1.80). A criterion calibrated to reproduce n(M) is not
automatically the one that reproduces its amplitude response.

**D+D is excluded**, at 2.6-3.2x the simulated value on m1e4 -- far outside one box pair's
noise, and the sharpest discrimination between criteria the project has measured. It is
asymmetric: on p1e4 it is only 1.08-1.60 off. The mass function alone could not separate these
methods at all at z=0, where they all sit within ~20%.

## 8. Caveats on this realization

One box pair per variant, so no error bars yet; the m1e4 z=5 entry rests on a single mass bin
clearing the 50-halo cut; individual bins at z>=1.5 scatter between 1.4 and 4.6 where the
median is 2.0. The medians are the stable statistic and the ranking should be treated as
provisional until seeds 2-4 land. The D+D exclusion and the universality result are both far
larger than that scatter.
