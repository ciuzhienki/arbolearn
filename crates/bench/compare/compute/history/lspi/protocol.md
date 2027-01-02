# LSPI on partly observed decisions

This is a development screen for spending a subsequent H14 retraining budget.
No existing observations, training runs or seeds enter it. No API or training
default changes. Freeze this protocol and the SHA-256 commitment to the seed
file first. Freeze the sampler, worker, scorer, review and tests before the
first draw. Publish the root after all training outputs have been sealed.

## Matched histories

Use 32 independent histories per task in order recovery, throughput. A seed file
contains 64 lowercase hexadecimal characters and a line feed. Each stream is
SHAKE256 of ASCII lspi/1/{roothex}/{task}/{index}/{role}, with decimal indices
0 through 31. For a draw below n, read successive little-endian u64 words,
reject words at least floor(2^64 / n) n and return the remainder modulo n.
Permutations use Fisher–Yates with descending final position and uniform draws
including that position.

* The layout stream chooses 1 or 7 in that order with equal probability. Sort
  it with 0, 2, 6, 8. For anchor k, x is its sorted entry divided by 8.
  State i = 6k + 2t + s uses stages t = 0, 1, 2 and condition s = 0, 1.
* The stop stream selects 252 + draw(84) and 504 + draw(168) sweeps. Each
  sweep observes each i once in increasing order. The learner receives a stop
  marker only after the sweep. Retain counts through the second stop. Refit
  from the same initialization at each stop, including both fits in costs.
* The mask stream shuffles five anchors then three actions independently for
  each stratum 2t + s in increasing order. At shuffled anchor position k'
  use the action at shuffled position (k' + u) mod 3. The primary history
  has u = 0. A coverage diagnostic cycles u = 0, 1 starting with 0. Reuse
  layout, stops and outcome number m at each (i,a) across these two histories.
  All three actions remain legal. No additional interaction is available.
* In stream draw/{i}/{a} sample y = 1 iff the draw below the reduced
  denominator is below the numerator of p. The successor at t < 2 has the
  same x, stage t + 1 and condition y. Stage 2 ends after its payoff. Recovery
  uses p = 1 − (1 − (.50 + .35s)/(1 + 2x²)) .6^a and pays y − .18a.
  Throughput uses p = (.60 + .30s)/(1 + x)^a and pays
  .16a − .06[a=2] + .20s − .25(1 − y)(1 + t). Use discount .95 throughout.
  Only the sampler and evaluators have these laws.

## Readouts

Use the lowest action within 1e−10 of the maximum at every decision. Use the
observed counts, sums of rewards in cents and counts of live successors.
For each action the linear models have separate copies of the six features
(1, X, S, T, XS, XT) with X = 2x − 1, S = 2s − 1 and T = t − 1. This shares
coefficients across stages. Let φ denote the resulting 18-vector, G = Σ φφᵀ,
b = Σ φr and H_j = Σ .95φ over live transitions to j. Use cumulative sums
with unit diagonal shift including intercepts. No clipping.

* LSPI starts with action zero everywhere. Solve
  (G + I − Σ_j H_j φ(j,π(j))ᵀ) w = b. Improve greedily at all 30 states.
  Accept an unchanged policy. Fail on a nonconsecutive repeated policy or
  after eight solves without stability.
* Fitted Q (FQI) starts with zero weights. Use eight simultaneous fits
  (G + I) w = b + Σ_j H_j max_a φ(j,a)ᵀ w_previous. Reuse the factorization.
* Local plans backwards from empirical reward means and transition
  frequencies. For each missing entry interpolate linearly between donors in
  x with the same (t,s,a), holding endpoints constant. Quadratic fits the five
  Local Q values for each (t,s,a) by unweighted least squares on 1, x, x².
  Pooled plans backwards using pooled counts across all x for each (t,s,a).

Solve the two 18-dimensional methods in binary64 by partial-pivot LU.
Fail on nonfinite values, pivot magnitude at most 1e−12 times the original
matrix infinity norm, infinity condition number above 1e10 or relative
residual above 1e−11. Divide the residual infinity norm by
||A||∞ ||w||∞ + ||rhs||∞, defining zero over zero as zero. Report unshifted
design rank separately. Audit the generated transitions, stops and policy
iterations independently. Check accepted fitted values to absolute 1e−8,
policies exactly and evaluated returns to 1e−10. Keep failures and stop the
candidate without replacement, fallback, tuning or selective averaging.
Complete the remaining prespecified readouts for diagnosis.

## Spending decision and cost

Score exact expected discounted return averaged equally over the 30 anchor
starts. Report optimal regret, suboptimal decisions and actions without local
observations. This tests decisions at observed anchors only. No interpolation
or transfer claim follows. Histories are the paired units. The two stops and
coverage levels within each history are dependent.

In each task, coverage and stop cell, choose the largest **mean** among Local,
Quadratic, Pooled and FQI in that tie order with tolerance 1e−10, using a single
method throughout the cell. Report paired means, standard errors, wins,
ties within 1e−10, losses, minimum differences and counts at or below −.025
against each control. A gain of +.0005 is the minimum useful mean improvement.
For H14 eligibility require a mean difference at least −.0005 and no difference
at or below −.025 against the selected control in each of the four primary
cells. Require all fits and audits to succeed across both coverage levels.
The second coverage level is descriptive for returns. These are spending
rules. A zero count cannot establish a zero population risk.

Report distinct draws, cumulative reads, model sizes, iterations and measured
one-core costs. Separate tape generation, shared accumulation, linear setup,
readouts including greedy extraction, scoring and verification. Charge
Quadratic its own Local fit. Rotate the five readout times by stop index.
Report timing as descriptive at the common observation budget. There is
no fixed-time superiority test or algorithm selection on timing.
