# Independent Candidates and Repeated Returns

Freeze this design before calculating the new finite packet tables.
The one-return and two-return examples were already public. This is
an analytic comparison on known laws. No sampling run, data set,
learned policy, or tree is needed.

## Inputs

Use a uniform proposal on [0, 1] and two continuation laws. Under
Slope a return at x is Bernoulli with mean x. Under Noise the lower
half gives Bernoulli returns with mean 3/8 and the upper half always
returns 1/2. Every return is independent conditional on its proposed
action. The decision rule has no access to coordinates as predictors,
group membership, true means, or a density. It can draw labels and
request fresh continuations at earlier labels.

The population target weights the proposal by exp(rate times true
mean). Use rates 2, 8, and 16 and budgets 2, 8, 32, 128, 512, and
2048. For every divisor m of B draw n = B/m independent actions and
request m returns at each, all in one batch. Normalize the exponential
weights based on sample means. Charge n proposals and B returns.
Each label is distinct almost surely. This excludes adaptive
reallocation and variable spending. Extra randomization needs a
separate reason to add cost or complexity.

## Rules and Controls

- Group uses one return per label. Twins uses two.
- For B equal to two to the power k, Square uses m equal to two to
  the power floor(k/2). Cube uses exponent floor((k+1)/3).
  Both n and m grow. Square balances upper bounds on two mean
  biases. Cube balances bounds on bias and packet variation.
- Compare every fixed m. Report the best hindsight choice per cell
  by packet root mean square error and the best shared m at each B
  by arithmetic mean squared error across both cases and all rates.
  Break ties within 1e-10 toward smaller m. These are controls with
  access to the outcome table. Never use them to retune Square or Cube.

## Measures

Use expected mass on the upper half as the primary score on Noise and
expected coordinate on Slope. Both measure a bounded statistic of the
normalized packet before any final action draw. Report the population
limit at fixed m, finite packet mean, signed shifts, standard deviation,
root mean square error relative to the population target, true expected
return under a fresh continuation, regret to the highest attainable mean, and probability
of losing at least 1/2. Also check upper half mass on both laws, including
a bound on the risk that this mass is at most 1/2. Report the chance
of missing the upper half entirely.

Count wins, ties, and losses separately by law and rate for absolute
mean error and packet root mean square error. Use tolerance 1e-10.
Assess whether a single rule beats both Group and Twins throughout,
whether the sign of the improvement reverses on Noise, and whether
a root mean square error of 0.05 can be reached by averaging independent
packets at fixed B. Retain all failures. A smaller error under one
test function implies no distributional or runtime guarantee.

## Verification

Compute the finite moments by a one-dimensional integral using the
conditional return counts. Bound truncation and mesh error in exact
arithmetic. Check by halving the spacing and by direct sums at small
sizes. Allow absolute differences of 1e-10 for the first and second
moments. Derive population consistency and error bounds separately
from the examples. These are exact input laws and dependent comparisons.
Do not assign confidence to the number of wins. An implementation
discrepancy requires explanation before reporting any comparison.
