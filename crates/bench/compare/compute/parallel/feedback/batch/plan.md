# Test the compressed gradient before tuning

### Conditional law

The proposed [gradient](gradient.md) and [scan](scan.md) use the
existing request. Preserve its terminal histogram and list boundaries,
discarding the assignment of terminals to lists. Never look at an unpaid
score, including a student score. Test the formula as written before
measuring performance or training.

Use an independent rational process that repeatedly picks a proposal,
branches on the common uniform, resolves both first acceptances,
and absorbs only literal self-loops. Enumerate the terminal labels in
**all** orders, actually applying the chosen endpoint in each list.
For every possible retained record compare its probability, all
off-diagonal coefficients and every gradient component with a second
implementation of the positive scan. Include unknown probability
outside the request. At menu level check total probability, exact
expectation and sum, zero correction on all matching rays, and compare
risks before and after terminal averaging by exact fractions.
Reject any increase. Include an ablation treating terminals as
independent even after seeing their histogram. Use K=2, equal counts, s=1/3, m=(s,s), x=(1,s) and
the record containing both terminals. The teacher reaches the terminal
with probability 1/2. The erroneous mismatch probability is 1/2
instead of 3/4, leaving only two thirds of the gradient. Also check the
factor 1/2 on the terminal-only coefficient with both reaches one.

### Deterministic cases

* Two slots. Use counts (1,1) and (1,3), K in 2,3,4, bounds 2..8 and
  6..8. Enumerate both score vectors on the three point grid of low,
  midpoint and high.
* Three slots. Use counts (1,2,3) and (4,2,1), the same K and bounds.
  Include constant endpoints, opposite ramps, asymmetric interior
  points, one varied entry and a proportional ray.
* Add cases with four and five slots, an absent zero count, nearly
  equal products, count and score extremes, a terminal repeated K times
  and completely discovered menus. Reject malformed replies and K=1
  in the staged worker. Equal bounds return zero.

These are exhaustive for the named binary grid only. Summarize exact
equalities, number of strict risk reductions, maximum and median risk
ratios over positive controls. Use two-sided log bounds or a stated
numerical approximation for divergence. The [uniform proofs](../fixed.md)
are independent of the examples.

### Rust comparison

Stage only the source needed for a separate worker. Require no changes
to the product when building the prototype. Use the paid scores and
the actual private request fields. Compare its result with every
distinct record in the rational grid, rounded to f64 only at the
end, allowing absolute error at most 1e−12 and mass drift at most
1e−12. Require nonzero, correct sign and relative error below 1e−10
also on nominated two-action near-ties. Test both orientations of
the student and teacher, empty runs before and after discoveries,
and the exact 129-bit denominator boundary. Include live sampler
requests, checking the unchanged action completion as a separate
test. Repeat on Arm if available. Compare the same inputs bitwise
and report any difference. No cross-device bit identity is assumed.

Budget two CPU hours for reference enumeration and corrections and
an hour per architecture for the Rust evaluation and numerical fixes.
Isolate defects with a minimal failing case and allow a corrected run
on the full grid. Keep failed runs. Require the entire grid for a
mechanism claim. A faster alternative with different randomness,
a timing or generalization claim, and a product decision each need
separate evidence.
