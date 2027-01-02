# Independent Audit of One Menu

Run `python3 -BS test_oracle.py -v` here. The checker and unit tests use only Python 3.11+ and synthetic examples. They read no positions or model files.

```python
from oracle import check

r = check((7, 4, 1), (-(10**9), 130000001, 10**9), 1, 4)
print(float(r["queries"]), r["h"], r["teacher_mse"], r["head_q_gain"])
```

Pass positive integer prior weights and signed integer scores in units of one billionth. Both beta and K can be 1 or 4. All labels are initially unknown with the same bounds. Every distinct successor costs one query. A paid row can be used again. Known scores, duplicate positions with shared costs, padding and inference time would require a separate accounting.

## Integer Scores and Budget

For x = |βQ| / 10⁹, bound exp(x) below by its order-m Taylor sum. Add
the next term divided by 1 − x/(m+2) for an upper bound. This dominates the tail by a geometric series for m ≥ 8. Reverse and reciprocate endpoints for negative scores. Scale by 2²⁴ and round both fractions to nearest, breaking ties to even. Increase m by eight until they agree. At zero use the exact integer. At nonzero rational x the exponential cannot be rational, so a half-integer cannot trap the iteration.

`factors` are those rounded integers. Only then multiply by P to obtain `scores`. For β = 1, Q = 10⁹ and P = 3 the weight is 136815603. Rounding after multiplication instead gives 136815604. `lo` and `hi` are the endpoint factors a and b before multiplying by P.

For each i put it at the upper endpoint and all others at the lower endpoint. The chance of seeing i among K independent target draws in that menu is `inclusion_exact[i]`. This gives the minimum inclusion probability for a fixed one-batch protocol that must also report every selected score. The ticket rule attains each bound. `inclusion` converts the vector to floats and `queries` returns the sum B as a Fraction. `head_cost` is also a Fraction. Convert to float only after the prefix choice. Large denominators can exceed Python's decimal string length limit.

The scored prefix `h` is ordered by decreasing prior with index as tiebreak. Remove labels from the bottom until its expected cost including K prior fallbacks fits B. Multiply both costs by (sum P)ᴷ and round the available budget down to an integer in those units. For P = (71667872,21745021,21745021), β = K = 1, the second entry exceeds B by about 1.9353 × 10⁻¹⁷. Converting both costs to binary64 first would allow it.

## Conditional Error by Two Replays

Normalize `scores` to π. Let f be the factor vector. Generate one list and replay it twice with independent hidden acceptance coins. Given the list, the collision probability is the squared norm of its conditional label. A lower ticket forces agreement. A split on an upper-only ticket of label i leads to disagreement with probability 1 − πᵢ. If both coins reject, restart on the independent suffix. Thus the unconditional disagreement is

```text
D = 2 Σ Pᵢ (fᵢ−a)(b−fᵢ)(1−πᵢ) / [b(b−a) Σ Pᵢ − Σ Pᵢ (b−fᵢ)²].
teacher_mse = (1 − Σ πᵢ² − D) / K.
```

This calculation uses fractions throughout. The test also enumerates reachable paid subsets and checks a separate centered recurrence. The checker verifies `support_floor ≤ inclusion_floor ≤ teacher_mse ≤ sample_mse` exactly. The first relaxation solves Σ min(1, scoreᵢ/t) = B by binary search over the ordered breakpoints. The inequality concerns unbiased labels zero outside the paid support. A biased dense or prefix label can beat both floors.

## Controls and Units

Common fields match the `moments` and `estimates` names in the baseline. The pure-label prefix `label_h` costs floor(B) without scored fallbacks. `interpolated_head_mse` randomizes between floor(B) and ceil(B) before any answer so its expected cost is B. `best_probability_mse` is the smaller of `head_mse` and `mixed_mse`. The latter scores everything with probability B/n and otherwise emits the prior. `best_label_only_mse` also includes the pure-label prefix and interpolation. Both minima are retrospective lower envelopes for those controls. Neither is a deployable selector. `corrected_mse` concerns a potentially signed estimator. `simplex_ok` tests the observed full branch exactly, while `simplex_certified` suffices before seeing any score.

`head_q_gain` and `target_q_gain` use the original Q/10⁹ and subtract the sampled prior's expectation. `*_vs_prior_mode` instead uses the first prior maximizer. If q means win minus loss, `*_half_win_gain` assigns half credit to every other outcome. Win probability alone is unidentified. `*_lift` uses the rounded log factors, with β already applied. `*_objective` subtracts the policy KL. Write z as a factor divided by the prior-weighted mean factor within the chosen set, minus one. The respective sums of z log(1+z) and z − log(1+z) use the original prior masses. These logarithmic diagnostics use 48-digit Decimal arithmetic with a local series near zero. They do not enter discrete decisions. The remaining numeric measurements convert exact fractions to floats only for reporting. This checks one fixed teacher and cannot establish actual playing strength.
