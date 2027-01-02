# What Can One Bounded Payoff Achieve?

## Question and Scope

This is a diagnostic on the [opened menus](../README.md), with no new model requests. The [label bound](../../costfloor/lower.md) addresses an entire probability vector. A scalar needs its own comparison. For the original four lists, how much mean squared error is unavoidable if every payoff is a convex combination of the queried scores? Compare the theoretical minimum with the [observed errors](../../../../../measurements/samples.md) (`tables/results.tsv`) by panel. Use every root, including constant menus. Preserve the original decisions. There is no threshold for this diagnostic.

Allow an oracle to know the full menu. Retain the original joint law of the paid set. First allow bias, then require the correct conditional mean at that menu. The relaxation makes both answers **lower bounds** for the respective implementable estimators. They do not apply to an estimator that can leave the range of the observed scores, even if it always lies in [−1, 1]. A different distribution over sets also requires another calculation.

## The Optimal Projection

Fix the menu. Let V be the full posterior payoff and [L, H] the random interval from the smallest to the largest paid score. Any point of that interval is feasible for the oracle. Write `P(c)` for c projected onto the interval. With bias allowed, use `P(V)`. It minimizes squared loss separately on every outcome.

For any unbiased Y in this interval and every real c,

```text
E (Y − V)² = E (Y − c)² − (V − c)²
           ≥ E (P(c) − c)² − (V − c)².
```

The right side becomes exact whenever `E P(c) = V`. Such a c exists by continuity. The expected projection increases from `E L` to `E H`, and the average of the K exact winner scores lies in the interval with mean V. The latter has variance `Var_π(Q)/K`, an upper bound on the minimum. If all scores agree, both minima vanish.

## Integrate the Random Interval

Let p be the normalized prior, s the common stopping probability and K the number of independent lists. All tickets of one list fall inside a set of prior mass u with probability `su / (1 − (1−s)u)`. Condition on the first ticket to obtain this equation. For K independent lists this gives `F(u) = (su / (1 − (1−s)u))^K`.

For each distinct score q this gives `Pr(H ≤ q) = F(Pr_p(Q ≤ q))` and `Pr(L ≥ q) = F(Pr_p(Q ≥ q))`. Differences give the two marginal laws. For c between adjacent distinct scores, the outcomes with H below that gap contribute H. Those with L above it contribute L. All other outcomes contribute c. These events are disjoint, so both the first and second moments use just the two marginal laws.

The mean is affine on each gap. Its slope is the probability that the paid set spans the gap. This probability is positive under strict common bounds and positive prior weights. Find the gap containing the required c and solve the linear equation. The [checker](floor.py) verifies the bracket and the moments with rational arithmetic. It rounds lower and upper endpoints outwards only when reporting the results. An online caller cannot use the projecting constant because it depends on the unobserved scores.

## Numerical Certificate

The [table](../../../../../measurements/samples.md) (`floor.tsv`) reports mean squared errors in units of 10⁻¹⁸. Each lower endpoint rounds down and each upper endpoint rounds up, including the final division by the number of roots.

| Panel | Minimum Allowing Bias | Minimum Requiring the Correct Mean | Average of Four Exact Winners | Observed Anchor |
| --- | ---: | ---: | ---: | ---: |
| A | 0.00000869624 | 0.00001002184 | 0.00207363600 | 0.00013908768 |
| B | 0.00000573971 | 0.00000629619 | 0.00195829185 | 0.00009912308 |

The last column comes from 1,024 replays per root. It is about 13.9 and 15.7 times the respective oracle minimum for unbiased convex estimates. This gap includes the price of missing information. It does not measure the improvement available to a new algorithm. These same numbers say nothing about the error of an entire policy label.

For an independent check on small menus, [the tests](test_floor.py) sum over distinct sets by solving for the probability of visiting each superset, then combine the lists by union. They verify the two moment equations without using the formulas for F. Run from the repository root.

```bash
g=bench/compare/compute/parallel/gradients
python3 -BS "$g/bounded/test_floor.py"
python3 -BS scripts/measurements.py run --group compute-gradients -- \
  python3 -BS "$g/bounded/floor.py" --records "$g/records" --check
```
