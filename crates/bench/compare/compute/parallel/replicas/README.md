# Spend More on Candidates or on Returns?

**More candidates can reinforce the wrong decision.** For a uniform proposal on [0, 1], give each of n sampled actions m fresh returns. Weight its label by the exponential of its sample mean times a positive rate. With no repeated labels from the proposal, only deliberate replication improves the estimate for an individual action.

The target uses the true means. The [analysis](analysis.md) separates the distortion from noisy weights and the error from normalizing a finite sample. Growing both counts controls both errors for bounded returns at a fixed rate. The realized discrete policy can converge weakly while staying at total variation distance one from the target.

## The Noise Reversal

The upper half pays 1/2. The lower half pays one with probability 3/8 and zero otherwise. At rate 8 the target assigns 0.7311 to the upper half. With one return per label the population limit is 0.0465. The finite sample initially hides the reversal.

| Candidates | Mean Upper Mass | Standard Deviation | Fresh Return |
| ---: | ---: | ---: | ---: |
| 2 | 0.5603 | 0.4874 | 0.4450 |
| 128 | 0.0484 | 0.0117 | 0.3810 |

At 128 candidates a draw from the packet still picks the better half 4.84% of the time. The chance that the packet itself gives that half a majority is only 8.75 × 10⁻¹¹. An independent [test](test_replicas.py) sums all 8,385 triples of counts for upper labels, lower successes, and lower failures. It certifies the majority comparisons by rational bounds on the exponential. The population favors the worse half exactly when the rate divided by m exceeds `2 log(5/3)`. This threshold applies in the limit of many candidates.

## Fixed Budgets

The [protocol](protocol.md) fixes 36 cases and all 252 ways to split their budgets evenly. Each packet costs B returns and B/m proposal calls. Equal budgets only match return counts. If drawing a label is expensive, the comparison favors methods that use many labels. The primary score X is the packet mass on the upper half under Noise. Under Slope, where a return at x succeeds with probability x, X is the packet mean coordinate. We compare the root mean square error (RMSE) of X against its respective target before drawing an action.

Group uses one return and Twins uses two. Square and Cube grow m roughly as the square and cube roots of B. Shared picks a single m for each budget in hindsight by mean squared error across the six equally weighted cases. It picks 1, 2, 8, 16, 32, and 64 in budget order. Local minimizes packet RMSE within each case. Its return count m is shown in parentheses. Both controls see the results. The two scores have different meanings, so pooling them is a design choice. Shared depends on those test functions and weights. No online rule sees the true laws.

| Law at B = 2048 | Rate | Group | Twins | Square | Cube | Shared | Local (Returns) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Slope | 2 | .030 | .016 | .034 | .024 | .049 | .014 (4) |
| Slope | 8 | .209 | .130 | .028 | .026 | .040 | .026 (16) |
| Slope | 16 | .271 | .188 | .027 | .032 | .037 | .027 (32) |
| Noise | 2 | .118 | .063 | .062 | .045 | .088 | .035 (8) |
| Noise | 8 | .684 | .621 | .080 | .117 | .084 | .080 (32) |
| Noise | 16 | .880 | .878 | .163 | .357 | .095 | .088 (128) |

Across the [full grid](../../../../measurements/samples.md) (`choices.tsv`), Square wins, ties, and loses 20/6/10 against Group and 22/6/8 against Twins by packet RMSE. Cube scores 22/6/8 and 23/6/7 respectively. Both schedules score 29/6/1 against each baseline by absolute mean error. At rate 2 on Slope, Square loses five times against Group by RMSE and ties once. For example at B = 8, using two returns raises RMSE from .119 to .166. These comparisons share inputs and sometimes use identical rules. They support investigating replication, with no universal default.

## Precision and Risk

For K independent packets averaged after normalization, squared error in expectation is `bias^2 + sd^2/K`. This costs K times as much and cannot remove bias. The [grid](../../../../measurements/samples.md) (`choices.tsv`) gives the minimum K for RMSE at most .05 or `NA` when impossible. Only 7 of 36 cases meet this goal with a single packet even under Local. This is a precision goal with no confidence guarantee.

- Under Noise at rate 16 and B = 2048, Square misses the target .8808 by .1383. Local uses 16 candidates and 128 returns each. Its mean .8429 gives fresh return .4804 and regret .0196. It takes six independent packets to meet the precision goal.
- Under Slope at rate 8 and B = 128, Square has mean .8258 against .8753. Its bias .04955 leaves so little room for variance that it needs 113 packets, costing 14,464 returns and 1,808 proposals. At B = 512 one Square packet suffices.

The full output gives separate signed shifts, bounds, and costs. In the [derivation](analysis.md), `weight_ratio` is C, `tilt_bound` limits the absolute population shift, and `mean_bound` limits the absolute shift due to finite normalization. The combined `rmse_bound` can reach one at high rates. For upper mass Y, `miss_upper` is exactly 2 to the power of minus n before rounding. This also bounds the risk of Y at most 1/2 from below. All upper candidates give a matching exclusion from above. With `d = E[Y] - 1/2` and variance v, the one-sided variance inequality tightens the upper bound to `v/(v+d^2)` for positive d or the lower bound to `d^2/(v+d^2)` for negative d. Use the separate decimal column for tiny missing probabilities that round to zero in binary. The `severe` column measures the probability of a mean reward gap of at least 1/2 on a fresh action draw. It equals one minus mean upper mass on Slope and is always zero under Noise, where even choosing the worse half loses only 1/8.

## Reproduce

Run from this directory with Python 3.11 or later. The first check runs small independent sums. The [window check](test_edges.py) verifies the weight range, both endpoints, and four extra steps on either side for all 252 allocations. It also rejects weights outside the proven range. The full check repeats the integral with half the mesh spacing on the original window. The last two commands print the breakdown by rate and all allocations. No archived inputs or simulation are needed.

```sh
python3 -BS test_replicas.py
python3 -BS test_edges.py
python3 -BS compare.py --verify | cmp - choices.tsv
python3 -BS compare.py --summary
python3 -BS compare.py
```
