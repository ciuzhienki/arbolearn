# A Stronger Fixed Comparison After the Calculation

The [original table](../../../../measurements/samples.md) (`decisions.tsv`) compares one fixed coefficient on X with learning that coefficient in order. Leave also uses the whole log to estimate it with one observation held out at a time. After seeing the table we checked whether using **less** of that last correction changes the interpretation. This is an exploratory comparison on the same finite laws.

## Use the Feature Only to Resolve a Tie

Let u, v, and w be the sums of U, V, and W in the [binary experiment](protocol.md). Multiply each correction in Leave by one common factor r. The estimate becomes

```text
[u − r(vw − u)/(N − 1)] / N.
```

Under the specified independent sampling it is unbiased for each hidden pair at every fixed r. To see this, each correction to row i is a sum of terms `WᵢVⱼ` with j different from i. Each has mean zero by conditional independence and the zero mean of Wᵢ. The method needs only three running sums and a count.

The total correction before dividing by N has magnitude at most `|r| N`. Thus `r = 1/(2N)` preserves the sign of any nonzero integer u. When u is zero, use the sign of −vw and split any remaining tie fairly. The decision itself needs no coefficient. This is a rule for the end of a fixed log. Changing later sampling or features in response to earlier rows can invalidate the estimate.

## Why This Is the Best Choice on a Tie in Stable

The optimum here is conditional on an ordinary tie. At eight calls, resolving those ties alone reaches 0.787036 accuracy against 0.793227 for the best decision using the full log.

Suppose the constant gap magnitude d and offset magnitude b satisfy `d > 0, b > 0, d + b < 1`. Keep both unknown signs independent and fair. For one observation,

```text
log P(U,V | θ,s) = constant + aθU + k s V − h θs UV.
```

To verify this, expand the four log probabilities `log((1 + θdU + sbV)/4)` in the basis 1, θU, sV, θsUV. The coefficient k is positive because both probabilities increase with sV at either fixed θU. Also

```text
4h = log[(1 − (d − b)²)/(1 − (d + b)²)] > 0.
```

When u = 0, summing over s gives posterior odds for θ = +1 against θ = −1 equal to `cosh(kv − hw)/cosh(kv + hw)`. The numerator minus the denominator is `−2 sinh(kv) sinh(hw)`. Thus the sign of −vw is the optimal decision on these ties. Neither magnitude is needed. A schedule that reverses the shift can reverse the preference.

## Using Only the Tied Votes

The [independent tests](test_ties.py) convolve the counts of the three sums. One deployment decision earns `0.375 + 0.25 × accuracy` in expectation under this law.

| Schedule | Calls | Ridge Accuracy | Tie Only Accuracy | Ridge Return | Tie Only Return |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stable | 4 | 0.699219 | 0.707031 | 0.549805 | 0.551758 |
| Stable | 8 | 0.776233 | 0.787036 | 0.569058 | 0.571759 |
| Switch | 4 | 0.683594 | 0.675781 | 0.545898 | 0.543945 |
| Switch | 8 | 0.747220 | 0.751647 | 0.561805 | 0.562912 |

Alternate and Block give the same results as Switch for any fixed amount of correction. Their schedules have the same number of positive and negative signs, so the order cannot affect the three sums' joint distribution. With no shift, resolving a tie this way gives the same accuracy as Zero.

## A Factor Chosen After Seeing the Short Budgets

The same tests check every decision interval for real r in Stable. At four and eight observations the fixed value 3/4 attains the best accuracy in this class. We chose it after seeing these cases. It has no standing as a recommended parameter.

| Schedule | Calls | Factor 3/4 Accuracy | Factor 3/4 Return |
| --- | ---: | ---: | ---: |
| Stable | 4 | 0.707031 | 0.551758 |
| Stable | 8 | 0.792707 | 0.573177 |
| Switch | 4 | 0.675781 | 0.543945 |
| Switch | 8 | 0.743241 | 0.560810 |

## How the Ranking Changes With More Observations

A further [analytic check](test_limits.py) uses the same Stable law at three larger budgets. These are exploratory calculations. The table compares **accuracy**. Best Factor optimizes r separately for each budget with exact population information. Exact is the decision bound for this sampling design. The endpoints for Ridge round outward.

| Calls | Fixed | Tie Only | Ridge Bounds | Factor 3/4 | Best Factor | Exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.841726 | 0.867989 | [0.867438, 0.867646] | 0.878996 | 0.879485 | 0.882792 |
| 32 | 0.923078 | 0.938639 | [0.944636, 0.949550] | 0.951982 | 0.953282 | 0.954925 |
| 64 | 0.978539 | 0.983544 | [0.989362, 0.990741] | 0.990894 | 0.991406 | 0.991784 |

Ridge passes Tie Only at 32 and 64 observations. At 64, even perfect decisions on all ordinary ties could only reach 0.984837. Yet the correction with r = 3/4 still beats Ridge at every displayed budget. The advantage is narrow at 64. These laws supply no universal ranking. Both corrections use the whole log to choose a final action. Neither can generally supply a valid gradient on each row before later outcomes arrive.

### Certifying the Bounds

Start with both hidden signs equal to +1. Symmetry makes this sufficient except for Fixed, whose one coefficient must work under both shift signs. For that row include both w and −w at equal weight before optimizing. The four possible (U,V) pairs in the order (++,+−,−+,−−) have integer masses (7,3,5,1) over 16. For the rules depending only on u, v, and w, summing the multinomial counts suffices. For Best Factor the only cuts are `r = (N−1)u/(vw−u)` for nonzero denominators. Crossing a cut flips the signs of all its affected rows. The fair tie at the cut gives the average of the adjacent accuracies.

Ridge depends on order. Let S be the sum of V before row t. After taking V = v and U = u on that row, update S to S + v. The score increment is `u(1 − v S/t)` using the **old** S. Multiply by an integer scale and round each increment to its nearest integer, resolving halfway cases away from zero. Use scales 840, 84, and 120 respectively. Add the largest possible absolute rounding error at each step to get a bound E on the scaled error along any path. The lower bound counts rounded totals greater than E. The upper bound counts those at least −E. This includes every possible exact positive decision and tie.

The check keeps a distribution over S and the rounded running score. To convolve counts with integer shifts it offsets each score increment by twice the scale and stores coefficients in base `2^(4N+1)`. No coefficient can exceed the total mass `16^N`, so there is no carry. After dropping the digits below a threshold, taking the remainder modulo the base minus one sums the remaining digits exactly. At four and eight observations the scales are exact multiples of every denominator. The checks reproduce the original table there.

### Independent Error Check for Leave

Use the [definitions of β and δ](decision.md). Write bᵢ for the average of the other β values. For the planned Leave rule, N times the estimator splits into a sum of `Uᵢ − bᵢWᵢ` and a residual `−sum_{i≠j} Wᵢ(Vⱼ−βⱼ)/(N−1)`. The two terms are uncorrelated given the hidden pair. The terms of the residual have zero means. Only identical and reversed index pairs contribute to the expectation of its square, giving 1 − βⱼ² and δ² respectively. Thus N² times the gap variance equals

```text
sum_i [1 − δ² − βᵢ² + (βᵢ − bᵢ)²] + sum_i [1 − βᵢ² + δ²]/(N−1).
```

The independent check compares this expression with all ten Leave rows in the original table.
