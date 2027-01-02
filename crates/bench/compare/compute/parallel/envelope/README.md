# Which Root Moves Can a Different Backup Rescue?

This [standard library check](envelope.py) bounds root modes on a fixed [recursive search](../recursive/README.md) tree while keeping the root penalty and each prediction vote. Only descendant penalties may decrease.

Run `python3 -BS -m unittest discover -s crates/bench/compare/compute/parallel/envelope`. The [tests](test_envelope.py) cover 819 exact points, vertex mode inclusion for 512 boxes, and an interior tie.

## From a Tree to Score Intervals

[Howard and Frankston](https://proceedings.mlr.press/v306/howard26a.html) use two-player zero-sum games, terminal scores, and signed child values in Algorithm 1, lines 3--23. Algorithm 8, lines 3--10, renormalizes the prior over visited actions and retains one vote for the prediction. Use positive weights on that support and call the normalized prior p. We solve the mass equation in Algorithm 3, lines 4--5, in ideal arithmetic. The paper's finite Newton tolerance and final normalization may give different values.

Freeze predictions, transitions, credits, and support. Allow fixed rewards and signed discounts of magnitude at most one. For D child credits and prediction v,

```text
V = (v + D G(q, λ)) / (D + 1)
yᵢ = λ pᵢ / (u − qᵢ)      Σ yᵢ = 1      u > max q
G = Σ yᵢ qᵢ = u − λ
```

Keep root penalty `c/√D` for c positive. Each expanded descendant independently chooses a penalty from zero (maximum score) through its original `c/√D`.

Write `S = Σ yᵢ²/pᵢ ≥ 1`. Implicit differentiation of the mass equation gives

```text
∂G/∂qᵢ = (yᵢ²/pᵢ) / S       ∂G/∂λ = 1/S − 1
```

The score derivatives are positive and sum to one. G increases with each score and decreases weakly with the penalty. Propagate each child interval through its reward and signed discount, swapping endpoints for a negative discount. To minimize the parent value, use the lower endpoints and the original penalty. To maximize it, take the largest upper endpoint at zero penalty. Leaves stay fixed. Separate subtrees can realize their endpoints independently. Continuity on the connected domain gives the intermediate values. Shared parameters or tied decisions at repeated states can shrink this set.

## Exact Mode Test

Give `modes(weights, bounds)` rational score intervals `[lᵢ, hᵢ]` in units of the positive root penalty. Consider a possible mode a. Raising its score to hₐ only helps it. The normalizer u rises by at most the score increase, by the derivatives above. Set lₐ = hₐ and `s = 1/yₐ`. Then `u = pₐ s + hₐ` in these units. Intersect `1 ≤ s ≤ k` for k actions with every constraint

```text
(pⱼ − pₐ)s ≤ hₐ − lⱼ.
```

This ensures each other action's smallest mass is at most `1/s`. Reject an empty intersection. On the remaining interval [A, B], the smallest and largest possible total masses with this mode are

```text
F(s) = 1/s + Σ_{j ≠ a} pⱼ / (pₐ s + hₐ − lⱼ)
H(s) = 1/s + Σ_{j ≠ a} pⱼ / max(pⱼ s, pₐ s + hₐ − hⱼ).
```

The denominators are positive. Each mass varies continuously between its minimum and its capped maximum. Both sums decrease with s, so **F(B) ≤ 1 ≤ H(A)** is necessary. If F(A) ≤ 1, interpolate the masses at A to sum to one. Otherwise some s has F(s) = 1. This proves sufficiency. The rational test takes quadratic work in k and includes every tied mode.

Setting all other scores to their minimum can miss a possible mode. With weights (4, 6, 5) and scores (3/8, 0, −5/8), the first action wins. Raising only the third score to zero makes the second action win.

## Numerical and Information Limits

`tree_modes(root, coefficient)` returns an outer bound for rational inputs. Supply every expanded branch. A node without edges fixes its value even with multiple credits. Bracket square roots by integer arithmetic on a grid of spacing e = 2⁻⁶⁴. For a lower G use the upper endpoint for `√(1/D)`. Bisect u from the largest score to that score plus the resulting penalty 64 times. Subtract that penalty from the lower u. Since D ≥ 1 and 1 lies on the grid, the initial width is at most c. The penalty derivative and final width bound both errors by `ce` each. Each level adds at most `2ce` and transmits at most the largest child error. Multiply by the full bracket for `√D/c` at the root. Rounding can admit extra moves.

For this family only, `credit_bounds(counts)` requires **every positive root count**, strict alternation, signed discounts in [−1, 0] throughout, and one original c. Missing counts understate the budget. Positive discounts can reverse the direction of change.

The result encloses changes to each root score in root penalty units. With B total root draws, an occurrence with n credits can raise its own G by at most `√(B/(n−1))` at fixed child scores. A single child permits no such gain. Track maximum rises and falls from zero at leaves. For a rise take the larger of a unary child's fall and the local gain plus the largest fall with at most n−2 credits. A fall is bounded by the largest child rise with at most n−1 credits. Multiply both by `(n−1)/n`. Negate intervals at the root. The original scores equal `−pᵢ/yᵢ` up to a common shift. This identity assumes exact posteriors. Using rounded records requires additional bounds on solver and recording errors.

For true returns r and retained modes A, choosing a root mode incurs regret at least `max r − max_{a ∈ A} rₐ`. Sampling the posterior can select other actions.

## Two Invalid Shortcuts

Subtracting `λ ∂G/∂λ` from G gives `u − λ/S`, a mean with weights proportional to `yᵢ²/pᵢ`. This lies between G and the maximum but can fall when a score improves. With prior (1/100, 99/100), unit penalty, and scores (1, 0), the adjusted mean is 11/20. Raise the second score to 19/819. G rises from 1/10 to 1/9 while the adjustment gives only 739/1467.

The same endpoint argument fails for the [exponential policy](../twice/README.md). With equal priors and inverse temperature log 2, increasing scores from (4, 0) to (4, 1) lowers the mean from 64/17 to 11/3.

## Retrospective Arena Check

Run `python3 -BS crates/bench/compare/compute/parallel/envelope/verify.py --full` for [both checks](verify.py). The [first](screen.py) verifies the disclosed seed, [rebuilds](../segments/oracle.py) the K0.25 tree, and replays Flat on the [70-transition validation panel](../arena/protocol.md). Each method uses 53,760 transitions and 54,528 predictions per check.

All scales are +1 here. This permits a different check from the alternating case. Original scores attain the lower endpoints before rounding. For lower score l, the original is at most `l + (2D² + |l|)e`. Bound depth and √D by D. The scaling bracket starts at least at one, limiting its contribution to `|l|e`.

All 768 original decisions have one mode in ideal arithmetic. Regret totals match the [historical summaries](../../../../measurements/samples.md) (`../arena/quality.tsv`) in 1/512 units. This cannot certify individual floating-point decisions. The [protocol](../arena/protocol.md) counts changes of 26 units or more (about 0.05).

| Task | Flat | K0.25 | First Family Floor | Minimum Losses ≥ 26 vs. Flat |
| --- | ---: | ---: | ---: | ---: |
| Aim | 1744 | 2194 | 1407 | 14 |
| Lights | 2222 | 5934 | 4323 | 68 |

Within this family 342 rows retain one mode and 177 miss every optimum. At least 82 lose 26 units or more against Flat, with at most 50 such gains.

The pooled 0.005 margin permits 1,999 units. Matching Flat permits 3,966. The floor is 5,730, ruling out both in ideal arithmetic for this panel, one allocation seed per case, fixed root mode rule and penalty, and unchanged votes. This need not hold for subsets or new samples. Ordinary and distorted predictions give floors of 577 and 5,153 against Flat's 1,983 each. Aim alone could still beat Flat. A [wider test](relax.md) remains inconclusive.
