# Can the Penalty and the Prediction Vote Rescue the Same Tree?

This is a post hoc follow-up to the [first fixed-tree check](README.md). Keep its only panel, K0.25 credit allocation, root policy formula, and root penalty. The current screen widens both interior ranges together, once. Use every nonnegative penalty, including the limiting prior, and any weight from zero through one vote for the current prediction. Retain every leaf, reward, child credit count, forecast, and prior. Setting the vote to zero still consumes its prediction credit.

## Bound

For an expanded descendant with D child credits, prediction v, and vote weight w, consider

```text
V = (D G(q, λ) + w v) / (D + w).
```

The [derivative argument](README.md#from-a-tree-to-score-intervals) bounds G from above by the largest child score, reached at zero penalty. As λ tends to infinity, write the mass function as `yᵢ = pᵢ / (1 + (G − qᵢ)/λ)`. The bounded G ensures convergence to p and hence to the prior mean. This gives the lower endpoint. All probabilities use the same normalizer.

Propagate child values through their rewards and signed discounts. Take the prior mean of the lower scores and the maximum of the upper scores. At either endpoint, V is monotone in w with derivative `D (v − G) / (D + w)²`, so evaluate w at zero and one and keep the outer limits. All interior calculations are rational. Use the original outward square root bracket at the root and keep every possible tied mode. Distinct occurrences can choose their limits independently. A common schedule or a requirement to share parameters at repeated states can only narrow the result.

## Replay Criteria

Run `python3 -BS crates/bench/compare/compute/parallel/envelope/relax.py --full`. The [script](relax.py) uses the disclosed validation salt and the [original model builder](screen.py). Each of its 768 rows gives Flat and the fixed tree 70 transitions and 71 predictions apiece. The [synthetic tests](test_relax.py) need no replay. The analysis consumes neither stored decisions nor new training data.

Take the lowest true regret among each row's retained modes. In 1/512 units a total of at least 3,966 rules out strictly beating Flat. A total of at least 2,000 rules out the [original 0.005 mean gain](../arena/protocol.md). Smaller totals leave those targets open. The oracle uses hindsight, and different choices across rows may be incompatible with any shared policy. Report losses and gains of at least 26 units against Flat as diagnostics.

## Outcome

| Task | Flat Regret | Regret Floor | Missed Optima | Fixed Modes | Minimum Losses ≥ 26 | Maximum Gains ≥ 26 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aim | 1744 | 506 | 49 | 30 | 3 | 16 |
| Lights | 2222 | 732 | 14 | 3 | 12 | 38 |
| Total | 3966 | 1238 | 63 | 33 | 15 | 54 |

Both targets remain open. The pooled improvement over Flat has an upper bound of 2,728 / 393,216, about 0.00694. A policy meeting the mean margin must stay within 761 units of this floor. Attainability is unknown. A retained mode may require a tie that the planner breaks against it, the limiting prior at infinite penalty, or a rounding allowance.

The bounds cover one allocation seed per case, root mode selection with penalty `0.25/√70`, and the joint interior ranges above. In 63 decisions the retained modes miss all optimal actions. In 33 they contain exactly one action. Within this family even hindsight leaves at least 15 losses to Flat of 26 units or more under the [original paired criterion](../arena/protocol.md). The panel has only positive continuations. It supplies no evidence for alternating games.

The regret floor splits into 118 with uniform priors and 1,120 with heuristic priors. The same rows split into 181 with ordinary predictions and 1,057 with distorted predictions. These are overlapping descriptions. The joint relaxation cannot tell whether higher penalties, smaller votes, or both are needed to exploit any of the extra possibilities. This analysis evaluates no shared policy and establishes neither feasibility nor impossibility.

For both screens together run the [joint verifier](verify.py) with `--full` as described in the [first check](README.md#retrospective-arena-check). It compares subgroup regret floors and totals, checks original mode uniqueness, and matches historical regret by task. The exact families are nested. Independent outward rounding can add different extra modes, so the verifier checks aggregate results without requiring identical rounding behavior.
