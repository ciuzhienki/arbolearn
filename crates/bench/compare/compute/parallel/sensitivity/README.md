# Spending Visits on Value Sensitivity

**Keep the sensitivity rule experimental.** It estimated the raw policy value most accurately in one of eight comparisons. Even there, it made the policy labels less accurate and increased the regret of the greedy action. The benefit came from two of the five score pairs. This screen offers no reason to change the default visit rule.

## Value and Choice

Consider two available actions with unknown success probabilities. Every visit gives a fresh sample. Both actions receive one visit before any allocation rule takes over. All methods turn the final sample means into the same reverse KL policy. The [protocol](protocol.md) fixes the cases, physical order, costs, and comparisons. The prior and penalty describe which policy to estimate.

Each row below averages over 15 cases at one penalty and budget. Smaller mean squared error is better. The reference minimizes this average among six alternatives. Mass and Posterior both use the ordinary policy probabilities. Mass uses the same marginal allocation formula as Slope. Posterior tracks the visit deficit. At eight visits they tied under each penalty. The last column counts cases where Slope raised greedy regret relative to Tuned, the best fixed split on separate development data.

| Penalty | Draws | Slope | Best Reference | Reference Error | Greedy Losses |
| ---: | ---: | ---: | --- | ---: | ---: |
| 1/8 | 4 | 0.075978 | Tracking | 0.073969 | 5 |
| 1/8 | 8 | 0.040345 | Mass | 0.037966 | 10 |
| 1/8 | 16 | 0.023551 | Mass | 0.020661 | 11 |
| 1/8 | 32 | 0.014768 | Mass | 0.010327 | 11 |
| 1/2 | 4 | 0.061874 | Tracking | 0.058760 | 4 |
| 1/2 | 8 | 0.029071 | Mass | 0.028724 | 7 |
| 1/2 | 16 | 0.014187 | Mass | 0.014033 | 9 |
| 1/2 | 32 | 0.006932 | Posterior | 0.006947 | 11 |

At penalty 1/2 and 32 draws the advantage in value error was 0.22%. Slope beat Posterior on all six Wide and Low cases. It lost on the nine remaining cases. As a check after the comparison, dropping either Wide or Low reverses the mean advantage. All three priors have equal weight. These are finite calculations on chosen inputs, with no statistical generalization.

The [other metrics](../../../../measurements/samples.md) (`summary.tsv`) for that group distinguish the possible uses of an estimate. Label error is the sum of squared differences in probabilities. Return samples an action from the estimated policy and averages its true payoff. Greedy regret compares the best true score to that of the action with highest sample mean. A hit means selecting any true optimum.

| Rule | Label Error | Return | Greedy Regret | Hit Rate |
| --- | ---: | ---: | ---: | ---: |
| Slope | 0.01357 | 0.55285 | 0.01553 | 0.9216 |
| Posterior | 0.00909 | 0.54892 | 0.01227 | 0.9306 |
| Even | 0.00675 | 0.55002 | 0.00621 | 0.9515 |
| Tuned | 0.00741 | 0.55003 | 0.00666 | 0.9487 |

## Why the Distinction Matters

Let π be the improved policy and μ the [gradient of its raw value](../envelope/README.md#from-a-tree-to-score-intervals) with respect to the scores. Slope targets the most valuable next sample under a local approximation. With equal noise it chooses the largest μᵢ² divided by nᵢ(nᵢ + 1). Once the posterior is available this needs one pass over the actions. For any number of actions one may use πᵢ² / pᵢ in place of μᵢ since their common factor cancels.

The derivative of probability πᵢ with respect to score j is πᵢ² times (δᵢⱼ − μⱼ) divided by λpᵢ. In a binary menu the two columns of this derivative matrix sum to zero by translation invariance. They have the same length. With equal noise the local approximation for squared label error therefore calls for equal counts even when the value derivative concentrates on one action.

The [case results](../../../../measurements/samples.md) (`cases.tsv`) isolate two other effects.

- **Outcome selection.** Mix fixed-split errors using the distribution of final adaptive counts. This models independent replacement samples and would cost another budget. Retaining the original samples gave lower value error in 94 of 120 cases and higher error in 26. At 32 visits and penalty 1/8 it changed mean bias from +0.07847 to −0.02765. The mean squared error fell from 0.04066 to 0.01477. Reuse can reverse the bias and still reduce error.
- **Unequal noise.** Freeze the derivatives at the true means. Weighting by the true standard deviations changed 13 of the 48 unequal-noise splits. It improved actual error in eight and worsened it in five. The other 72 cases have equal variances. Even perfect noise information only optimizes the local approximation. For Wide with equal prior, penalty 1/8, and 32 draws, both local rules spend just one visit on the worse action. Linear variance is 0.00591. Actual error reaches 0.02116 against 0.00660 for the best fixed split.

## Two Failure Cases

The largest increase in greedy regret over Tuned occurred on Low with 16 visits, penalty 1/8, prior (7/8, 1/8), and means (1/16, 9/16). Regret rose from 0.00354 to 0.13519. The following explanation comes from inspecting this [failure](../../../../measurements/samples.md) (`decisions.tsv`).

Suppose the better action fails once. While the worse action has at most nine visits its sensitivity is at least 7/8, enough to earn a tenth visit. If it succeeds at least once in those ten draws, its empirical lead stays at least 1/14 before each remaining allocation. Its sensitivity stays above 0.947, while the largest selection threshold is below 0.912. It gets all remaining draws and wins the greedy decision. The event has probability (7/16) × (1 − (15/16)¹⁰). Its contribution of 0.10402 accounts for 77% of the regret.

In the [three-action example](witness.py), the second action always pays one and has the largest prior. Slope gives it the fourth draw regardless of the first action's result. The even split chooses the first action for that extra draw in one third of the physical orders. An extra independent coin toss halves the first action's contribution to value error. Opposite outcomes reproduce its exact mean and equal outcomes retain the endpoint estimates. Mean squared error falls from 0.00348548 to 0.00290456, exactly one sixth.

## Reproduction

Use Python 3.11 or later from the repository root. All inputs are public and finite. The [implementation notes](calculation.md) describe the costs, ideal comparators, and compact tables.

```sh
d=crates/bench/compare/compute/parallel/sensitivity
python3 -BS "$d/test_visits.py"
python3 -BS "$d/report.py" --check
python3 -BS "$d/verify.py"
```
