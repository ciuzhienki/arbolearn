# Calculating the Visit Comparisons

## Binary Reduction

Let a and b be the two mean rewards, p the first prior probability, and λ the fixed penalty. Write d = a − b. The [two-action evaluator](visits.py) sets

```text
R = √(λ² + d² + 2dλ(2p − 1))
V = (a + b + R − λ) / 2
π₁ = 2λp / (λ − d + R)
μ₁ = (1 + (d + λ(2p − 1)) / R) / 2.
```

Substituting z = V + λ in the [mass equation](protocol.md#rule) gives the upper quadratic root. Differentiating V with respect to a gives μ₁. At equal scores return that common score and the prior in both vectors. The evaluated penalties, priors, and rewards lie in a bounded numerical domain. Extreme priors or penalties can cause cancellation in these expressions. This implementation covers only the registered examples.

Assume both estimated coordinates have independent errors and the counts were chosen in advance. Replacing the value by its tangent, the variance due to coordinate i is μᵢ²σᵢ² / nᵢ. Increasing nᵢ to nᵢ + 1 reduces this by μᵢ²σᵢ² / (nᵢ(nᵢ + 1)). The common upper bound σᵢ² ≤ 1/4 follows from the binary reward law. With action counts n and m, use the first coordinate when its normalized weight exceeds

```text
√(n(n + 1)) / [√(n(n + 1)) + √(m(m + 1))].
```

This compares the two marginal reductions with weights μ for Slope and π for Mass. For a target tracker the corresponding threshold is (n + 1/2) / (n + m + 1). Regularized follows the [range convention](../../../../../../src/alloc/_regularized.rs). With two distinct scores the higher maps to one and the lower to zero. Tracking uses the [standardized scale](../../../../../../src/search/_reference.rs) with the same midpoint prediction on each observation. Both controls use the same final fixed-penalty readout as the other methods.

## Integer History Weights

Each [state](visits.py) records visits n to the first action and successes i and j on the two actions. After k draws the second count equals k − n. These are sufficient statistics because the prior, rules, and physical order remain fixed within a run. Start with the four outcomes of one visit to each action. For an action with true mean r / 16, multiply incoming mass by r on success and 16 − r on failure. Merge all paths reaching the same state by addition. The sum at depth k must equal 16ᵏ. Swapping slot order changes priority only on ties. One run gives first priority to the first logical action and another to the second.

The [analysis](analysis.py) forms each fixed-count law directly as a product of two binomial distributions. The redraw diagnostic weights these fixed-count errors by the terminal count distribution of each adaptive method. Keeping only the counts removes any dependence of the replacement outcomes on the chosen counts beyond the sample sizes themselves. For any fixed split this reproduces the original risk.

For the privileged dynamic reference, set the terminal cost to squared value error. At each earlier state compute the expected cost of each next action under its true success probability and take the minimum. Average over the mandatory initial outcomes. These choices can exploit knowledge of the true value to steer what gets reported. Allowing the reference to return that value directly would make the comparison trivial.

## Budget and Reproduction

All ordinary policies pay B independent outcomes per request. Each adaptive policy makes B − 2 allocation decisions. Every policy produces a final label and value. These are model-call budgets. The enumeration software computes the five adaptive choices together for reuse across cases. The calculations give no deployment timing. For each budget, prior, and penalty, Tuned searches B − 1 splits on eight development pairs. This gives 2,688 split and pair evaluations across the design. Each integrates all outcomes. The primary comparison uses 120 evaluation settings and seven ordinary methods. The three-action check is separate.

The [table builder](report.py) exports three summaries. It prints numbers with 12 significant digits. The [tests](test_visits.py) compare small complete outcome sequences with the merged paths. The [additional check](verify.py) uses 40-digit decimal arithmetic after inspecting the sole positive comparison. It recomputes 45 errors at 32 draws and penalty 1/2. It solves a quadratic for π₁, forms μ from π² / p, and propagates expected terminal errors backward. It also verifies the visit inequalities behind the Low failure. This is a numerical cross-check on the original cases.

| Table | Meaning |
| --- | --- |
| [Decisions](../../../../measurements/samples.md) (`decisions.tsv`) | The best ordinary alternative for each budget and penalty, the local signal, and losses relative to Tuned |
| [Summary](../../../../measurements/samples.md) (`summary.tsv`) | Equal-weight means of the 15 cases for each method, including signed bias, expected visits to the first action, and the independent redraw diagnostic |
| [Cases](../../../../measurements/samples.md) (`cases.tsv`) | The target value, first probability and derivative, selected fixed count, each value error, adverse outcomes, and privileged bounds |

The case columns with `common` use the exact gradient at the true means. Columns with `known` additionally use the true standard deviations. Both linear costs use the actual per-draw variances at the indicated counts. The `fixed` and `adaptive` columns are the optimal privileged errors for the two information patterns. To generate the 840 individual rows and compact tables offline, use the [reproduction commands](README.md#reproduction) with `--out NEW_DIRECTORY` added to the table command.
