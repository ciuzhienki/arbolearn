# When More Visits Break a Tie in the Data

In **44 of 105** Contracts fits where the 8- and 128-visit policies disagreed, the two proposed actions had the same number of successful payments across the two observation streams. The long tree gave both actions 39 visits and favored its own choice on all 44. That choice won 22 times and lost 22 times.

This exploratory check reuses the [action comparison](action-cross.md) and its [two panels](action-cross-protocol.md). S and L denote the short and long policies. Each panel has 256 fits per task. Returns start from reset, with 512 steps and discount 0.9.

## Count Observations Separately from Visits

The [task generator](../../../examples/budget/tasks.rs) draws eight rates. A contract pays zero on commitment and its rate on every subsequent step. The [search](../../../examples/budget/pooled.rs) uses 16 Bernoulli observations per contract for its model A and another 16 for its critic B. Write a and b for the success counts of one action. Further tree expansions reuse the fitted means.

For an action with n visits, the [forced chain](calibration.md#how-depth-repeats-a-model-error) gives

```text
u = 9 / 16
w(n) = (1 − 0.9ⁿ) / (0.1 n)
Q(n) = u [a + w(n) (b − a)]
```

Recover a for S from `model_j8 / u` and for L from `(model_j8 + fit_gap) / u`. The prediction contrast divided by u is `w(nL)(bL − aL) − w(nS)(bS − aS)`. Try all 17 × 17 possible B count pairs. Require every matching pair to give the same difference bL − bS. This worked for all 105 disagreements, including three with 15 versus 39 visits. The checker allows 1e−9 in return units for rounding, the critic's stopping tolerance, and the [finite tail](action-cross-protocol.md#check-the-approximation).

In all 44 ties, A favored L by d successes and B favored S by d. The long tree put weight 0.2522 on B, giving L a lead of `u d (1 − 2 w(39))`. The lead grows as the critic loses weight. Seeds 9000068 and 9001013 both had A counts 11 and 13 and a B difference of −2. The switch gained 0.83531 on the first fit and lost 1.00757 on the second.

With equal visits, adding the same amount to both B counts leaves the prediction contrast unchanged. For both examples, every pair `(bS, bL) = (j, j − 2)` with j from 2 through 16 fits the equation. The contrast establishes a tie while leaving the common total k anywhere from 13 through 27. Across the 44 ties the equation admits 14 to 16 possible totals per pair.

## What a Tie Implies

Consider an idealized generator with independent uniform rates and independent Bernoulli observations conditional on each rate. Suppose the controller has only these data, independent calibration, and search randomness. Given **all** A and B counts, a contract with k pooled successes has density proportional to `pᵏ (1 − p)^(32 − k)`, with mean `(k + 1) / 34`. The posterior factors across contracts.

Selecting a pair by search changes which counts appear. Conditional on the count matrix, the selection reveals no additional information about latent rates. Equal totals therefore give the two selected rates identical, independent continuous posteriors. Any choice between them has error probability one half, even if the search is repeated. This gives 22 **expected** errors on 44 such comparisons under these assumptions. The observed split is a separate empirical result.

The archived generator uses finite precision and deterministic streams. Replaying the two example seeds gives B counts of (13, 11) and (14, 12) in S, L order, so k is 24 and 25 respectively. Replay is an audit tool. The seed also reveals the true rates. The probability statement applies only to the hidden-rate model.

Suppose the controller knows the full counts and can sample either tied contract once before choosing between them. Write m for their common posterior mean. A fresh Bernoulli observation succeeds with probability m and then raises that contract's posterior mean by `(1 − m) / 35`. After a failure choose the other contract. The expected gain is about `9 m (1 − m) / 35`, at most 0.06429 return units before cost. The bound applies to every tie. The gain for a particular pair depends on k, which the contrast alone cannot identify. Repeating the fitted payment leaves both posteriors unchanged.

Each count gives wins / losses for L against S, grouped by whether L had fewer, equal, or more pooled successes. The last column measures the gain over always choosing L when the rule switches to S on a tie or when S has more successes.

| Panel | Fewer | Equal | More | Gain ± SE |
|---|---:|---:|---:|---:|
| 9000 | 0 / 9 | 11 / 11 | 20 / 8 | +0.03338 ± 0.01735 |
| 9001 | 2 / 2 | 11 / 11 | 13 / 7 | +0.00581 ± 0.01337 |

The last column uses all 256 paired fits. The comparison still accepted 15 losses, including the largest, 2.86511 at seed 9000171. A new observation can change the payment evidence. Further visits can still improve planning in tasks with later choices.

## Does Agreement within the Tree Identify Risk?

On each disagreement use the [fixed tree explanation](action-cross-protocol.md#explain-the-original-budget-change). Keep L for the entire fit only when every changed state favors L by more than 1e−9 under all eight subsets of the prediction, later choice, and chance terms. The smallest gap is the fitted gap plus the sum of the negative terms. Deleting terms holds the allocation fixed. A new search could visit different edges.

| Task | Panel | Changed Fits | Passed | Losses among Passes | L − S | Checked − S |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 9000 | 195 | 89 | 13 | +0.007179 | +0.002597 |
| FrozenLake | 9001 | 196 | 91 | 12 | +0.006675 | +0.002759 |
| Cliff | 9000 | 256 | 1 | 0 | +0.002316 | +0.000026 |
| Cliff | 9001 | 256 | 2 | 0 | −0.037595 | +0.000010 |
| Contracts | 9000 | 59 | 59 | 28 | +0.038603 | +0.038603 |
| Contracts | 9001 | 46 | 46 | 20 | +0.035819 | +0.035819 |

The last two columns average over all fits, using S on a failed check. The check kept every Contracts loss, gave up most of the lake gain and accepted just three cliff changes. It requires both searches and the fitted comparison. These results support keeping the current defaults.

## When Search Selects the Validation Data

On Contracts seed 9000212, S chose action 1. L chose 7. The long tree gave both 39 visits and favored 7 by 2.93952. Switching lost 0.42115. Stream A recorded 2 and 10 successes out of 16. Does pairing those payments at random give independent confirmation?

Consider one fixed comparison of 16 payment pairs with [the validation rule](../validation.md#what-the-test-protects), unit width, zero margin, and 5% risk. For each of the [seven fractions](../../../crates/validation/src/evidence.rs), compute `(1+f)^wins (1-f)^losses` for L against S. Ties contribute a factor of one. Switch if the average reaches 20.

Reusing A with a uniform random pairing gives 8 wins and 0 losses, 9 and 1, or 10 and 2. These give evidence 27.279, 9.595, and 4.936. Only the first passes. It requires both successes for S to coincide with successes for L. Conditional on the selected counts, this has probability `C(10,2) / C(16,2) = 37.5%`. Permuting records leaves the dependence on search intact. The risk guarantee requires fresh confirmation.

With 16 fresh pairs and independent arms, the same harmful proposal passes with probability **0.03793%**. For this offline calculation only, divide each archived return by the sum of discount weights from step 1 through 511 to recover the payment rates s and l. Sum the probabilities of passing win, loss, and tie counts under the multinomial law with win probability `l(1−s)` and loss probability `s(1−l)`.

Across all 105 fixed disagreements, fresh confirmation accepts an expected 0.00575 of the 48 harmful changes and just 0.548 of the 57 improvements. Reusing A accepts an expected 0.375 harmful changes and no improvements. These are conditional calculations on known cases. The [archive test](../../../crates/bench/compare/budget/test_evidence.py) checks both tails and the totals. Use `--pairs` below to inspect the fitted counts.

## Reproduce

Import the [action comparison](../../../crates/bench/measurements/index.md#budget-action-cross) and run the [diagnostic](../../../crates/bench/compare/budget/evidence.py) with Python 3.11 or later. Append `--pairs` for the two A counts, the difference in B counts, visit allocations, and changes in true expected return. The reconstruction uses only fitted data. To check the individual B counts separately, follow the [sampling order](../../../examples/budget/pooled.rs) for each example seed. Call `observe` twice on the same Contracts scenario and read the second sample's `slots` at the reported short and long action indices.

```sh
data=docs/performance/budget/data
python3 -BS scripts/measurements.py run --group budget-action-cross -- \
  python3 -BS bench/compare/budget/evidence.py "$data/action-cross-cases.csv" "$data/action-cross-states.csv"
python3 -BS scripts/measurements.py run --group budget-action-cross -- \
  python3 -BS bench/compare/budget/test_evidence.py --archive
```
