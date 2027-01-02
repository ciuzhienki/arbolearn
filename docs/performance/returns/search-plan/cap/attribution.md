# Where Did the Decision Cap Lose Return?

**The largest Cliff loss survives a change of final multiplier.** At seed 31848232, state 15, the capped search C preferred action 1 to action 0 on both prior and Q. Both actions had 48 visits. No nonnegative multiplier on C's final Q can recover the uncapped search M's action 0. The [reset calculation](README.md#why-can-a-zero-continuation-change-play) traces 1.65972 of the 1.66040 loss to extra falls.

This is a follow-up to the [decision cap experiment](README.md). Both searches use the same fitted return plan and 128 visits per root. C stops at the next decision when the remaining return weight reaches zero. We use the archived final statistics to locate disagreements and the true dynamics to account for their cost.

## Count Fits and Roots Separately

Each Cliff fit produces one policy with 37 decisions. In the two fresh panels **26 of 512 fits** changed policy, with **31 changed roots** among 18,944 searches per arm. Every change occurred at a fitted horizon of two. The two replay panels are separate checks.

For each changed root the archive contains the priors, visits, Q, and final multiplier for both searches. [Play](../../../../../src/search/_root/_play.rs) first restricts the choice to the most visited actions. Both arms always have two leaders at 48 visits each and two other actions at 16. Among the leaders, compare `log(prior) + multiplier × Q`. The benchmark uses zero Gumbel draws.

The columns below count changed roots where the indicated combination picks C's action. The three letters give the sources of visits, Q and multiplier, in that order. For example, **MMC** substitutes C's final multiplier into M's completed search. **MCM** substitutes only C's Q. The minimum score gap across all eight combinations on the fresh panels exceeds 0.00059.

| Panel | Changed Fits | Changed Roots | MMM | MMC | MCM | MCC | CMM | CMC | CCM | CCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [31843000, replay](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 9 | 9 | 0 | 6 | 1 | 9 | 0 | 6 | 1 | 9 |
| [31844000, replay](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 8 | 9 | 0 | 8 | 1 | 9 | 0 | 8 | 1 | 9 |
| [31847000, fresh](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 8 | 11 | 0 | 10 | 1 | 11 | 0 | 10 | 1 | 11 |
| [31848000, fresh](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 18 | 20 | 0 | 16 | 3 | 19 | 0 | 16 | 4 | 20 |
| Both fresh panels | 26 | 31 | 0 | 26 | 4 | 30 | 0 | 26 | 5 | 31 |

The **26 of 31** matches in MMC count roots. This substitution uses C's realized scale after both searches finish. It gives no estimate of the choices a search would make with a different noise estimator throughout. Only roots where play changed have detailed traces.

The [improved training target](../../../../../src/search/_route/_values.rs) assigns mass proportional to `prior × exp(multiplier × Q)` across **all four** actions. Reconstructing that target gives total variation distance above 1e-9 between M and C at all 31 roots. Between MMC and C, 19 still exceed that threshold. These are calculated training probabilities. The benchmark played the deterministic recommendation and measured the complete policies M and C from reset.

## Account for Every Changed State

To avoid counting a fit's full return change once per changed state, use the finite-horizon performance difference identity. With `h` decisions left, let `V[h]` be the true return under M, starting with `V[0] = 0`. At each state compare one C action followed by M with the M policy throughout.

```text
advantage[h,s] = reward_C(s) + 0.9 × E_C[V[h−1,next] | s] − V[h,s]
```

For each changed state, sum its advantage over the 512 steps, weighting step `t` by `0.9^t` times the probability of being there under C and using `h = 512 − t`. This includes repeat visits and assigns zero to unreachable changes. The continuation terms cancel when summed over states. The [script](../../../../../crates/bench/compare/budget/return_plan/cap/attribution.py) checks the result against each archived C minus M return to 1e-9. The attribution uses C's occupancy. Changing the reference policy can redistribute the contributions.

The groups classify **observed** action changes by the final readout check. Each cell gives the number of roots and the sum of their contributions divided by **all fits** in the column. These means add to the paired return difference up to rounding.

| Group | 31847000, 256 Fits | 31848000, 256 Fits | Fresh, 512 Fits |
|---|---:|---:|---:|
| Same visits and Q | 6 / +0.000006969 | 6 / +0.000018684 | 12 / +0.000012827 |
| Different Q, MMC matches C | 4 / +0.000004685 | 10 / +0.000006726 | 14 / +0.000005706 |
| MMC misses C | 1 / −0.000007696 | 4 / −0.006462748 | 5 / −0.003235222 |
| All changed roots | 11 / +0.000003958 | 20 / −0.006437337 | 31 / −0.003216690 |

Three of the five misses contributed gains. Their signs and sizes matter more for the observed mean than the agreement count alone.

| Seed | State | M → C | Contribution to Return | Which Substitutions Match C? |
|---|---:|---:|---:|---|
| 31847107 | 7 | 1 → 2 | −0.001970 | Q and multiplier together |
| 31848089 | 3 | 0 → 1 | +0.001643 | Q alone |
| 31848141 | 19 | 0 → 1 | +0.002825 | Q alone |
| 31848185 | 22 | 2 → 1 | +0.001470 | Visits and Q together |
| 31848232 | 15 | 0 → 1 | −1.660401 | Q alone |

At 31848185, M gave action 1 only 16 visits. No final scale can put it among M's leaders. In the opposite direction, C's winner beats M's on both prior and Q at the last four roots in the table. Changing only C's scale cannot reverse those four choices.

## Can Search Safely Skip the Tail?

At the boundary the incoming discount is zero. A later prediction can still change the [noise estimate](../../../../../src/alloc/_noise.rs). [Backup](../../../../../src/search/_backup.rs) measures a prediction against the nearest preceding decision. The path between those two nodes can lie entirely beyond the zero discount. Both new decision estimates and chance afterstate estimates count. [Halving](../../../../../src/search/_root/_quota.rs) and [interior selection](../../../../../src/search/_route/_single.rs) use the estimate before the final readout. The archived snapshots cannot identify the first search step at which these paths diverged.

Consider four serial visits with two candidates, prior odds 3 to 1, zero Gumbel draws, horizon one, and zero predicted values. Action 0 ends at reward zero. Action 1 pays one and reaches a forced decision. Both actions get two visits and Q stays at (0, 1). The first live prediction contributes a residual of one. The next transition from the forced decision pays three. Two models agree through the cutoff and differ only in the unseen child's kind.

- A true terminal contributes no sample. The multiplier is 2 and exceeds `ln(3)`, so action 1 wins.
- A live decision or chance prediction adds residual three. The multiplier becomes `2 × sqrt(2) / sqrt(10)`, below `ln(3)`, and action 0 wins.

No calculation using only the visible prefix can preserve both uncapped choices. A different rule can reproduce C for **serial** visits in fresh, unshared trees with deterministic row-independent predictions, a fixed visit budget and no resource limits or early stops. Starting with the first visit, omit both the squared residual and sample count for predictions whose path has **more than** H decision parents. Keep the intervening chance estimates and the first decision at H. With identical prefix statistics the next visit takes the same prefix. On reaching an existing boundary both searches charge one visit and return the same fixed value through its incoming edge. This preserves the prefix by induction. Descendants, work and the boundary node's own mean may differ. Filtering residuals alone still spends the prediction rows.

## Why Packets Break the Serial Argument

The [Rust regression test](../../../../../src/rl/planning/_lambda/_tests/plan.rs) isolates a second mechanism. The Cliff searches above used single visits. This separate example has two equally likely root actions, 128 visits, horizon one, zero Gumbel draws, and unit discount. All predictions and every residual are zero.

- Action 0 reaches a chance node with probabilities `(95, 32, 1) / 128`. The common outcome enters a forced loop paying zero. The others terminate with rewards −1/32 and 1, whose weighted contributions cancel.
- Action 1 immediately pays −1/256 and ends.

A [new request](../../../../../src/search/_route.rs) in the loop accepts one visit per packet. With root spill the unused units return to the driver. A cached cutoff can accept every visit offered. Both searches eventually give each root action 64 visits, including one initial prediction on each.

| Packet | Search | Outcome Counts | Q of Action 0 | Played |
|---|---|---|---:|---:|
| 1 | M and C | 47, 15, 1 | 0 | 0 |
| 4 | M | 47, 15, 1 | 0 | 0 |
| 4 | C | 47, 16, 0 | −63/8128 | 1 |

With packets of four, both searches reach outcome counts (34, 12, 0). M has root counts (47, 49) and offers action 0 three visits. C has (47, 47) and offers it two. [Chance allocation](../../../../../src/search/_chance.rs) uses deficits at the offered total. In M these are (303, 32, 49) in units of 1/128. After two units go to the common outcome its deficit is 47, so the rare outcome takes the third. C never covers that outcome. Its covered outcomes average −1/127. Blending the initial zero once gives `(63/64) × (−1/127)`. The model probabilities and the scoring scale stayed fixed throughout.

## Reproduce the Checks

From the repository root, use the existing archive and standard Python library. The default report gives panel counts, mean contributions, cases where no final multiplier can recover an action, and the exact packet calculation. The last command emits all 49 changed roots including the 18 replay roots. The CSV groups `same`, `match` and `miss` follow the contribution table in order.

```sh
study=crates/bench/compare/budget/return_plan/cap
archive=docs/performance/returns/search-plan/cap
python3 -BS "$study/test_review.py"
python3 -BS "$study/attribution.py" "$archive"
python3 -BS "$study/attribution.py" "$archive" --roots
```

To run the packet example against the planner itself, use the targeted test.

```sh
cargo test --locked --offline -p arbolearn --all-features --lib \
  a_decision_cutoff_changes_packet_capacity_even_with_zero_residuals
```
