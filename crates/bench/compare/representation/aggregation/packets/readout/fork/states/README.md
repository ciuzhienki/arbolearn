# Can One Cluster Preserve Both Action Rankings?

At the same point in an episode, a single learned cluster can contain states that favor opposite actions. This happened in **94 of 211 comparable Pendulum groups**. It also occurred with full observations in 28 of 67 groups. CartPole had no such reversals in its 165 comparable groups. These counts document a limitation of a fixed decision per cluster on the recorded cases. The data cannot isolate the contribution of error in the fitted transition probabilities.

This post hoc analysis reuses the [four real paths per start](../README.md). Both panels had already been examined. The [comparison rules](protocol.md) fixed which states to compare and which predictor to use before we computed these tables. No new starts or fitted models enter the analysis.

## Opposite Preferences Inside One Cluster

The [environments](../../../../../../../../envs/src/classic.rs) move deterministically after reset. At the first disagreement we can compare the two actions with the same continuation policy, then repeat with the other policy. A start is **decided** if the same action gives strictly higher total return in both comparisons. A tie in either comparison or a change in direction leaves it undecided.

Group starts by panel, task, training block, view, packet width, cluster, ordered pair of actions, and step of the first disagreement. This fixes both policies and the remaining horizon. A comparable group has at least two decided starts. The two packet widths contribute separate groups. The table sums their counts.

- **Forks** counts starts with a disagreement. **Decided** includes singleton groups.
- **Groups** counts comparable groups. **Split** counts those where distinct recorded states favor opposite actions. **Blocks** counts training blocks with a split.
- **Minimum Misses** sums the smaller of the two preference counts in each group. Even a rule that knew the counts and chose one of the two actions per group would miss at least this many decided starts.
- **Model Misses** counts decided starts where the action with the smaller gap on the learned graph lost both comparisons. **Model Ties** counts equal gaps on those decided starts.

| Task, View, Panel | Forks | Decided | Groups | Split | Blocks | Minimum Misses | Model Misses | Model Ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Position Confirmation | 276 | 102 | 20 | 0 | 0 | 0 | 55 | 0 |
| Cart Position Holdout | 343 | 117 | 15 | 0 | 0 | 0 | 65 | 0 |
| Cart History Confirmation | 342 | 196 | 34 | 0 | 0 | 0 | 85 | 0 |
| Cart History Holdout | 433 | 235 | 39 | 0 | 0 | 0 | 43 | 0 |
| Cart Full Confirmation | 375 | 202 | 36 | 0 | 0 | 0 | 19 | 0 |
| Cart Full Holdout | 402 | 163 | 21 | 0 | 0 | 0 | 0 | 0 |
| Pendulum Position Confirmation | 474 | 271 | 33 | 13 | 6 | 13 | 136 | 0 |
| Pendulum Position Holdout | 493 | 278 | 43 | 18 | 8 | 20 | 122 | 0 |
| Pendulum History Confirmation | 394 | 237 | 39 | 18 | 8 | 23 | 101 | 0 |
| Pendulum History Holdout | 353 | 182 | 29 | 17 | 7 | 18 | 89 | 0 |
| Pendulum Full Confirmation | 391 | 218 | 37 | 13 | 5 | 15 | 97 | 0 |
| Pendulum Full Holdout | 339 | 188 | 30 | 15 | 8 | 15 | 75 | 0 |

The first split in archive order occurs on Pendulum Position in Confirmation, block 0, width four, cluster 29, step seven. Switching from action 1 to action 2 gained 6.62 and 14.85 points on start 9 under the two continuations. It lost 58.92 and 105.75 points on start 31. The learned graph favored action 2 on both starts.

Across the Pendulum groups, the minimum is 104 misses. The restriction to the two recorded actions matters because a third action might outperform both. Positions and velocities can both vary inside a cluster. Even Full compresses many observations into the same cluster. An absence of splits on CartPole gives little information about states with ties, conflicting continuations, or no other comparable start.

## Does Velocity Help on Another Panel?

This check uses only disagreements on the first decision after reset. Position and History then expose the same position because displacement starts at zero. Full also exposes velocity. For each decided Holdout start, take the nearest decided Confirmation start with matching task, view, width, and unordered pair of physical actions. Copy its preferred action. The nearest neighbor search uses position alone or position plus velocity. Coordinate scales come from eligible Confirmation starts. Cluster labels have meaning only within one fit.

**Reset** counts Holdout starts with a disagreement at reset. **Covered** counts decided starts with a matching donor. **Position** and **With Velocity** count correct predictions on that shared set. Gains and Losses count corrections and new errors when adding velocity. Δ averages the percentage point change in accuracy across Holdout blocks with coverage. The standard error uses those block means with the Confirmation data fixed. A dash indicates insufficient blocks.

| Task and View | Reset | Decided | Covered | Blocks | Position | With Velocity | Gains | Losses | Δ ± SE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Position | 17 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| Cart History | 94 | 25 | 25 | 6 | 25 | 25 | 0 | 0 | +0.000 ± 0.000 |
| Cart Full | 64 | 15 | 15 | 5 | 15 | 15 | 0 | 0 | +0.000 ± 0.000 |
| Pendulum Position | 72 | 41 | 41 | 8 | 23 | 20 | 1 | 4 | -7.292 ± 6.283 |
| Pendulum History | 96 | 51 | 47 | 8 | 21 | 24 | 7 | 4 | +6.944 ± 6.005 |
| Pendulum Full | 88 | 48 | 48 | 8 | 26 | 25 | 4 | 5 | -1.562 ± 2.832 |

On Pendulum, adding velocity gave 69 correct predictions against 70 with position alone across 136 covered comparisons. The direction varied by view. On CartPole both predictors were correct on all 40 covered comparisons, with no coverage for Position. The views and widths reuse starts and the predictors reuse donors. The counts do not provide independent trials. Membership in this sample also depends on the original policies disagreeing and both continuations supporting a strict preference. The check gives no consistent evidence that adding velocity to this predictor helps.

## What Remains Unidentified

A mismatch with the learned graph can arise from a cluster merging different states, finite data, the discount, the horizon, or differences between the frozen policies and the graph's optimal continuation. Subtracting Minimum Misses from Model Misses cannot separate those sources. Different training blocks fit different partitions, so comparing their cluster numbers would mix unrelated states.

An [earlier Bellman check](../../../../bellman.md) used constant and coordinate probes on other training blocks. To test estimation error here, freeze each fitted partition and its value function. Reuse the 1,024 independent uniform transitions per block from the [packet experiment](../../../../aggregation.rs). For every cluster and action record the count, sum, and sum of squares of the one-step target `reward + discount × V(next cluster)`. Use zero continuation at true terminals and retain it at time limits. Preserve [episode boundaries](../../../../crossfit.rs) for uncertainty estimates and flag missing support. Comparing these targets with the fitted values tests prediction under the collection distribution.

The archived positions and velocities come from rounded observations. Isolating the effect of a hidden velocity would require paired simulator states with the same position, visible history, and remaining horizon.

## Reproduce

The [review script](review.py) reuses the parent archive and its consistency checks. The export retains all 6,144 paired starts, including undecided cases. It adds preference counts, model choices, and the contributing donor identifiers. Zero donors means an eligible test case had no matching example. An empty donor field marks a case outside that test.

```sh
d=crates/bench/compare/representation/aggregation/packets/readout/fork/states
python3 -BS "$d/tests.py"
python3 -BS "$d/review.py" --readme
python3 -BS "$d/review.py" --pairs > states.csv
```
