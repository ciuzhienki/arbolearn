# Stop Simulating Proposals That Cannot Win

A repeated sweep gives each proposal a fixed number of fresh visits. For an action-only decision, [bounded final means](../../../../../src/root/_samples/bounded.rs) can prove that a proposal cannot win even if every remaining trial favors it. The [experiment](../../../../../crates/bench/compare/settled/sweeps/bounded_sweeps.rs) compares three ways to choose the same original slot.

| Method | Work |
| --- | --- |
| Full | Run `SampledPlanner::repeated_sweep` to completion and read `best_slot`. |
| Round | Stop after a complete round once `BoundedReturns::settled_slot` certifies the first maximum. |
| Slots | At every round boundary, remove impossible winners using `BoundedReturns::contenders`. Stop when one slot remains. |

All **1,920 paired decisions agreed** across the four seed blocks. The checks compare candidate identity and simulator RNG state on every requested visit, reward bits and step counts on every executed trial, and the surviving original slots at every round boundary. Scores and training labels still require full sweeps. Equal quotas make the visit winner the first maximum by mean. The default greedy teaching rule can distribute mass over ties.

[An incomplete round](partial/README.md) changes the decision rule. If just one slot gets an extra visit, the visit rule must choose that slot. The certificate here assumes equal quotas and compares final means. Even a complete round can change the winner when returns are noisy.

## Savings on Fresh Seeds

Each range spans six cells, two confirmation blocks times three simulator schedules. The last column counts roots saving no steps among the 192 per task and setting. Percentages divide omitted work by the complete cost in each cell. All roots enter the denominators. A CartPole trial can end early, so trial count and environment steps measure different costs.

| Task | Slots × Rounds | Round, Steps Saved | Slots, Steps Saved | Slots, Trials Saved | Zero Savings |
| --- | ---: | ---: | ---: | ---: | ---: |
| CartPole | 8 × 16 | 14.86--15.72% | 17.28--18.67% | 17.60--19.31% | 6 |
| Pendulum | 8 × 16 | 5.66--6.25% | 11.40--12.72% | 11.40--12.72% | 0 |
| Pendulum | 48 × 4 | 0% | 10.45--12.60% | 10.45--12.60% | 21 |
| Binary, common bounds | 8 × 16 | 0--2.15% | 4.47--8.01% | 4.47--8.01% | 12 |
| Binary, known safe payout | 8 × 16 | 4.69--19.14% | 42.65--46.66% | 42.65--46.66% | 0 |

With 48 Pendulum proposals, at least two slots remained possible until the last round on every root. Many other slots could already be ruled out. On Sequential seed 28493003 the slot rule still ran all 192 trials. The [summary](../../../../../crates/bench/measurements/samples.md) (`summary.csv`) includes every block and the paired mean and standard error of steps saved per seed. The [case list](../../../../../crates/bench/measurements/index.md#budget-settled-sweeps) retains every root where slot pruning saved no extra trials over Round, plus every incorrect choice in the negative control. A compressed index of −1 means the negative control did not run for that task or schedule.

The same checks run [`SampledPlanner::recommend_bounded`](../../../../../src/rl/planning/proposals/_sweep/bounded.rs) on every root. The planner must return the same physical action and execute exactly the certified subsequence of the full tape. The [cost of maintaining the intervals](../../../regression/compact/README.md) is separate from the cost of simulation. In the [end-to-end CPU comparison](timing/README.md), the bounded method helped both control tasks and slowed down both inexpensive controls.

## Why Original Positions Matter

Let `j` be the earliest slot with maximum lower mean `L`. A different slot `i` can still win if its upper mean exceeds `L`, or if it equals `L` and `i < j`. Use the final rounded means. As observations replace hard limits, floors can only rise and ceilings can only fall. At the same maximum floor the earliest maximizing index can only move earlier. A discarded slot can therefore never return. Keeping its stale interval or excluding it from subsequent checks gives identical survivors if original order is preserved. The experiment verifies both against the full draw sequence.

The proposal sampler and every scheduled seed remain unchanged. The auxiliary `Tree` advances through each original position, including discarded ones. It uses an admissible lower endpoint to advance past each skipped trial. Only executed returns reach the certificate. No estimate, label or action is read from the auxiliary tree. Fixed coverage makes the request sequence independent of these endpoints. This reasoning does not apply to a UCT tail, halving or a callback that depends on batch composition or prior calls.

**Skipping a seed can change the physical action.** In a deliberately broken Sequential control, only executed trials advance the simulator stream. On 64 confirmation roots this changed 22 winning slots and 12 physical actions with common binary bounds, and 43 slots and 25 actions with the known safe payout. On seed 28493006 the common-bound winner changed from slot 5 to 1, switching arms. On 28493003 it changed from 3 to 1 but both proposals represented the same arm. Keep repeated physical proposals distinct. BySlot and Shared use the original slot and round or the original round respectively.

## Protocol

Use the [CartPole](../../../../../examples/cart_pole.rs) and [Pendulum](../../../../../examples/continuous.rs) controller formulas with an unfitted standard Gaussian proposal. Each fresh terminal visit scores a complete controller episode. CartPole pays 1 per step through a 500-step cap, giving [1, 500]. Pendulum runs 200 steps. Its per-step cost is at most π² + 0.1 × 8² + 0.001 × 2², below 17. Use [−3400, 0]. The [binary task](../../../../../examples/repeated.rs) draws each physical arm with probability one half. The risky arm pays 0 or 10 with equal probability and the safe arm always pays 6. Compare [0, 10] everywhere with [6, 6] on safe slots only. No bounds are estimated from samples. Any real deployment must guarantee the bounds on the **entire** backed-up value including bootstrap terms.

Each block contains 32 consecutive root seeds. The earlier Round experiment used blocks starting at 28491000 and 28492000. Replay those blocks for Slots and confirm unchanged on 28493000 and 28494000. Use Sequential, BySlot, and Shared with the same seeds. Pair within each cell. Repeated use of a seed across modes, bounds or tasks does not add independent evidence. Both paths use a root batch of 32 and terminal trials with no leaf inference.

These are simulation and step counts for successful, input-determined callbacks. A skipped callback might have failed. The comparison measures a fixed-sample decision and gives no guarantee about population value, throughput, elite selection, or fitting.

## Reproduce

Run the [combined check](../../../../../scripts/bench/settled-sweeps) from the project root. It needs the local measurement cache, locked Cargo dependencies, Python, and GNU patch. It creates the probes in a disposable source tree and keeps fresh logs and CSVs under the printed directory in `archives/lab/`. The [reporting script](../../../../../crates/bench/compare/settled/sweeps/summary.py) compares the results from four complete panels. The check also compares the partial-round certificates and runs both follow-ups below.

The original x86-64 measurements used Rust 1.100.1 with test debug information disabled. A repeat on HW4 with Rust 1.101.0 matched every stored comparison table.

```sh
scripts/bench/settled-sweeps
```
