# Which Defaults Earn Their Cost?

**Keep the search and training rules. Change how we compute some of their results.** We found a faster way to allocate opening visits and two rounding errors that can change an action. We also found cases where collecting different transitions mattered more than fitting the same transitions again.

The [earlier work](feedback.md) asked when to spend more on a decision. Here we first challenge the underlying rules. A candidate must also compete with a tuned fixed method and, where possible, a direct decision without a tree. The units of gain differ across studies.

## What Can Enter the Library?

| Level | Evidence Required | Decision Here |
| --- | --- | --- |
| 1. Investigate | A mechanism, a measurable benefit, and a way to disprove it | A [linear dynamics model](../../crates/bench/compare/compute/history/first/README.md) for a first policy under sparse observations |
| 2. Experiment | A reproducible implementation, controls, costs, and a stated failure case | [Online averages](../../crates/bench/compare/compute/history/triangle/README.md) as a separate inference model |
| 3. Support an option | A clear contract, a reason to pay the cost, tests of boundaries, and a maintenance path | [Freeze an imported model](../../crates/burn/src/_inference/policy.rs) without constructing another learner |
| 4. Recommend under stated conditions | Repeatable gains against relevant alternatives with a known scope and tolerable losses | [Compare direct forecasts](../../crates/bench/compare/compute/width/controls/README.md) first when two fitted tables already cover every action |
| 5. Use by default | Independent tasks, seeds, and budgets with useful net gains and acceptable risk, or a verified implementation of the same rule | [Skip redundant opening work](../../crates/bench/compare/compute/width/opening/README.md) under the existing eligibility checks |

These decisions concern the stated use. A supported interface for applying weights says nothing about which weights to choose. Keep the [alpha stability labels](README.md#what-to-use) separate.

Freeze the smallest useful gain, affordable loss, and costs before tuning. Pair methods on independent histories or positions. Aggregate repeated conditions within each unit. Reserve separate data for selection, validation, and confirmation. Count discarded fits, probes, model rows, simulator steps, memory, and time. Correct for the planned comparisons. Stop early when the screen fails. Report the original decision even when a later analysis suggests a better test.

For a replacement, measure large losses on the same histories as the incumbent. Measure absolute regret and the lower tail of return at first deployment. Report both the population loss rate and what happens when a move changes. Keep exact counterexamples as limits on a claim. Their frequency in a constructed test says little about their frequency in use.

Use the [six research stages](research.md#research-stages) alongside these levels. A mathematical construction can justify another experiment before it is ready for use. The [engineering review](parallel.md) reports which operations preserve their outputs and where a change still carries practical risk.

## What Should Search Spend?

The reference for play uses Sequential Halving, up to 16 candidates, Tracking inside the tree, Standardized values, and no root noise. The cap limits work. It has no universal optimality guarantee.

| Choice | Evidence at the Tested Budgets | Decision |
| --- | --- | --- |
| Root schedule | [Eliminating one action at a time](../../crates/bench/compare/compute/width/rejects/README.md) recovered −0.40% of development regret. The adjusted interval runs from −5.42% to +4.63%. Time rose 2.64%. | Stop this schedule. The interval still allows a useful gain. |
| Width | In [Dots and Boxes](../../crates/bench/compare/compute/width/divisor/README.md), a cap of four reached an optimum 660 times and chose one 496 times. With 16 the counts were 1,024 and 442. Scheduling gained 69 hits by moving from four to 16. | Keep 16 as a compromise. Measure admission and final regret separately. |
| Allocation | [Fixed controls](../../crates/bench/compare/compute/width/defaults/README.md) included narrower searches with strong priors. One saved time and gained 0.01099 but lost 100 wins in 8,192 positions. | Keep Tracking. The gain depends on prior quality. |
| Backup | [Removing the prediction](../../crates/bench/compare/compute/width/prediction/README.md) cost 29.78% of development regret. [Squaring visit weights](../../crates/bench/compare/compute/width/agreement/README.md) helped storage on just ten decisions. | Retain one initial vote and visit weights. |
| Final choice | [Removing the prior from the last comparison](../../crates/bench/compare/compute/width/recommend/README.md) lost 0.00377 of the available payoff on validation. | Retain the native comparison and proofs. |

The protection against harm can be uncertain even when the point estimate looks safe. In the narrower search above, the loss rate among changed moves was 3.83% with an adjusted upper limit of 5.21% against a 5% limit. Among changes in payoff, the observed rate was already 24.51%. The two questions lead to different diagnoses.

### Does the Unit Change a Decision?

Standardized search pools errors across movers. [Rescaling one player](../../crates/bench/compare/compute/width/axis/README.md) changed 44 of 512 moves. In 30 cases a different player made the root decision. Rescaling all players together changed none. When payoff units differ, compare normalizing each player's scores and bounds by a known positive range before search. That control preserved the choices under the tested unit changes. Per-player error scales did too, but took 13.31% more time than the reference under individual changes.

The choice of denominator matters. With the original units, the per-player rule gained 3.12% of development regret over selected fixed controls, yet lost 0.00600 on average as a fraction of the full payoff range. Only eight selection instances per family fixed the weights. Neither estimate supports a change.

## What Should a Learner Remember?

[Burn defaults](../../crates/burn/src/dqn.rs) use Double DQN, a discount of 0.99, a learning rate of 0.001 and a target copy every 100 updates. H14 denotes a 14-step control in the studies. Many comparisons use 0.95 and 0.004. Keep the Huber loss and hard copies. [Recomputing gaps](../../crates/bench/compare/compute/history/retarget/README.md) helped ranking, but empirical targets alone remained competitive. [Matching target age](../../crates/bench/compare/compute/history/lag/README.md) left little benefit from averaging three targets.

[Taking the lower score for each action](../../crates/bench/compare/compute/history/minimum/README.md) before maximizing improved seven of eight means over tuned DQN and Double DQN on unseen states. All eight adjusted intervals included zero. The worst paired loss was 0.05192. The winner among target periods depended on the task. The trial gives no general ordering of the two controls. It compares procedures with equal training updates. Ordinary DQN can omit one projection of live successors.

[An extra shared output](../../crates/bench/compare/compute/history/additive/README.md) gained 0.04518 on one delivery problem at equal updates. Against a larger step size, averaged weights and extra updates within an estimated time budget, the change was −0.02603. This tests complete procedures. It cannot attribute the reversal to any one change.

[Fitted Q iteration](../../crates/bench/compare/compute/history/fitted/README.md) beat an online parameter average in mean return at both stops on both tasks. It lost at least 0.025 on 23 to 35 of 224 histories per comparison. Its worst paired loss was 0.11775. These reused histories support a diagnosis only.

For a first policy on unseen states, fitting immediate rewards and transitions separately gained 0.14567 over fitted Q as a fraction of the gap from uniform to optimal play. The adjusted lower limit was 0.11890. Changing the dynamics left 18 high-regret histories out of 160 on each of two tasks. The screen allowed seven. [Removing sampling noise](../../crates/bench/compare/compute/history/attribution/README.md) still left six and nine. Giving every action equal coverage with exact expectations removed the remaining cases.

With real samples, [balanced collection](../../crates/bench/compare/compute/history/design/README.md) at 90 calls gained 0.03148 over independent draws. The adjusted lower limit was 0.01040. At 540 calls the gain fell to 0.00180. Use a balanced sweep as a control where a simulator permits it. Neither budget established a quarter fewer calls.

## What Changed in the Library?

- The [integer guide](../../crates/bench/compare/compute/parallel/feedback/batch/guide/README.md) cut sampling time by 46% to 49% for 16,384 draws with cheap score lookup on two CPUs. Four draws gained little. Ordered requests, actions, and random states matched.
- [Local bounds in value iteration](../../crates/bench/compare/compute/width/screening/README.md) cut median solve time by 89% to 90% on fitted inventory and 58% to 61% on a periodic extension. The [current default](../../crates/bench/compare/compute/width/screening/permanent/README.md) can certify winners across all later sweeps. It caps extra storage at 48 bytes per state and one eighth of model storage on both measured hosts. Choose `dense_value_iteration` to avoid the extra storage or `screened_value_iteration` to apply just the one-step bound.
- The first halving pass skips value completion when the eligible missing values must tie. The median time reduction across blocks of complete games was 7.3% on x86-64 and 8.2% on AArch64. The checked decisions and model work matched.
- [Preserving a constant return](../../crates/bench/compare/compute/width/constant/README.md) removed 180 action changes in 1,024 constructed pairs. On each CPU all 15,308 moves in ordinary games matched the previous implementation. A constant second coordinate cost 10.47% more time on x86-64 in a separate diagnostic.
- The [weighted target](../../crates/burn/src/dqn/_root.rs) stays within the range of scores with positive mass before any policy cost. The [regression test](../../crates/burn/src/dqn/_tests/_rules/readout.rs) covers an action change after one update. The default greedy rule needs no extra reductions.
- [Importing one policy](../../crates/bench/compare/compute/system/deployment/README.md) saved about seven microseconds through the first batch on the tested CPU. The test says nothing about steady inference speed.

Use the [measurement guide](../../crates/bench/measurements/README.md) to verify the named groups or collect new observations. A successful review can reproduce a failed screen.
