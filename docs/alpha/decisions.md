# Decision Quality on CPUs

**The most consistent gain came from averaging predictions across training.** Ranking helped on some tasks. The stability rule showed no clear benefit over using a partner's clock on any of the three tasks. Search benefited from extra risk observations, with an important tradeoff between avoiding penalties and getting stuck.

The results below concern specific finite tasks. The learner, search defaults, and GPU recommendations are unchanged. The tests use fresh seeds within the same tasks. Training and calibration can access every live state.

See the [next comparisons](compute.md) for entirely new states, direct policy transfer, predicted gains from spending visits, and recovery of online averages. The [follow-up studies](adaptation.md) compare search schedules at equal cost, reuse of historical observations for ranking, and the chance that interrupting a skill causes a new failure.

The [subsequent tests](feedback.md) bound the return of selecting one average per fit. They also check how early observations change search priorities, how risk transfers across policies, and which training differences survive a restart.

The [default comparisons](foundations.md) revisit this evidence under stronger controls. Separate the choice of a training rule from the choice of weights to deploy. The [policy constructor](../../crates/burn/src/_inference/policy.rs) can now freeze a model already in memory without building a second learner.

The [planning and execution review](parallel.md) distinguishes policy quality, the cost of drawing an action, and the error of a training label. The [new evidence](diagnoses.md#training-batches) also separates the speed of a fixed training batch from the explanation for that speed. For the current library defaults see [what is ready](parallel.md#what-is-ready).

For [scored draws](parallel.md#when-to-plan-the-score-batch), the cost bound concerns the queries needed to return independent actions. For [training](parallel.md#reuse-the-replies-for-a-gradient-and-one-payoff), a nonnegative unbiased label has a different error bound. For [device execution](parallel.md#when-does-device-work-pay), changing where a row runs preserves the same backup. These distinctions allow a library option and a faster execution path without replacing the decision rule.

## Learning Action Values

All five experiments used a 127-unit MLP, Adam at 0.004, discount 0.95, and one shuffled transition per legal state-action pair in each update. The [original Burn tests](../../crates/bench/compare/training/quality/README.md) used different batches. Training targets come from sampled transitions. The offline evaluator integrates each greedy policy for 256 steps under the true task dynamics. An improvement in mean return may hide a loss at the reset state.

| Question | Evidence | Limit |
|---|---|---|
| [Does a smaller loss mean a better decision?](../../crates/bench/compare/training/quality/refresh/decisions/README.md) | At period 28 the ranking auxiliary raised late Huber loss in all 256 FrozenLake pairs. The Double DQN policy won 183, tied 43, and lost 30. Optimal-action regret fell from 0.01028 to 0.00341. | Targets change with the fitted learner. The DQN comparison had a negative mean change. |
| [Can a clock exploit its own observations?](../../crates/bench/compare/training/quality/refresh/decisions/exchange/README.md) | Exchanging schedules between independent fits preserves both copy rates and target ages. FrozenLake lost 0.00208 when it used its own clock. | Neither of the other two tasks showed a clear effect. The partner clock is an offline control. |
| [How should we choose a checkpoint?](../../crates/bench/compare/training/quality/refresh/decisions/selection/README.md) | Selecting by regret on sampled validation labels improved two tasks relative to validation Huber error. Averaging nine Q predictions improved all three relative to the final Huber policy at period 28. | The selector pays for eight new draws per state and action. The deterministic cliff reveals its exact model. |
| [Can we use a single forward pass?](../../crates/bench/compare/training/quality/refresh/decisions/selection/single/README.md) | On two new panels, a refitted output layer reproduced 62,464 of 62,464 teacher actions. The mean return gains over the last model were 0.241 on the cliff, 0.0206 on the lake, and 0.740 in inventory. | Withholding about one third of states from the correction changed 887 of 20,808 choices there. Weight averaging alone also improved all three means. |
| [Does the gain survive a stronger reference?](../../crates/bench/compare/training/quality/refresh/decisions/selection/size/README.md) | Against the best step on previous seeds, one model with averaged weights gained 0.322 on the cliff, 0.02842 on the lake, and 0.530 in inventory. All three adjusted intervals were positive. | Individual policies lost on 38 lake seeds and 36 inventory seeds. The fixed reference could finish training earlier. |

The five experiments used 39,936 fits before replications. These include 30,720 for objectives and timing, 3,072 for checkpoint selection, 1,536 for compression, 3,072 for exchanging schedules, and 1,536 for the tuned reference. Each experiment used its own local seed commitment and a separate family of primary comparisons. The designs and counts appear in the linked protocols. None had an independent external seed custodian.

## Risk and Progress

The [original comparison](../performance/generalization/transfer-budget/slippery/README.md) found 116 losses to ordinary UCT in 1,024 pairs. [Probing full commands](../performance/generalization/transfer-budget/slippery/adaptive/README.md) reduced this to zero in the same comparisons and on a new panel. Uniform probes also achieved zero. Compared directly to the previous first-step veto, Adaptive still lost 26 times on the fresh seeds.

Changing the dynamics and remapping the skill on a [shuffled graph](../performance/generalization/transfer-budget/slippery/adaptive/shift/README.md) exposed many more failures. The following independent panels each contain 192 training histories. The calibration phase samples eight outcomes of every primitive at every live state, costing 1,184 calls. All online probes, complete simulations, and partial simulations count toward the cap of 96 or 768 primitive calls per state.

| Test | Main Observation |
|---|---|
| [Use calibration to decide when to probe](../performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/README.md) | The 37-state mean improved by 0.459 over always probing adaptively. Reset return fell by 0.629. A single missed fall could trigger repeated losses. |
| [Reuse local fall evidence](../performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/README.md) | At 99% intended motion and 96 calls, the number of severe reset outcomes dropped from 18 to zero. Two noisier laws still produced 371. |
| [Prefer a unique clean exit](../performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/escape/README.md) | At 70% intended motion and one third with 96 calls, severe outcomes fell from 301 to 18. Mean return improved, but 5,466 of 96,768 full-grid comparisons lost return. |
| [Restrict when to change the action](../performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/escape/filters/README.md) | On new data the variation filter kept the reduction from 336 to nine severe cases. It lost no comparisons to the local guard but gave up 6,326 wins relative to allowing every unique clean exit. |
| [Test the variation threshold between the original motion laws](../performance/generalization/transfer-budget/slippery/adaptive/shift/refit/confirm/tail/escape/filters/gap/README.md) | At 80% through 88% intended motion, the same filter gained 1.203 in mean return but lost 144 comparisons to Guard. All 144 replaced Left with Up at reset under the 96-call cap. Requiring a previous fall blocked those losses but retained more severe cases on the earlier panel. |

A severe case means a policy with expected reset return below −1,000 over 64 steps. This counts repeated penalties. A different measure, the probability of any fall, counts the first fall only. Avoiding movement can improve both measures without making progress. When the variation filter blocked a reset change, the chance of staying there for all 64 steps rose from 3.14% to 86.71%. These are conditional rates.

The [two-stage game](../performance/generalization/replication/allocation/multistage/README.md) tests a separate allocation problem under partial information. A mistaken prior reversed the reporter's gain. Both players can change policy, so the comparison also holds each opponent fixed in turn.

## Reproduction and Recovery

- [Repeated CPU fits](../../crates/bench/compare/training/quality/refresh/decisions/system/README.md) include the cost of building the replay and grouping actions. Reuse sped up two fits by 1.12--1.16× and four by 1.19--1.28× on the two machines tested. A single fit had no consistent advantage. The ordinary CPU reference already reuses replay.
- The [recovery test](../../crates/burn/tests/resume/parallel.rs) coordinates four collectors and a single writer. It checks three further commits after a partial write and compares every subsequent step to serial and uninterrupted baselines. Power loss and multiple writers remain outside the test.
- AArch64 and x86-64 reproduced all archives for compression, clock exchange, and the tuned reference byte for byte. The original 30,720-fit comparison used a 1,920-fit cross-check. Separate CPUs also reproduced the mixed histories, calibration checks, and intermediate motion laws. The [forward check](../performance/generalization/transfer-budget/slippery/adaptive/shift/forward.rs) uses 1,120 histories and recomputes six scores for each of 1,186,943 stored policies without linking the planner.

After [importing the required measurements](../../crates/bench/measurements/README.md), run `scripts/test/studies` for the saved comparisons. The [value check](../../scripts/test/values) independently reconstructs 27,648 policy evaluations from the last two checkpoint studies using the Rust task models. The [forward check](../../scripts/test/forward) covers the skill policies. Run `scripts/test/archive --full` from the checkout for the earlier experiments, forward check, and [compute studies](compute.md). See [verification](validation.md) for dependencies and packaging.
