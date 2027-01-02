# Two Checks Before Changing the Root Action

Freeze both rules and the following comparisons before running the two new blocks. The [three reversals](../reversals.md) and the [earlier simulator comparison](../confirm.md) motivated these rules. They are exploratory evidence only. A retrospective greedy veto saved draws on both grids but raised mean regret in both earlier blocks. Keep the same rule here, including its treatment of a third action.

## Decisions

Use the [original menu, trust fit, and sample schedule](../confirm-protocol.md). Keep the recommendation P after eight visits and the final recommendation F after 128 visits of **one tree**. A singleton skips the search. When P equals F all rules keep that move and skip the simulator. Otherwise compare the following decisions.

* **Draw16** compares 16 fresh draws per action in one depth-one sampled tree, using exact sums. Keep P on a tie.
* **Veto** keeps P and skips both sets of draws if the best visited greedy continuation on the completed tree recommends P. Otherwise use Draw16, including when greedy prefers a third move. Run Draw16 on all disagreements so the counterfactual is available. Charge Veto only for its own draws.
* **Model** accepts F only if its original one-step forecast strictly exceeds P's. These scores use the transition fit and the frozen critic.
* **Critic** uses the same comparison and frozen continuation values. Replace only the empirical root transitions with the observations that trained the critic. Cache one score per legal root action before search. Both cache rules use no additional search calls or simulator draws.

The critic and transition samples come from disjoint streams, but the critic also influenced the search. Its observations do not provide independent validation. The [trial generator](../../../../../examples/budget/tasks.rs) discards that empirical transition model. Recreate it from the same second stream during replay. Charge Critic for aggregating all legal root rows, counting their positive outcome terms and storing one value per action, including at singletons. Distinguish replay work from distinct observations. Keep the verifier and true returns out of all four rules.

Record whether F has a strictly lower minimum observed one-step return in the critic observations than in the transition fit. Compute each return with the same discount and critic, using zero continuation at terminals. This diagnostic uses observed outcomes only. It can reveal a missed downside but cannot detect outcomes absent from both samples. The Contracts root leads deterministically to each chosen contract in both fits. **Model and Critic must agree on every Contracts score and decision.**

## Frozen Panels

Use blocks 0 and 1, task IDs 0 through 2 for FrozenLake, CliffWalking, and Contracts, and streams 0 through 31. Set the fit seed to `0x6368_6563_0000_0000 + block * 10000000 + task_id * 1000000 + stream * 4096`. Fit trust at offsets 0 through 63 and the menu at 256 through 382. Evaluate offsets 0 through 127 at `fit_seed + 1024 + offset`. Set bit 63 of the evaluation seed for the sampled tree. Never change a rule between blocks.

Use regret under the true optimal continuation only after choosing actions. Include all 128 roots per stream. Report paired changes averaged within each stream and then the mean and one standard error across 32 streams per task and block. Lower is better. Keep every disagreement, including ties in regret at tolerance `1e-9`. Report the largest added regret, losses prevented, gains missed, and costs.

## Controls and Failure Criteria

For each fit let D count disagreements, K the disagreements Veto skips, A the changes Draw16 accepts, and J the accepted changes Veto cancels. Let G be the sum over all roots of Draw16 regret minus P regret. Compare Veto with two random controls expressed as expected total changes from P.

1. Skipping K random disagreements gives `(1 − K/D) G`, matching simulation cost.
2. Canceling J random accepted changes gives `(1 − J/A) G`, matching switch frequency.

For each cache rule accepting B changes, use `B/D` times the sum of F regret minus P regret as its random comparison. A zero denominator gives zero change. These controls never route an action.

For **Veto**, test whether avoiding draws improves on random skipping. Check the trade-off against Draw16 and random cancellation separately. For **Critic**, test whether changing the sample source improves on Model. Partition this difference into disagreements with a newly observed lower return for F and all other roots. Sum each part over the whole block so they add to the primary difference. Report both cache rules against F, P, and random switching.

For each primary comparison require the upper endpoint at two standard errors below zero in both blocks of each grid before claiming a consistent advantage. Retain Contracts as a negative control for the cache comparison and report Veto there too. A gain over random skipping alone does not establish preserved quality against Draw16. A gain over F alone does not establish that replacing the transition sample helped. Treat all comparisons as descriptive, keep the defaults unchanged, and archive failures regardless of the outcome.
