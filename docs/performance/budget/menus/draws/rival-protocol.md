# Can a second move challenge an unchanged recommendation?

This prospective test uses independent seeds. Freeze it before examining the retrospective split of errors into menu exclusion and fitted-model disagreement on the [Draw16 panel](README.md). Those earlier roots cannot test this hypothesis.

## Keep the existing search

Use the [fixed Draw16 procedure](protocol.md) with the seed base changed to `0x7269_7661_0000_0000`. Keep its two blocks, three tasks, 32 independent fits per task and block, and 128 test roots per fit. Do not use results from one block to change the other. P and F are the recommendations after eight and 128 visits of the same tree. A singleton plays directly.

The baseline confirms a change from P to F with 16 fresh draws per slot. Every rule preserves this behavior unchanged whenever P differs from F. When P equals F, keep P under the baseline. For the two challenges below form a common list of **other** menu actions with positive visits and a reported finite Q on the completed tree. Keep the original action IDs. Include visited actions eliminated from later rounds. Exclude unvisited actions from both challenges and count them separately. An empty list keeps P at no additional simulator cost. A visited action with a missing or nonfinite Q invalidates the run.

1. The ranked challenger is the action with largest reported Q on the list. Break exact ties by the smallest action ID.
2. The random challenger draws one item uniformly from the same list in ascending action order. Use a separate RNG with bit 59 set on the test seed. When only one other action qualifies, both challenges must match.

Give each challenge one additional comparison of P against its chosen rival. Use the unchanged Draw16 tree, with P first and the simulator seed obtained by setting bit 63 on the test seed. Both challenges use the same per-slot random streams. Retain P on exact equality. The simulator observes the same rewards and frozen continuation as before. No true values, secondary model fits or unvisited estimates enter the choice.

## Measure benefit and extra work

The two primary contrasts are ranked minus baseline and ranked minus random. Use the expected regret of Draw16 under the conditional simulator law for each chosen pair. For the random rule integrate uniformly over the candidate list. Compute these reference expectations only after committing the online decisions. Also report the actual seeded results, losses, gains and worst cases. No counterfactual candidate is queried by the online rules.

Average each contrast over all 128 roots within a fit. Report its mean and one standard error across fits separately by block and task. Claim a consistent advantage only if the mean plus two standard errors is below zero for both contrasts in each of the six panels. The descriptive criterion fails if any panel lacks evidence. Keep every fit and report signed contributions separately for lists with one and with multiple alternatives.

Charge all rules the same search. Record the original menu size, number of root edges inspected, eligible rivals and unvisited actions. Each challenge adds exactly 32 sampled visits on an eligible agreement, using 32 simulator steps on grids or 64 steps and 32 Bernoulli draws on Contracts. The random rule additionally selects one candidate. Record these costs separately from model inference, offline enumeration and oracle scoring. All rules are experimental.
