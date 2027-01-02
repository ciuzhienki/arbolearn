# Paired skill selection with a fixed validation budget

## Fixed before running either panel

Reuse the ten tasks, models, keys, controller budget, scoring rule and disjoint source/validation streams from the [discovery protocol](protocol.md). All new fits use two panels with blocks 301–364 and 365–428. Use block 439 only for the smoke check. Do not retune or substitute samples.

Use two teachers on each fit. Both have the same true model, centered chance rewards, value-iteration estimates, 16 episode seeds and physical deadline. T is the original 16-visit recurrent MCTS. B uses Planner::one_step with its greedy first maximizer of the depth-one predictions. Both teachers act in the full state and share episode seeds. The discovery and validation algorithms see only the task's projected key. Record realized primitive steps and inference rows. This is a privileged-model control, not a recommendation to truncate search on a learned critic.

## Selection and costs

Use the existing Skills::discover with original landmarks O, and candidate K, which ignores entrances from erased loops but preserves all departing-command conflicts. Both retain all original gains. Neither score imposes a learned penalty or another parameter.

Evaluate the full O and K separately with the existing Validation, each on 256 paired episode seeds beginning at block × 100000 + 10000. Full positive mean advantage retains that skill. Otherwise deploy the same uniform fallback U. The combined selector D receives the same maximum of 256 pairs. If O and K both learn distinct controllers, allocate the first 128 pairs to O on odd blocks and to K on even blocks. Allocate the other 128 to the other skill. Use the existing first-half and second-half paired advantages. Choose the larger positive average, breaking ties in favor of O. Each pair includes a uniform rollout. Disjoint halves let each paired seed represent one policy comparison. If only one distinct skill exists, spend all 256 pairs on it. With no skill return U and perform no validation. Charge actual primitive steps, omit no failures and give no credit for unused slots.

Reuse rollout records between arms only for the retrospective comparison. D reads only its allotted scores. D fits two proposals and can incur more validation than O when O alone produced no candidate. Report this stratum separately from fits where both had a candidate and used the same episode budget. O and K each fit only one proposal. Record the difference between matching episode counts and matching physical steps. Evaluate exact occupied return under the real dynamics only after selection, and keep every controller label and decision.

## Evaluation

Predeclare D versus O as the primary comparison. Compare within each teacher, task and panel over 64 blocks. Report mean change in J, paired sample SE, wins, ties, losses and the worst case using the original event tolerance. Also report D versus K, teacher changes at fixed selection rule and stratified effects on distinct nonempty candidates as diagnostics. Treat task and teacher outcomes on shared blocks as paired. Do not pool rewards across tasks.

The test is for complementarity rather than a new default. A strong positive signal must yield positive average return differences and exact one-sided paired sign probabilities below 0.05/20 against O on both panels for at least one common stochastic task in each family, under the same teacher. The divisor covers two teachers, two panels and five stochastic tasks. Keep all counterexamples. Report any corrected reverse signal or loss on the hidden-key, explicit-key and reward-loop controls. A family-level claim additionally requires matched episode use, results conditional on gains from filling an empty O library are descriptive.
