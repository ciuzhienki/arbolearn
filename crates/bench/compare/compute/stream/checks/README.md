# Additional Checks on the CPU Study

These checks followed the [primary analysis](../../../../measurements/samples.md) (`../summary.tsv`). They keep its seeds, controls, thresholds, and reported estimates intact. See [reproduction](../README.md#offline-review) for the commands.

## Decisions and Uncertainty

The [combined decisions](../../../../measurements/samples.md) (`gates.tsv`) ask whether each adaptive method passed all 18 comparisons. Each must beat three controls at each of two budgets on all three tasks. Uniform averaging has two checkpoint references in each cell and no 18-way rule. [Individual results](../../../../measurements/samples.md) (`robust.tsv`) show the following checks.

- The primary counts treat return differences up to `1e-10` in magnitude as ties. The means and intervals use the original differences. If all observations are tiny and positive, a method can have zero wins yet pass the statistical test. [A regression test](test_diagnostics.py) captures this case. Applying the tolerance before clustering changed none of the 18,432 paired differences.
- Moving each empirical bootstrap limit one rank farther into its tail left every decision unchanged. The outer check uses the 104th observation from either end of 200,000 sorted draws. The original uses the 105th. This tests the index convention alone. Monte Carlo variation in the tail count can span many ranks.
- Applying the [exact integer comparison](../sensitivity.md) to both blind panels changed some estimates. Neither adaptive method passed any comparison under any check.

Each interval family uses its own 5% error budget. The usual joint coverage target across the return and severe-loss families together is only 90% by the union bound. The Student and bootstrap procedures are approximate. The exact severe-loss upper bound counts a pair if either seed lost more than the threshold. For zero, one, and two such pairs out of 192, the upper limits are 3.51%, 4.68%, and 5.69%. Two events suffice to miss the 5% gate. Even at a true cluster risk of 1%, the chance of passing that test is only about 43%. All estimates condition on the chosen controls.

The [selection audit](../../../../measurements/samples.md) (`selection.tsv`) reports the second-to-third gap in development and the difference between validation finalists. Repeating every choice with the same numerical tolerance kept all 36 shortlists and winners. Two development margins were exactly zero on the short centered cliff task. Each affected candidate list used the original tie rule. This check compares each remaining score to the current maximum in turn. It does not assume transitive ties.

The [reset comparison](../../../../measurements/samples.md) (`starts.tsv`) applies the same loss thresholds to the reset start alone. On long cliff runs, uniform averaging missed the goal once when the selected checkpoint reached it. The reset loss was 10.27 despite zero losses on the mean over live starts. Long lake runs had five severe reset losses despite zero severe losses on the mean.

On short cliff runs the selected fixed average missed optimal return on only one of 384 fits. Even a perfect policy could gain just 0.000723 on average. Only one cluster could improve. In that case an exact repair alone would have a Student statistic of one. This ceiling matters when interpreting the requirement to win every comparison.

## Stability and Failure Cases

After a reset, the accumulator drops earlier parameters but remembers the whole history of changes in pair order. Confidence tracks differences in fixed menu order. Reversing both signs in a pair preserves its variance and the squared difference from the previous mean.

In 6,912 blind windows there were 1,111 exact ties with the historical rate of change. Floating-point arithmetic triggered 101 extra resets. Of those windows, 46 ended with a different retained length. The [replay](../../../../measurements/samples.md) (`ties.tsv`) changed 34 policies for stability and 30 for its exchanged control. Own schedules gained return 11 times and lost 11 times, with a worst change of −1.0174. Among 92 affected readouts, 68 had matching archived suffixes. Only the 24 missing predictions and their checks needed new records.

The exact comparison also changes 13 of 1,728 development windows, four under Huber. Both rows for an objective and budget give the same count in the selection table. Count it once. The integer diagnostic keeps the old development tables and changes only blind schedules. It changes 16 final lengths for Huber. The [new test](../guard/protocol.md) uses fresh calibration data.

The [late resets](../../../../measurements/samples.md) (`resets.tsv`) group Huber results by whether the last checkpoint stood alone. The final read stood alone in 790 of 2,304 windows. These accounted for 260 of 337 severe losses against the selected fixed rules. The remaining 1,514 windows accounted for 77. In each task and budget, stability lost on average to the exchanged schedule in the single-read group and gained in the other group. These groups use the original floating-point predicate and mix task thresholds and references. Selecting on the observed final length can produce this sign reversal even when both methods have the same marginal return. Use the unconditional comparisons for inference.

The [worst losses](../../../../measurements/samples.md) (`failures.tsv`) cover all 43 primary contrasts with at least one loss. For each worst fit, switch one decision at a time to the control action and report the best resulting change. The optimal Q improvement compares both actions under optimal continuation. The actual gain keeps every other decision fixed. Both use the true model for offline diagnosis only.

The largest stability loss against a fixed choice was 13.743 on the long cliff run in panel B at offset 68. Only the last checkpoint survived. Eight actions differed from uniform averaging. At state 35 the predicted margin was 0.0283. Changing action 1 to action 2 alone gained 11.646. On short lake runs, changing the single most helpful decision in the worst uniform loss recovered only 0.0198 of 0.1030.

## Cost Accounting

[Panel totals](../../../../measurements/samples.md) (`panels.tsv`) count unique collection work. Development and validation each cost 864 fits and 109,264,896 training rows. Each development table uses 96 trajectories for its task and objective. Validation evaluates all candidates on the same 96 new trajectories. The original choices stay fixed for both blind panels. The integer replay used 41 pairs, 738 additional fits, and 38,376 dense calls outside training. The worker replaces each affected suffix within the same scheduled evaluation. Even a previously unavailable length needs no extra forward pass. The replay took 173.66 seconds elapsed, 155.57 worker CPU seconds, and 13.93 controller CPU seconds.

The final columns of the [reset comparison](../../../../measurements/samples.md) (`starts.tsv`) charge reference selection within each budget. Selecting a long cliff checkpoint used 43,646,976 training rows across both panels. Development coefficients require only the first panel. Historical choices cost no new calibration. These shared costs can serve multiple deployments. Do not sum them across references or horizons.

[Costs per readout](../../../../measurements/samples.md) (`costs.tsv`) apply to all three losses. Matched rows and probes charge the same full budget to each method. The evaluation column counts additional calls after reusing the checkpoint predictions. Solo costs allow early stopping and omit probes a fixed rule can avoid. Add the peer columns for an exchanged schedule. It needs a second full training trajectory and nine probes of that trajectory even in isolation. Shared collections reuse the partner fit.

The payload columns count extra retained bytes with and without continued training. Stopping at an early checkpoint needs no copy. Continuing needs one. Uniform averaging uses eight bytes per parameter. The nine-pass reference needs eight extra single-precision models in addition to the last one. The separate format column holds the 68-byte header when the shared serializer applies. These counts exclude temporary allocations and the learner's existing state.

## Verification Scope

The [offline audit](../audit.py) checks menus, weights, two parameter projections, decisions, and returns. Two linear checks cannot establish equality of every parameter. Reconstructing all archived forward passes would need the models or new training.

The [additional test](observer.rs) runs all three tasks and losses with a separate partner for each fit. It retains all nine snapshots in test memory. An independent weighted sum checks every parameter in 306 averaged readouts. A scalar double-precision forward pass checks each legal score after rounding the parameters to single precision. Its absolute tolerance is `2e-5 × (1 + |score|)`.

Each stream resumes in memory at every scheduled read and target copy, including reads that reset the stability window. It checks both networks against an uninterrupted learner without probes. It compares all accumulator states and traces to uninterrupted windows after every recovery. Each objective must exercise intermediate resets for both budgets and both schedule sources. Negative tests reject truncated data, impossible counts and masses, invalid weights, and mismatched metadata. The CPU learner's restart remains bound to its in-process training plan.

Two tighter exploratory checks failed. The largest absolute discrepancies from double precision were 0.00002094 on cliff, 0.000000112 on lake, and 0.00000247 on inventory. A uniform absolute bound of 0.00002 fails on large cliff scores. Dividing the error by one plus the absolute score gives a maximum of 0.000002079. That also misses a proposed bound of 0.000002. The mixed tolerance above is the original test threshold.
