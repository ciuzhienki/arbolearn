# How Much Search and Training History to Use

Keep the [search defaults](../../src/search/_settings.rs) and explicit fixed settings. The constructors `Spec::halving(n)` and `Spec::adaptive(n)` draw Gumbel noise for self-play. To match the play control here, use `Spec { noise: Noise::Zero, ..Spec::halving(n) }`. This turns off root noise. The evaluator can still sample outcomes. For a new problem, measure the return of acting on the initial prediction, a tuned fixed budget, and the proposed controller. For a neural model, compare uniform averaging with a tuned checkpoint and a tuned fixed average. We tested nine checkpoints. When all actions have observations on an ordered grid, include an empirical Q table. Neither adaptive family passed its tests across task families.

Costs below refer to the stated unit in each study. A pool contains several decisions. Check whether a time includes fitting and scheduling before comparing methods. Confidence adjustments apply within each registered family.

A severe outcome depends on the study. These examples give the event and its denominator. Each comparison names the control separately.

| Study | Event | Unit Counted |
|---|---|---|
| Contract minimum | A menu loses more than 0.5 in expected return against the fixed two-candidate search | Pool of eight menus |
| Othello and Hex | A winning move becomes a loss under optimal continuation | Pool of eight games |
| Parameter averages on ordered grids | Mean return falls by at least 0.025 | Paired fit |
| Burn averages | Return drops by more than 1 on cliff or inventory, or by more than 0.05 on the lake | Individual losses and clusters with either partner affected |
| Bridge commitment | Expected episode return falls below −200 | Draw of the failure law |
| Matched starting weights | Average deficit exceeds 12 points per game | History with eight games |

The [earlier decision studies](decisions.md) motivate two questions. Can a search controller spend visits where they improve a decision? Can a learner choose which parts of its own training history to keep? We also tested the cost of evidence about rare failures, skill transfer when rewards change, and recovery on two CPU architectures.

## Spending Visits

The play control uses Sequential Halving with up to 16 candidates, Tracking inside the tree, standardized values, and no root noise. The study also measured the seeded Gumbel constructors. The [fixed grid](../../crates/bench/compare/compute/width/protocol.md) crosses five widths, four depth settings, two choices of prior, and six interior settings covering Tracking, Regularized, UCT, and PUCT. The interventions include the existing budget rule, entropy and gap, forecast disagreement, progressive widening below the root, stopping, and redistribution across states.

| Contracts at 32 Visits | Optimum Admitted | Optimal Decision | Mean Regret |
|---|---:|---:|---:|
| Play control | 1,536 | 826 | 0.18819 |
| `Spec::adaptive` with noise off | 1,522 | 851 | 0.16402 |
| Forecast disagreement | 1,536 | 841 | 0.17345 |
| Tuned fixed search | 1,533 | 931 | 0.12618 |

These [1,536 decisions](../../crates/bench/compare/compute/width/README.md) used the same number of recurrent model rows. Narrowing to eight candidates under the budget rule excluded 14 optima but produced 25 more optimal decisions. The [matrix](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/matrix.tsv`) distinguishes admission, visits, and the final choice. The score assumes an optimal continuation. Repeated decisions can have a different effect.

None of 80 adaptive comparisons significantly improved regret against the selected fixed controller. Sixty increased it after correction. The fixed finalists could use a mean prior from both forecasts. The first adaptive methods used one forecast for their prior. The [follow-up](../../crates/bench/compare/compute/width/benefit/README.md) gives all methods the same mean prior and tests predicted changes in return at zero, half, one, and two times the usual visit count.

The learned allocation improved regret in **all four continuing task and budget combinations** against the same budgets rotated to neighboring states. This controls for the distribution of visits. The [paired results](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/benefit/paired.tsv`) also compare uniform budgets, a fixed curve, and the decision without search.

- At 32 visits on contracts, mean regret fell by 0.00207 relative to the fixed two-candidate anchor. Severe losses occurred in 401 of 8,192 pools. The simultaneous upper bound was 5.68%, above the 5% limit. Against the earlier eight-candidate winner, 953 pools had a severe loss. At 128 visits, doubling a uniform 64-visit budget showed no clear gain.
- On inventory, a separate rule that could leave visits unused cut mean model rows from 33 to 2.16 and from 129 to 3.20. Neither budget showed a reliable improvement over acting on just the initial row. Fit time and assignment matter. On contracts at 128 visits, the estimated cost from measured components was 225.69 microseconds per decision against 165.61 for the anchor with the same 129 rows.

### Width with the Same Prior

The [shared prior test](../../crates/bench/compare/compute/width/priors/README.md) gave every width the same two forecasts. It compared seven fixed widths with rules using entropy or forecast overlap. Validation selected width two and an entropy rule in all four settings. Contracts widened at low entropy and inventory at high entropy. Wider menus included the two leading actions by construction.

| Task | Visits | Extra Optima Admitted | Extra Optimal Choices | Change in Regret |
|---|---:|---:|---:|---:|
| Contracts | 32 | 777 | −76 | +0.003488 |
| Contracts | 128 | 777 | −128 | +0.005613 |
| Inventory | 32 | 2,816 | 3 | +0.000199 |
| Inventory | 128 | 1,234 | −31 | +0.000152 |

Each row compares the adaptive rule with width two on 16,384 decisions. Mean regret increased in all four [paired tests](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/priors/paired.tsv`) after correction. Moving the same widths to neighboring states admitted more optima in three settings. At 32 visits on inventory, widening found 216 new optimal actions and lost 213 hits among previously covered menus. It used 0.222 additional model rows per decision under the common depth limit. A separate check without that limit matched calls and preserved the direction of the regret difference.

This result covers the tested rules and their halving schedules. It gives no general lower bound on useful width. The [ledger](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/priors/costs.tsv`) includes 609,280 searches and 42,893,312 visits. It excludes signal computation from the search timer.

### A Minimum for Each Decision

A [third test](../../crates/bench/compare/compute/width/floor/protocol.md) kept the learned coefficients and required at least 16 visits per contract. Starting from 32 each, two roots could give up 16 visits each so a third could reach 64. A transfer required strictly positive predicted net gain. The eight roots still used 256 visits and 264 model rows.

All [three registered checks](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/floor/tests.tsv`) passed on the new data. Against fixed width two at 32 visits, regret fell from 0.10974 to 0.10745. The adjusted interval for the improvement was 0.00140 to 0.00318. The unprotected rule lost over 0.5 in at least one decision in 401 of 8,192 pools relative to that anchor. The minimum prevented 188 of those events and introduced 52. The remaining 265 give an adjusted upper risk bound of 3.68%.

The [other comparisons](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/floor/paired.tsv`) limit the recommendation. Relative to the earlier eight-candidate search, 854 pools still showed a severe loss. Relative to the unprotected rule, regret increased by 0.00029 with a marginal interval spanning zero. The [timing](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/floor/costs.tsv`) includes scheduling. A batch took 204.04 microseconds on average against 178.68 for the anchor, a 14.2% increase before adding the common fit. This is evidence for a minimum allocation on these contracts at this budget.

### Spending the Extra Time on a Fixed Search

The [timing comparison](../../crates/bench/compare/compute/width/clock/README.md) reserved 16,384 new pools. It kept two candidates and the fitted predictors fixed. Based on the earlier times, the protocol chose 36 and 38 fixed visits to bracket the cost of scheduling 32 visits on average.

| Method | Model Rows per Pool | Search Time in Microseconds | Mean Regret |
|---|---:|---:|---:|
| Fixed 32 | 264 | 184.00 | 0.110022 |
| Protected allocation | 264 | 209.57 | 0.107763 |
| Fixed 36 | 296 | 213.14 | 0.106843 |
| Fixed 38 | 312 | 225.70 | 0.106843 |

The protected rule again improved on 32 visits. It finished faster than both larger searches and had higher observed regret. Each comparison to a larger search had severe losses in 848 pools, with an adjusted upper bound of 5.605%. In panel B, pool 6,924, menu 3, the allocator chose an offer worth 6.171 against 8.442. The [joint criterion](../../crates/bench/compare/compute/width/clock/protocol.md) failed. **The measured times did not bracket the allocator.** This test leaves the equal-time question open. A common fit cost another 3,879 microseconds per pool.

A [diagnostic](../../crates/bench/compare/compute/width/clock/diagnose.py) helps explain the result. Moving from 32 to 36 visits changed 7,153 of 131,072 choices. In every switch the earlier winner had more successes in one estimate and exactly that many fewer in the other. The weight on the initial estimate fell from 0.509 to 0.472. Moving from 36 to 38 visits changed no choices. These two quality comparisons use identical decisions. The tests keep their original correction.

### Changing the Horizon

A [discount transfer test](../../crates/bench/compare/compute/width/generalize/README.md) held the expected return of each offer, both forecasts, and the allocations fixed. Changing the discount altered how search combined the evidence. The same 8,192 pools served both discounts. There were no new transition graphs.

At 0.65 the minimum saved 0.000492 regret against fixed 32 with the same decision rule. It lost 0.001264 against a fixed search that also ranked actions with a validation weight. At 0.99 the minimum led both controls, but only 15 menus changed relative to fixed 32. Neither allocator passed the [transfer criteria](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/generalize/paired.tsv`). The minimum lost over 0.5 relative to zero search somewhere in 1,517 and 1,697 pools. Fixed 32 also crossed this threshold in 1,545 and 1,704 pools. This risk extends beyond the allocation rule.

The first audit stopped when the reader encountered an extra action field for skipped searches. A [separate reader](../../crates/bench/compare/compute/width/generalize/repeat.py) validates that field and preserves the complete decision digest. A second implementation checked the original records. No search was repeated to change the result.

### Which Ties Merit a Search?

The [contract study](../../crates/bench/compare/compute/width/ties/README.md) started with two forecasts, each based on 16 observations. Within eight menus, the number with several perfect offers set a common quota. One scheduler spent that quota on the perfect ties. Another started with the lowest scores tied for first place. Searching a menu revealed a fresh sample for each of its two leading offers.

| Method | Rows per Menu | Regret | Pools with a Loss over 0.5 against Zero Search |
|---|---:|---:|---:|
| Initial choice with seeded ties | 1.00 | 0.142868 | 0 |
| Perfect ties | 2.02 | 0.126169 | 118 |
| Lower ties | 2.02 | 0.121131 | 199 |
| Predicted gain under the known generator | 2.02 | 0.121199 | 200 |
| Fixed four offers | 9.00 | 0.092964 | 354 |
| Selected fixed eight offers | 17.00 | 0.092678 | 355 |

At equal cost, lower ties saved 0.00504 regret against perfect ties. This agrees with the predicted direction for this generator. Lower ties and allocation by predicted gain had [upper risk bounds](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/ties/tests.tsv`) of 5.72% and 5.75%, above the 5% limit. Lower ties gained more than 0.5 in at least one menu in 752 pools. In 27 of these a different menu lost more than 0.5. Changing just the tie order without searching affected 700 of 4,096 pools. Measure this risk against the actual decision being replaced.

At higher cost, [eight and sixteen offers](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/ties/costs.tsv`) gave identical decisions despite 36 differences in optimum coverage. Searching lower ties took 19.61 microseconds per pool against 124.55 for eight offers. Including a shared fit of 3,853 microseconds reduced the time advantage to about 2.6%. That fit includes work on an unused representation. This experiment measures a discrete forecast model on one task.

### When to Keep the Initial Choice

The [switch experiment](../../crates/bench/compare/compute/width/switch/README.md) used the same search on eight offers in every menu. It could keep the initial choice even after paying for the search. A shared limit admitted the subset of changes with the highest expected gain while keeping the predicted probability of any loss above 0.5 within 5% per pool. A tuned fixed price required enough expected gain per unit of predicted risk. Tuning constrained the average predicted risk on development and validation.

| Rule | Gain with Stable Rates | Severe Pools | Gain with Hidden Drift | Severe Pools |
|---|---:|---:|---:|---:|
| Always take the search result | 0.05049 | 359 | 0.05351 | 542 |
| Fixed price | 0.04962 | 163 | 0.05004 | 284 |
| Shared limit | 0.03684 | 62 | 0.03726 | 149 |

The [paired results](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/switch/paired.tsv`) measure gains per menu over a seeded choice without search. Both scenarios used the same 4,096 pools. Hidden drift independently replaced each rate with probability 1/32 after the choice. The shared rule kept 73% and 70% of the unrestricted gain. Its [adjusted upper risk bounds](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/switch/tests.tsv`) were 2.04% and 4.40%. It missed the return requirement against the fixed price in both scenarios. The price allowed predicted risk above 5% in 1,510 pools. Its observed rate of severe losses was 3.98% with stable rates and 6.93% under drift.

The upper bounds concern a randomly drawn pool, including 1,387 pools where the shared rule kept every initial choice. Among the 2,709 pools where it changed at least one decision, 2.29% suffered a severe loss with stable rates and 5.50% under drift. A limit calculated under the stable model can underestimate risk when the rates change.

With the same limit per pool, [greedy selection](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/switch/mechanism.tsv`) and the best subset disagreed in just 57 pools. All these guards used 17 model rows per menu. Replaying the shared rule with only the first four offers changed decisions in 22 pools and kept both severe counts. A separate four-offer search would cost nine rows per menu. This replay has no independent timing.

### When Forecast Precision Varies

The [next contract test](../../crates/bench/compare/compute/width/precision/README.md) changed the amount of initial evidence per offer. Each forecast used four or 16 trials during development and two or eight on the new panels. Every pool had eight menus. The tuned fixed rule examined two offers per menu. The schedulers examined four offers in four menus. All three policies used the same guard and 40 model rows.

| Method | Mean Regret | Microseconds per Pool | Severe Pools against the Initial Choices |
|---|---:|---:|---:|
| Tuned fixed | 0.505224 | 31.76 | 94 |
| Fewest observations first | 0.440859 | 30.81 | 85 |
| Largest predicted gain first | 0.435316 | 32.35 | 89 |

The sample count alone recovered 92% of the improvement. Scoring the opportunity to change decisions gained another 0.00554, with a corrected lower limit of 0.00259. Five of six [tests](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/precision/tests.tsv`) passed. The [time test](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/precision/timing.tsv`) failed. The measured times include scheduling and protection. Fitting averaged another 146.71 microseconds per pool. This evidence concerns a known distribution with stable rates.

The guard compares proposed moves to the initial choices. Switching to the score from the tuned fixed rule would instead incur [losses over 0.5](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/precision/paired.tsv`) in 1,350 of 4,224 pools. The worst loss was 6.463. A safety test must name the policy people currently use.

### Moving Visits across Different Games

The [Othello study](../../crates/bench/compare/compute/width/endgame/README.md) sampled 65,536 fresh endgames with nine or ten empty squares. Each position had its own search graph. After half the budget, four of every eight games got a full budget more. The rule favored changed recommendations and then small gaps. At both 32 and 64 visits on average, it beat random assignment for both sizes. None of the four [comparisons](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/endgame/paired.tsv`) established an advantage over simply favoring positions with more legal moves. At 64 visits an equal split under the same schedule returned more but took 2.33% to 2.81% more rollout steps across the two panels. The work limit applied only to excess cost by the proposal.

Sequential Halving sets quotas using the planned horizon. The adaptive search planned for 1.5 times the usual visits. At ten empty squares and 32 visits it gained 0.00891 in mean payoff over ordinary play. Only 0.00095 remained when every game started with that longer horizon and stopped at 32. At 64 visits, moving work instead of using this equal split reduced payoff by 0.01172 and 0.01218.

The [fixed width chosen on eight empty squares](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/endgame/selected.tsv`) equaled the width of the play control at both budgets. We kept both controls in the adjustment. All 20 comparisons met the observed work limits on visits, evaluation rows, and rollout steps. The [costs](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/endgame/costs.tsv`) exclude scheduling time. In 365 to 652 of 4,096 pools per comparison, at least one switch [turned a win into a loss](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/endgame/cases.tsv`) under optimal continuation. None met the 5% risk requirement.

### When to Eliminate a Move

The [schedule experiment](../../crates/bench/compare/compute/width/schedule/README.md) held the visit cap fixed and varied when Sequential Halving drops moves. A longer plan improved mean payoff in all 12 [comparisons](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/schedule/paired.tsv`) on 81,920 new Othello positions and 16,384 exploratory Hex positions. Seven exceeded the 2% allowance for extra rollout steps. A visit can cost more when a change in schedule sends search down a longer line.

Planning for 1.5 times the budget and stopping at 15/16 used less [time](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/schedule/timing.tsv`) than the ordinary full search on one Arm host. Savings ranged from 6.87% to 11.94%. The shorter search met the work limit in all six settings and improved mean payoff in three of four Othello settings and one of two Hex settings. All 18 comparisons missed the risk limit. In one [Hex position](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/width/schedule/cases.tsv`), the ordinary searches proved a win in 48 and 46 visits. Both longer plans chose a losing move.

## Using Training History

The [interpolation experiment](../../crates/bench/compare/compute/history/README.md) separates four kinds of generalization.

| Test | What Changed | Result for Uniform against the Selected Single Checkpoint |
|---|---|---|
| New seeds | Fresh draws on the training states | The [matrix](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/history/matrix.tsv`) shows mean gains of 0.00810 to 0.01390. There were 81 declines in 768 pairs. |
| New states | Interpolation states absent from updates, targets, selection, and averaging probes | All six means improved by 0.00696 to 0.01374. Of 768 paired results, 118 declined. None fell by 0.025 or more. |
| New dynamics | The frozen policy faces a change in transition probabilities | There were 77 severe declines in 768 pairs despite positive means. |
| New task | Train on Dispatch or Reserve and apply the policy directly to Service | Reserve to Service lost 0.01567 and 0.01928 at the two budgets. There were 105 severe declines in 256 pairs. |

Service supplied no development or validation observations. The primary test also trained **new** learners there with the previously chosen rules. This tests transfer of the procedure. Only direct transfer tests a policy without training on Service.

The study compares Huber, centered Q, ranking, and reliability weights. A smaller training error can hide a worse policy. In a [post hoc comparison](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/history/sensitivity.tsv`), reliable ranking reduced late Huber loss in 387 comparisons and lowered return in 134 of those. Use [regret, ranking agreement, optimal hits, and gap error](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/history/matrix.tsv`) together with [policy losses](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/history/contrasts.tsv`) alongside training curves. Averaging nine Q predictions cost nine inference passes and added only 0.00012 to 0.00027 over averaging parameters.

### Testing Stronger Fixed Averages

The [second experiment](../../crates/bench/compare/compute/history/shrink/README.md) used 4,096 fresh seed pairs per condition and a stronger reference. It fitted a constant blend on development data and compared it to a weight inferred from new training observations before each update. The correlation of the signal with the realized advantage was only 0.008 to 0.081. The adaptive blend and uniform mean met the registered practical equivalence criteria in all six interpolation comparisons. Of 36 contrasts, 27 met equivalence criteria, eight were unresolved, and one improved by a useful amount. The last was a fixed blend against an exponential moving average on Service at 672 updates.

The [online Burn experiment](../../crates/bench/compare/compute/stream/README.md) tests new seeds on the same three earlier CPU tasks. Uniform parameter averaging improved all six Huber means against the tuned single checkpoint. Only three also passed the severe-loss rule. Neither ranking stability nor confidence weights passed any of their 18 comparisons. The [failure analysis](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/stream/checks/failures.tsv`) includes a 13.743 loss on CliffWalking. The [numerical check](../../crates/bench/compare/compute/stream/sensitivity.md) distinguishes rounding in parameter sums from rounding in reset decisions.

Keep the optimizer, online parameters, frozen target, and inference average separate. The [implementation](../../crates/bench/compare/compute/history/average.rs) updates accumulators as observations arrive. At deployment a parameter average takes one model evaluation. The [costs](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/stream/metrics.tsv`) distinguish probe calls, retained bytes, standalone training work, and inference passes. A fixed checkpoint can finish early.

### Can a Source Score Choose a Model for Another Task?

The [direct transfer study](../../crates/bench/compare/compute/history/transfer/README.md) (`scripts/test/compute readout`) used 630 additional source transitions per horizon to choose among a tuned single checkpoint, a tuned average, and a uniform average. From Dispatch to the new Maintenance task, uniform averaging gained 0.00894 and 0.00847 against the single checkpoint. From Reserve it lost on both Service and Maintenance at both budgets. Even exact source scores ranked fewer than 40% of eligible policy pairs correctly on these Reserve transfers.

The [failure counts](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/history/transfer/mitigation.tsv`) reuse fits across eight conditions. Against the single checkpoint, uniform averaging had 3,818 severe losses and selection had 2,550. Reverting to the single checkpoint removed 1,301. Choosing the fixed average removed 176 and added 209. Exchanging the choices of adjacent fits produced 2,509 losses. No paired test detected an advantage for matching the index to the fit. A lower total alone cannot establish useful personalization.

### When the Last Update Resets the Window

In the original [diagnostic](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/stream/checks/resets.tsv`), the last read reset the window in 790 of 2,304 Huber cases. Those cases accounted for 260 of 337 severe losses. This grouping depends on the outcome of training. We tested a single intervention on fresh seeds with an [independent protocol](../../crates/bench/compare/compute/stream/guard/protocol.md). Keep the whole uniform average if a reset leaves just the last read.

The [new results](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/stream/guard/summary.tsv`) compare all trajectories, including ones where the intervention did nothing. Across three tasks and two budgets, return improved in every comparison to the unprotected rule. All six also passed the risk criterion. The protected rule lost to each tuned fixed family in every comparison. Against the broader fixed selection, there were 218 severe losses. The [breakdown](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/stream/guard/groups.tsv`) shows that 199 occurred when the window stayed open, including the largest decline of 11.022 on CliffWalking. The [combined tests](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/stream/guard/gates.tsv`) found six gains, 16 declines, and eight unresolved contrasts. Six declines repeat another reference within a cell. Counting each reference once leaves ten declines. Training histories overlap across budgets. Risk applies to either member of a pair of seeds. The mean intervals and risk limits have separate error budgets.

### Choosing from Observed Transitions

The [Burn replay study](../../crates/bench/compare/compute/stream/choice/README.md) estimated the return of eight averages using transitions already consumed during training. It changed the selected model only when odd and even training sweeps both favored the change. Each deployed model still needed one forward pass. Training required eight running averages, extra forecasts, and two transition tables.

| Task | Updates | Mean Gain over Tuned Fixed | Corrected Student Interval | Losses from Reset |
|---|---:|---:|---:|---:|
| Lake | 768 | 0.01903 | 0.01681 to 0.02126 | 22 |
| Lake | 1,536 | 0.00752 | 0.00635 to 0.00870 | 7 |
| Inventory | 768 | 0.03816 | 0.02206 to 0.05425 | 21 |
| Inventory | 1,536 | 0.07149 | 0.05257 to 0.09040 | 7 |

Each row uses 768 fits. These four cases passed against both the tuned reference and exchanged choices. CliffWalking remained inconclusive. No fit had a severe loss against the tuned reference, but 21 of 124 switches lost on short inventory runs. On one fit both estimates favored a switch by over 0.13 and actual mean return fell by 0.311.

Splitting the observations passed none of the six [tests against pooling](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/stream/choice/summary.tsv`). On short lake runs it lost 0.000523, with three severe losses from reset. Value iteration on the same empirical table had higher mean return in five cases and tied in one without neural training. Those comparisons are descriptive. All actions at all live states had training data. The [cost table](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/stream/choice/panels.tsv`) includes 2,304 new fits and 291,373,056 new training rows.

### Choosing an Average for States Outside Training

A [second replay study](../../crates/bench/compare/compute/history/interpolation/README.md) tested 4,096 new fits at two training lengths. The selector used only the training samples. It ranked seven parameter averages on the training grid. The 24 test states lay halfway between grid points and supplied no evidence for the choice.

Exchanging the chosen indices between neighboring fits reduced mean return in all four conditions. Two passed the [gain and harm checks](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/history/interpolation/contrasts.tsv`). Against a tuned fixed average and the uniform average, six comparisons showed practical parity and two were inconclusive. Matching an index to a fit can matter even when a simple fixed rule works just as well.

A cheaper control solved the empirical model on the training grid, then interpolated adjacent Q rows at decision time. It beat selection by 0.00442 to 0.00488 across all four conditions. The selector suffered 30, 20, 1, and 0 severe losses in those comparisons. The table suffered none in the opposite direction. It used [720 bytes at inference](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/history/interpolation/costs.tsv`) against 1,816 for the network. These tasks provide dense data at every training state and a known ordering of contexts. The result leaves open what to use when many actions lack observations.

### Withholding a Whole Region

The [missing region study](../../crates/bench/compare/compute/history/regions/README.md) removed the middle half of an ordered context range during training and selection. Two nonlinear tasks each supplied 2,048 independent fits evaluated at 336 and 672 updates. The second task, Throughput, supplied no tuning data. Each policy trained from scratch on its own task. At 336 updates on Throughput the selector gained 0.001322 against uniform averaging. It gained only 0.000286 against the last seven checkpoints chosen on Recovery. No comparison established a useful gain against the tuned average. At 672 updates the fixed and uniform controls coincided.

Local interpolation and a quadratic fit to empirical Q values both won all four [comparisons](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/history/regions/contrasts.tsv`) against selection. Gains ranged from 0.00586 to 0.00965. Neither table lost 0.025 or more against selection. In the opposite direction there were 18 to 123 [severe losses](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/history/regions/cases.tsv`) per comparison. The tables needed [288 and 432 bytes](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/history/regions/costs.tsv`) for deployment inside the gap. This result still assumes a known ordering and data for every action at the observed anchors.

### Should Selection Get Its Own Samples?

The [holdout study](../../crates/bench/compare/compute/history/holdout/README.md) kept the gap in training states and used new data. Development now chose a fixed average separately for each task and training length. Every fit had 336 or 672 sweeps, each with 90 transitions. One method spent a quarter on ranking seven averages and the rest on training. Each task supplied 2,048 new blind fits. Both budgets used the same fits.

Independent ranking and ranking on the same number of training samples gave [equivalent returns](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/history/holdout/contrasts.tsv`) within 0.0005 in three settings. The fourth was inconclusive. At the shorter training length, selection gained 0.00011 to 0.00026 over the tuned fixed average. Against the fixed average trained at full length, it lost 0.00115 to 0.00226 in every setting. The [breakdown](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/history/holdout/balance.tsv`) includes changes in target timing and the averaging window. It cannot isolate a penalty per withheld sample.

Use the full training budget for these tasks. Both empirical tables also beat the holdout method in every setting. This comparison concerns reserving transitions inside a fit. We still used independent development and validation data and kept the final test panels separate.

## Risk, Progress, and Transfer

The [failure audit](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/risk/prior.tsv`) accounted for all 144 intermediate-noise regressions of Variation. Each replaced Left at reset with Up, which could slip toward a fall. All 76 severe high-noise cases retained by Fall chose Down. That command returned to reset with a repeated chance of falling. Assessing only the risk of a single action misses this cost.

Both [risk panels](../../crates/bench/compare/compute/risk/README.md) charge calibration, probes, partial simulations, and completed simulations. Online decisions use observations. The independent forward check uses the true laws only after the policy is frozen. The [matrix](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/risk/matrix.tsv`) records completion, return, falls, repeated failures, tail behavior, and time at reset. The original threshold of −1,000 cannot occur on Bridge. The follow-up registered −200 for that task.

Reusing observations from later simulation steps and from within skills improved return and completion in three of four pooled comparisons. After checking each noise band, only the two cliff comparisons passed. With the same reuse rules and total calls as the fixed splits, [uncertainty allocation](../../crates/bench/compare/compute/risk/reuse/README.md) lost 3.87, 3.13, and 30.61 return in the first three comparisons. The fourth was inconclusive. On Bridge with delayed failures and 96 calls per state, severe cases fell from 235 to 133 with reuse. A tuned 75% probe share had seven. The two schedules produced different observations. Primitive observations left uncertainty about the outcome of a whole skill.

A [minimum probe share](../../crates/bench/compare/compute/risk/minimum/README.md) spent the first quarter of the online budget on complete skills. Only two of 13 distinct comparisons passed. Both were against unprotected uncertainty allocation on the noisy cliff. Five failed and six lacked enough changes for inference. At 96 calls on delayed Bridge, severe cases fell from 138 to 56, but the minimum created 21 new ones. The fixed 75% share had seven. On draw 15151 the prefix detected two falls from reset. Three clean observations at position six still led to a policy with an 83.23% fall probability from reset. The [costs](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/risk/minimum/costs.tsv`) distinguish 733,009,920 sampled calls from 779,550,720 calls when each method pays separately for calibration.

### Reusing the Rest of a Skill

On Bridge a [paired experiment](../../crates/bench/compare/compute/risk/suffix/README.md) shared each complete skill observation with the intermediate positions it reached. Under delayed failure and a fixed 75% probe share, the mean reset return rose from −52.35 to −31.15. The probability of at least one fall fell from 14.64% to 3.64%. Among 1,536 new draws, severe cases fell from 30 to 8. Each panel eliminated eleven and introduced none. The [additional work](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/risk/suffix/costs.tsv`) included updating the estimates at intermediate positions. Fitting took about 11% longer. At 50% probes the shared estimator also had eight severe cases. These results do not establish which share is better. Under rare failure, 53 draws lost return against the direct estimate at 75% and the mean fell by 0.0163.

All eight [remaining severe cases](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/risk/suffix/residual.tsv`) started the skill at reset after three complete observations without a fall there. No earlier segment can supply evidence about that starting position. In a [post hoc comparison](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/risk/suffix/primitive.tsv`), fitting only the primitive actions from the same paid stream gave a mean of −24.03 and zero severe cases under delayed failure. It lost 0.286 in mean return against the shared estimates under rare failure. Removing the skill changes planning as well as the opportunity to decide again. The original study did not price extra decisions during execution.

### When to Decide Again

An [independent experiment](../../crates/bench/compare/compute/risk/commitment/README.md) tested that observation on two new panels. It retained the same probes, calibration, and samples for every fit. Each failure band contributed 6,144 draws, shared across budgets. The table gives the difference between a policy restricted to primitive actions and one with the complete skill and shared continuations.

| Failure Band | Calls per Root | Return Change | Any Fall with Skill | Any Fall with Primitives | Extra Decisions per Episode |
|---|---:|---:|---:|---:|---:|
| Delayed | 96 | +6.506 | 3.451% | 0.008% | 1.633 |
| Delayed | 192 | +0.498 | 0.289% | 0% | 0.156 |
| Rare | 96 | −0.298 | 3.115% | 2.006% | 14.005 |
| Rare | 192 | −0.166 | 3.035% | 2.060% | 13.921 |

With delayed failure, severe cases fell from 20 to zero at 96 calls. Neither method had a severe case at 192. The [finite-sample lower bounds](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/risk/commitment/bounds.tsv`) on mean gains were 5.480 and 0.262. Keeping the skill estimates but interrupting each skill after its first step gave the same decisions as the primitive policy in this band. On draw 24693 at 96 calls, committing at reset led to a 73.27% chance of a fall. Interrupting allowed a slower move at position 15 and avoided the fall.

At a constant [price per extra decision](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/risk/commitment/paired.tsv`), the delayed gains would disappear at 3.984 and 3.186 return units. This calculation treats internal skill steps as free of controller charges. In the rare band, the primitive policy lost return on 2,477 and 1,892 draws. Both means met the registered one-unit tolerance. The [conservative tail bounds](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/risk/commitment/decision.tsv`) left both rare conditions unresolved. Choose based on the cost of revisiting a decision and how much a late error costs.

A [later check](../../crates/bench/compare/compute/risk/commitment/dispatch/README.md) used one byte per state to remember consecutive fast actions. Both policies can reuse a command when the next state matches the plan. On rare Bridge the difference fell from about 14 lookups to 1.15 and 0.94. Primitive then needed about 13.4 extra successor checks at each budget. The return difference remained. Fewer table reads alone give no measure of elapsed time.

### Learning from Other Histories

A [hidden guard](../../crates/bench/compare/compute/transfer/README.md) tests skills recovered from histories of different quality. A second skill improved five of six means. Updating predictions helped with a stable guard and hurt under changes. In a [new transfer panel](../../crates/bench/compare/compute/transfer/trust/README.md), a low score on the source could discourage trying the new destination. At 48 stages after a reward moved, adaptive trust lost 0.118 and 0.091 per stage to a fixed 25% mixture. Both used zero exploration bonus. A [supplement](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/transfer/trust/sensitivity.tsv`) raised the adaptive bonus to 0.25 and reversed the ranking. The fixed control did not get the same tuning opportunity.

When collecting a source for just one target, the practice policy had higher means in all eight conditions. It spent the budget on target attempts and tuned exploration separately. The gains combine changes in evidence, estimation, and tuning. With a matched bonus and window at 48 stages after the move, practice still led adaptive trust by 0.150 and 0.152. The cost changes when several targets reuse a source.

### Equal Tuning for Each Policy

A [new study](../../crates/bench/compare/compute/transfer/matched/README.md) gave each policy the same nine combinations of exploration and guard memory on development. A separate validation choice among five constant weights again selected 25% at both horizons. It duplicated the main fixed comparison and cost more to tune.

Against that 25% mixture, adaptive trust passed six of eight [joint checks](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/transfer/matched/decisions.tsv`). With 48 stages and moved rewards, mean return rose by 0.048 and 0.031 per stage. The adjusted intervals were 0.039 to 0.056 and 0.024 to 0.038. At 12 stages it fell by 0.028 with a steady guard. The estimate with a changing guard was inconclusive.

The results depend on the tuned bonus and the reward map. On the moved maps at 48 stages, none of the 768 histories in either condition lost more than 12 points averaged over eight games against the 25% reference. Individual games exceeded that loss 134 and 140 times. The [cost ledger](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/transfer/matched/costs.tsv`) counts 13,639,680 decisions and 109,117,440 route scores. Equal score counts do not ensure equal elapsed time.

### Holding Exploration Fixed

On two closely related maps the [guard partition test](../../crates/bench/compare/compute/transfer/layout/README.md) changed which routes a guard could intercept together. At 48 stages, adaptive trust with a bonus of 0.25 beat a fixed 25% source weight without a bonus by 0.052 and 0.053 per stage when the rewarding routes were apart. It lost 0.060 and 0.059 when they shared a zone. Each map reused the same 768 source histories. In the favorable split the two policies still differed by more than 12 points against adaptive trust in 161 and 158 of 6,144 individual games.

The [exploration diagnostic](../../crates/bench/compare/compute/transfer/factorial/README.md) added just the two missing combinations on those same histories. **Matching the bonus reversed the observed ranking.** With a bonus of 0.25 for both, adaptive trust lost about 0.012 in both split conditions and gained 0.052 and 0.053 when the guard could cover both destinations together. Removing both bonuses gave the same directions with larger losses on split routes. The diagnostic was chosen after seeing results. All 36 corrected normal intervals excluded zero and all 36 distribution-free intervals included it. The two rules also started at different source weights.

### Starting at the Same Weight

The [matched start experiment](../../crates/bench/compare/compute/transfer/initial/README.md) held exploration at 0.25, started both policies at 50% trust, and allowed one to update that weight. Their first choices agreed in all 12,288 games. On one map with both rewarding routes in a single zone, updating gained 1.35 points per 48-stage game in the sample, about 0.028 per stage. On split routes the sample gain was 0.08 per game, about 0.002 per stage. The two panels disagreed on the sign there, and the interval spanned zero. All nine distribution-free intervals included zero.

The [loss check](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/transfer/initial/risks.tsv`) averaged eight games per history. Both assignments met that criterion. The 12-point limit per game corresponds to 0.25 per stage. In the split assignment, updating lost more than 12 points in 194 of 6,144 individual games. Its worst deficit was 82 points. Restrict the positive result to the tested initial weight and assignment.

## CPU Costs and Recovery

The [CPU study](../../crates/bench/compare/compute/system/README.md) used an optional Burn MLP plan, repeated inputs, and independent fixed policies. Across 24 training comparisons, median ratios of reference time to cached time were 1.37 to 1.95. The cache was slower once in 768 pairs. The two-worker search ratios against serial collection were 1.96 on Intel and 1.95 on Arm before calibration. The order of measurement mattered on Arm. The [timing comparison](../../crates/bench/measurements/samples.md) (`../../bench/compare/compute/system/timing.tsv`) charges each alternative for fitting the same model on 32,768 transitions without search. Adding this time to both serial and parallel collection times gave median ratios of 1.69 and 1.64 for one block of 1,024 transitions with search. This does not establish an advantage on small or changing batches.

Each processor completed 1,920 in-memory and 120 new-process restores. Losses and decisions agreed between these two builds. This is a test of the [experimental state format](../../crates/bench/compare/compute/system/checkpoint.rs). Production support for persistent training requires separate validation.

A [second timing experiment](../../crates/bench/compare/compute/system/repetition/README.md) separated repeated feature evaluation from reusing the target predictions. On one Arm CPU, 32 blind process pairs gave median ratios of 1.257 and 1.477 for batches of 22 and 44. Evaluating all four actions per distinct feature accounted for most of the observed benefit together with indexing. Reusing the target predictions alone never cleared the required 1.05 ratio. At batch 11 the complete comparison depended on order and remained unresolved. At batch 10 the index fell back early in every trial. Check feature repetition and setup costs on the intended workload.

## Choosing a Method

| Situation | Starting Point | A Useful Check |
|---|---|---|
| Search has a strict time budget | Compare the initial action and a fixed search at several widths. | Include the cost of scheduling. Keep the same prior and final decision rule when varying visits. |
| A model will see new states near training states | Try a uniform parameter average alongside a tuned fixed average. | On a dense ordered grid, include direct interpolation of empirical Q values. |
| The task or its dynamics will change | Evaluate the candidate on a new task before using its source score for selection. | Count severe losses against the fixed checkpoint. A transfer mean can hide policy failures. |
| A skill can fail late | Measure entire executions and reuse observed continuations only where the state captures all relevant history. | Include primitive actions, count how often the policy decides, and test progress from reset. |
| CPU batches repeat observations | Group identical features and evaluate actions together. | Compare a fresh target evaluation with a cached one and measure the setup separately. |

Compare scheduling by sample count to a calibrated estimate of gain when forecast errors are correlated. Include fitting, scheduling, and the recurrent calls in the same clock. For learning, withhold actions at the observed states and vary how much information the input coordinates convey about nearby states. Keep the empirical table in the comparison.

The [follow-up experiments](adaptation.md) separate useful work from setup time, compare ways to use partial search results, and test how action coverage, changing dynamics, and opponents affect policy choice.

## Audit the Evidence

Use the [measurement guide](../../crates/bench/measurements/README.md) for ordinary tests, independent collection, and the full offline review. The [study package](validation.md#check-the-saved-studies-offline) includes the observations. The [source package](validation.md#assemble-a-local-source-package) needs none.

Each linked protocol specifies the experimental unit, controls, held-out panels, confidence intervals, and correction family. Multiplicity corrections apply within registered families. No single interval covers this entire report. Local seed commitments document the chosen sets. They do not provide an independent custodian. A second CPU rerunning a seed checks implementation agreement and does not add an independent statistical observation.
