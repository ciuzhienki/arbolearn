# One Wave of Successor Scores on Real Boards

**Continue the execution method. Defer a change to play. Stop this particular training proposal on its single-label error gate.** In 48 positions a small [Go network](protocol.md#choice-of-environment) could serve four independent scored moves from its complete one-step update in a small fraction of the time needed to evaluate every legal successor. A biased prefix was cheaper in aggregate. For play, even the prior's single most likely move usually had a better predicted score. No game was played to a result.

## Which Work Disappeared?

The [algorithm](../drawset/proof.md) draws lists before seeing any successor value. Evaluate only the distinct moves that occur in the lists. A second pass over local numbers selects the winners. Even a very unlikely move is eligible. No visit count, search width, or score threshold is tuned. The required number of independent samples K and the inverse temperature β still define the question.

The [development protocol](protocol.md) fixes β = 1, K = 4. In each of 16 generated histories take one early, one middle, and one late position. The existing [adaptive search](../../../../../../docs/design/allocation.md) would ask a different question. Here Dense and Tickets must return draws from the same integer policy, with their scores. Prefix keeps the prior probabilities outside the largest affordable head. Price one prior request and two neural rows per request for every arm.

| Single Root | Successors across 48 | Neural Rows with Roots | Median Milliseconds | P95 Milliseconds | Total Seconds | Roots per Second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 12,538 | 25,172 | 224.01 | 251.43 | 10.752 | 4.46 |
| Tickets | 480 | 1,056 | 14.39 | 25.24 | 0.727 | 66.02 |
| Prefix | 442 | 980 | 15.16 | 23.88 | 0.677 | 70.95 |

Every single-root Tickets request beat Dense. The [paired ratios](../../../../measurements/samples.md) (`tables/ratios.tsv`) have median 0.06275, p95 0.11952 and maximum 0.15880. Each phase passed the [frozen gate](../../../../measurements/samples.md) (`tables/gates.tsv`). The [order check](../../../../measurements/samples.md) (`tables/order.tsv`) shows a difference. Across phases the medians were 0.07164 with Tickets first and 0.05445 with Dense first. Each order has eight pairs per phase. Position difficulty could explain some of this difference. Against Prefix, Tickets won 21 of 48. Its median paired ratio was 1.042 and its worst 2.049. The total time ratio of 1.075 is close to the ratio 528/490 of realized requests. Tickets included construction of its optional probability label. Its separate cost was not timed. Individual time medians, a median of ratios and a ratio of totals answer different questions.

With 16 roots together, throughput was 4.49, 91.37 and 98.95 roots/s respectively. These are the same positions and draws with just three wide requests per arm. The order changes with game phase. These descriptive timings cannot separate the two effects. [Service costs](../../../../measurements/samples.md) (`tables/service.tsv`) include serialization, inference, sampling, and local assembly. [Response ratios](../../../../measurements/samples.md) (`tables/pairs.tsv`) exclude request encoding. There were two client barriers per call. The engine still split each wave into many physical batches.

There was [no observed drift](../../../../measurements/samples.md) (`tables/drift.tsv`) in the repeated roots or successor scores. For each arm, changing width preserved all query sets, draws, and reported scores. The three arms use independent streams. Equality of the **law** for Dense and Tickets follows from the [construction](../drawset/proof.md). This check tests its assumptions on the observed numbers. A one-unit change in the agreed representation would have blocked the exact service claim.

## Is This a Good Move?

These are expectations under the [model](protocol.md#model-and-target), conditional on the 48 full menus. With half credit for a no-result, the predicted rate change is half the Q change. Hit is the mass on **any** best model score. At β = 1 this table charges the expected successor requests to draw **four** moves from each stochastic policy with score delivery for Prefix, Importance, and the complete target. Four draws from a single estimated importance distribution can be correlated. That control also relaxes the output contract. The scores and hits are for one draw. For the target alone, the expected price drops to 3.92 successors if only one scored draw is required. All methods also need the prior. The first two rows require no returned successor scores. The last row uses full information.

| Policy | Expected Successors | Mean Q | Regret | Hit | Losses to Mode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior draw | 0 | 0.04330 | 0.05439 | 0.2434 | 37 |
| Prior mode | 0 | 0.07461 | 0.02308 | 0.3958 | 0 |
| Prefix | 9.23 | 0.04659 | 0.05110 | 0.2515 | 37 |
| Conditional on top 16 | 16 | 0.05285 | 0.04484 | 0.2690 | 36 |
| [Importance weights](../drawset/snis.md) | 9.67 | 0.04849 | 0.04920 | 0.2536 | 37 |
| Complete target | 9.67 | 0.04867 | 0.04902 | 0.2540 | 37 |
| Best score | 261.21 | 0.09769 | 0 | 1 | 0 |

The complete update improved the model score over prior sampling by 0.005366. The [descriptive interval](../../../../measurements/samples.md) (`tables/effect.tsv`) on 16 game means was [0.002395, 0.008338]. Improvements by phase were 0.001022, 0.008135 and 0.006941. All three phases passed the model gate of +0.001 against sampling from the prior, the first by a narrow margin. This gate measures score dispersion. The direction follows from monotonicity. The important contrast is with direct play. Against the prior mode the updated distribution lost 0.02595 on average, with two losses above 0.1 and a worst loss of 0.2340 in the middle phase. Restricting the posterior to 16 moves raised predicted value at all 48 roots. That restriction also changes the objective and costs more successors than Tickets on average. Selecting the best of the returned moves would define another policy. The table does not evaluate it. There is no independent reward in this comparison.

## Why Stop the Proposed Training Run?

The integrated ticket vector is unbiased. Its [squared error](../../../../measurements/samples.md) (`tables/learning.tsv`) to the full target sums the squared coordinate errors within a root and averages their expectations over roots. It falls from 0.18555 for four sampled indicators to 0.11732. At the same expected price, importance sampling reaches 0.02654. Even the prior has error 0.000683, though it gives no update to a student already equal to it. The [interpolated prefix](../drawset/baselines.md#reserve-the-tail) reaches 0.00004571 and keeps about 83% of the target's inner product with the desired change. It beats Tickets at every root. The separate full-or-prior correction produces a negative entry on its full branch at 40 roots.

For **any unbiased vector supported on the same paid set**, the mean [inclusion bound](../../../../measurements/samples.md) (`tables/budget.tsv`) is 0.009660. Even optimizing the inclusion probabilities at the given expected cost with knowledge of the target leaves a lower bound of 0.006928 under the same support requirement. Thus changing the order of these lists alone cannot bring that class down to the observed prefix error. The next opportunity is to allow mass on unpaid moves, control bias through an occasional correction, or test the value of exact draws when that is the output a caller actually needs. Label error alone does not measure the progress of a trained network.

## Limits and Reproduction

The [other settings](../../../../measurements/samples.md) (`tables/quality.tsv`) stress the cost. At β = 4, four draws already require an expected 145.03 distinct successors on average. The expected number of list tickets before grouping is K times the ratio of the common upper and lower multipliers, about 11,924. This is the `bound` on distinct requests. The `proposals` column in the budget table refers to a different method, the importance comparator with about 10,430 draws. At β = 1, one draw needs only 3.92 distinct successors. Do not transfer the primary wall times to either case. In the pairs table the two request ratios average within-pair ratios. The wall and response columns ending in `ratio` divide total times. The largest service batch counts logical successors before the engine splits them. The maximum total variation from rounding at the primary setting was below 2 × 10⁻⁸, relative to a continuous exponential on the same recorded scores.

This is a development result on one checkpoint and one device. The histories are new draws. Their positions may have occurred in training. [Reproduce the experiment](reproduce.md) or [recompute the estimates independently](oracle.md). For a separate task, keep the same distribution contract and include the strongest affordable approximate policy, an independent outcome, and a direct action. A general recommendation needs a reason to want these exact draws.
