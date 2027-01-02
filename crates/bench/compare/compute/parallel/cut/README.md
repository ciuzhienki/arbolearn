# Can a Better Value Estimate Eliminate the Best Action?

**Yes. Keep the original ranking.** On weighted latency, a one-sided update reduced mean squared error by about 60% but eliminated the last optimal action more often. Even a perfect second cut could have improved the mean gap by only 0.000769 of the action range. The [spending rule](protocol.md) required 0.001. This ends the test of that update on this schedule. The [underlying principle](principle.md) remains worth testing when a forecast targets the optimal value and the first reply can be much worse.

This retrospective check uses the [existing cut study](../../width/cut/README.md). Its aggregate results were known. We froze the question, controls, and stopping rule locally before opening the archived rows for this analysis. No new search, solver, or blind sample enters the calculation. The original [protocol](protocol.md) retains its exact bytes. In the [inventory](plan.sha256) only its path changed on moving the analysis here. The analysis code and tables came later.

## The First Reply

At 32 visits each of 16 legal root actions gets a prediction. The first cut retains eight. Each survivor then gets one reply. The second cut keeps four. The remaining eight visits and final choice are outside the comparison. [T16, M16, and W16](../../width/backups/README.md) use the same average after one reply. The earlier correction C needs at least two replies. The reader verifies identical evidence and cuts across all four searches and counts the shared prefix once.

Write u for a survivor's first estimate and t for its second. In root units the reply is q = 2t - u, including any initial reward. Rule P takes the larger of u and t if the root player moves again and the smaller if the opponent moves next. K instead compares u and q. Both preserve the original log prior, second multiplier, and slot order on ties. U and Q use the respective estimates alone. Z4 ranks the same eight by prior alone. None has access to exact labels when choosing.

The [reader](prefix.py) checks the captured binary64 values as exact fractions. Weighted latency (L) uses integer route costs divided by a power of two. The game of Dots and Boxes (D) uses one or four rollout scores and grants another turn for completing a box. No path can reach a terminal in two placements with sixteen edges left. The full interval [0,9] still applies. We check both score grids and the legal actions. A reply can be shared by several parents.

## What Survives

For each start subtract the best exact return among retained actions from the optimum among all sixteen. Divide by the full action range, scoring a flat menu as zero. Lower is better. A miss leaves no optimal action in the set, including any missed at the first cut. Each task covers 32 starts with two priors and two leaf settings per start. The [full comparison](../../../../measurements/samples.md) (`effects.tsv`) reports raw loss, errors, and severe changes.

| Rule | L Mean Gap | L Misses | D Mean Gap | D Misses |
| --- | ---: | ---: | ---: | ---: |
| T, M, W, C | 0.000769 | 4 | 0.251302 | 51 |
| P | 0.005869 | 7 | 0.220052 | 44 |
| K | 0.004141 | 6 | 0.173828 | 38 |
| U | 0.007445 | 7 | 0.289714 | 60 |
| Q | 0.007915 | 7 | 0.239583 | 50 |
| Z4 | 0.024476 | 31 | 0.250651 | 54 |
| One fitted weight | 0.001763 | 4 | 0.247396 | 51 |
| Two fitted slopes | 0.001763 | 4 | 0.173828 | 38 |

We [selected weights](../../../../measurements/samples.md) (`context.tsv`) for even starts on odd starts and vice versa. Entries give weights on q in quarters. The separate slopes depend on whether the reply helps or hurts the next mover. The 25 pairs include the five common slopes and P. On L the selected single and paired weights changed 32 and 28 shortlists relative to T but gave equal mean gaps. On D both paired fits chose K.

### Weighted Latency

All first cuts retained an optimum. P changed 51 of 128 shortlists. It rescued an optimum twice and lost the last one five times. Mean raw loss rose from 6.28 to 36.91 weighted arrival units. The normalized gain was −0.005099, or −0.005319 after removing the most favorable start. No additional loss reached the severe threshold of a quarter of the legal range. The [checks](../../../../measurements/samples.md) (`gates.tsv`) use one vote per start.

Every forecast here represents a feasible route. Its return cannot exceed the best return following that first stop. Keeping the higher estimate can therefore only reduce or preserve individual errors. Of the [1,024 replies](../../../../measurements/samples.md) (`settings.tsv`), 518 lowered the estimate, 445 repeated it, and 61 raised it. The mean squared error fell from 15,800,754 to 6,371,582. With both informed inputs, all 256 replies repeated the parent value.

On input 26 with uniform priors and plain leaves, all eight replies lowered the estimate. P raised the estimate of optimal action 3 from −24,982 to −23,379, closer to its true return of −20,057. It raised two competitors by more, to −22,055 and −22,053. Action 3 fell out. The best remaining action lost 1,058 units, or 0.243891 of the range.

### Dots and Boxes

The first cut had already lost every optimum in 29 decisions. P changed 40 shortlists and rescued an optimum nine times. It excluded the last optimum twice. The nine severe gains affected six starts. Severe losses affected two starts. They accounted for 2/128 decisions overall and 2/40 among changes. On input 16 with an informed prior and one rollout P discarded edge 11. The best remaining payoff fell from five boxes to three. The mean gain of 0.03125 fell short of K's 0.07747 and could not rescue L.

These are opportunities at one cut. The [completed searches](../../../../measurements/samples.md) (`context.tsv`) had mean normalized regret 0.03975 on L and 0.54948 on D. Taking the highest prior directly gave 0.28942 and 0.44792. Of 43 final T misses on L, 39 still had an optimal candidate after the second cut. A changed shortlist could affect all later evidence. This replay cannot establish a change in final regret.

## Cost and Reproduction

The [original T decisions](../../../../measurements/samples.md) (`../../width/cut/costs.tsv`) used 4,096 visits per task. L used 4,224 serial calls and rows, 4,096 transitions, 61,308 rollout moves, and 506,948 probes. D used 4,157 calls and rows, 151,129 rollout moves, and 30,111 probes. Its model transitions were not measured separately. Median decision times summed to 14.848 and 8.083 ms respectively for the complete logged searches. P would add eight comparisons and at most sixteen saved first prices per root, with no extra request or simulation through cut two. We did not time a deployed P search.

The replay computes 26 rankings per decision and reuses them for both fits. Each fold compares 25 settings on 64 decisions. The initial analysis took 0.992 CPU seconds and 1.018 wall seconds on one local core, including file verification. A second check of the identities and worst cases used 1.041 CPU seconds. These figures exclude development.

Use Python 3.11 or later. The [offline tests](test_review.py) need no archive. For a full replay set `records` to the restored [compute-cut](../../../../measurements/README.md) directory containing `search.gz` and `labels.gz`.

~~~sh
d=crates/bench/compare/compute/parallel/cut
python3 -BS "$d/test_review.py"
python3 -BS "$d/review.py" --records "$records"
~~~

The [replay](review.py) verifies the plan, both archive digests, both decision digests, costs, and four tables. Missing data fails. To use the [original study's reproduction procedure](../../width/cut/README.md#reproduction) without the archive, pass the resulting records directory with `--fresh`. This checks all non-clock digests and results and prints the new timing sums. The original study separately verifies its 177 source inputs and solves the labels. This supplement uses those verified labels.
