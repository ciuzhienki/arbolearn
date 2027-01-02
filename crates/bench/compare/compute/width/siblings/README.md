# Does Sharing the First Simulation Protect Good Actions?

**Keep the existing search defaults.** Sharing random numbers reduced first-action gap errors substantially on Dots and Boxes and on weighted tardiness. Those gains did not establish better final choices. On Dots the first round saved some optimal actions, but the next round eliminated others. On scheduling a simple dispatch rule still beat the search. Equalizing root visits made the final decisions worse on both tasks.

## What Changed

The [earlier experiment](../backups/README.md) found that Dots and Boxes often lost every optimal action before a different backup could affect elimination. We changed how sibling evaluations share simulation noise. I uses a fresh stream for each action. S gives every candidate the same sequence of random draws at its first evaluation. On Dots and Boxes each sibling restricts a permutation of all 24 edges to edges still available. Scheduling uses a new permutation of all 12 jobs at each step to form an ordered pair of remaining jobs. Othello shares words at each ply, including passes. Under independent uniform draws each candidate keeps the original continuation law. Root predictions, priors, and deeper evaluations retain the old streams.

M16 keeps one initial prediction and assigns the remaining weight to the best visited replies for the mover below the root. T16 uses the original visit average. W16 allows a redraw of a below-average offer. All three use up to 16 candidates and Tracking. B replaces sequential halving by least-visited turns and keeps the original readout. It changes both depth and eligibility. Z takes the top prior with no tree. F tries each first job and schedules the remainder in decreasing weight per unit time.

We froze the [protocol](protocol.md), [sources](source.sha256), [binary digest](../../../../measurements/samples.md) (`freeze.json`), and [seed commitments](../../../../measurements/samples.md) (`commitments.json`) locally. We [chose a control](../../../../measurements/samples.md) (`selected.tsv`) among 17 fixed methods on 48 development starts per task. The [screen](../../../../measurements/samples.md) (`screen.tsv`) used those starts and another 48 per task for validation. Only SM16 over IM16 on scheduling qualified. We kept all nine comparisons in two independent blind panels of 128 starts per task. Every start crosses two priors, one and four continuations per evaluation, and budgets of 32 and 128 visits. Exact optimal continuation scores each final root action. Each independent observation averages those eight paired decisions. Flat menus contribute zero to gains scaled by the span of the legal payoffs.

## Blind Results

The [joint intervals](../../../../measurements/samples.md) (`confirm.tsv`) target 95% family coverage. They use paired start means and a Bonferroni correction across nine approximate two-sided Student intervals and nine one-sided exact binomial bounds. Gains and endpoints are percentage points of the legal payoff range. Positive values favor sharing. The table counts [paired changes](../../../../measurements/samples.md) (`pairs.tsv`) and reports regret and worst losses in game points, boxes, or weighted tardiness units. A severe loss means a win becomes a loss, at least three boxes are lost, or tardiness rises by at least 1,639.

| Task | IM16 Regret | SM16 Regret | Gain | Adjusted Interval | Better / Worse | Severe Gains / Losses | Worst Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Othello | 0.158 | 0.159 | −0.24 | −1.95 to +1.46 | 47 / 54 | 37 / 32 | 2 |
| Dots and Boxes | 0.838 | 0.818 | +0.32 | −3.63 to +4.27 | 313 / 313 | 72 / 41 | 4 |
| Weighted tardiness | 120.62 | 109.29 | +0.43 | −0.14 to +0.99 | 359 / 288 | 3 / 0 | 1,383 |

SM16 and IM16 both visited an optimal action on all 6,144 decisions. SM16 selected one on 1,866 of 2,048 Othello decisions, 1,112 on Dots, and 816 on scheduling. There were 157 flat Othello starts, five flat Dots starts, and no flat schedules. Changes of action need not change the payoff. Of 744, 1,095, and 685 changed actions respectively, severe drops affected 4.30%, 3.74%, and 0%. The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) gives the absolute payoffs, costs, hits, and coverage for each prior.

On scheduling the gains were +0.66 and +0.19 points in the two panels, +0.54 and +0.31 at 32 and 128 visits, and +0.29 at the cap of 65 evaluator rows. Only 975 of 1,024 capped pairs used equal rows. On those pairs the gain was +0.29 points after averaging within each start. All capped pairs on the two games used equal rows. Sharing scored −1.03 on Othello and −0.82 on Dots at that cap. At ordinary budgets the two methods matched rows in 1,389, 682, and 536 of 2,048 pairs respectively. These subsets depend on search outcomes.

The worst scheduling loss against IM16 was panel A, start 46, uniform prior, four continuations, and 32 visits. We counted any severe loss to IM16, T16, M16, the tuned method, Z, or informed F across all eight cases. By this measure SM16 harmed 35 Othello starts, 57 Dots starts, and zero scheduling starts. The corrected upper bounds on those risks are 20.59%, 30.23%, and 2.27%. Only the last bound meets the 5% limit. This concerns whole starts across cases. The zero count on scheduling leaves smaller losses unconstrained.

### Strong Controls

Only scheduling passed screening. Its adjusted interval still contains zero. SM16 reduced mean weighted tardiness by 21.28 units relative to the selected fixed searches V16 and G16. It used 9.0% more model rows, 3.6% more simulated steps, and 15.4% more decision time. With the informed prior SM16 gained 38.06 units over Z but lost 21.89 units to F. The dispatch rule used 144 placements per decision and reduced mean regret to 50.70, compared with 72.59 for SM16. Their measured totals for 1,024 choices were 0.805 and 128.010 ms, respectively. F uses the informed rule's inputs, so its uniform-prior repetitions are descriptive only.

On Dots with the informed prior the [selected control](../../../../measurements/samples.md) (`selected.tsv`) W4 had regret 0.445, Z had 0.355, and SM16 had 0.601. SM16 improved 73 decisions and harmed 188 relative to Z. There were 38 severe losses in 516 changes. On Othello SM16 improved 46 and harmed 21 versus informed Z. Forbidding overrides would also block those gains. The descriptive shared-minus-independent gains under T16 were +0.56, +0.29, and +0.18 points in task order. Under W16 they were +0.24, +1.77, and +0.33. These additional comparisons have no confirmation test.

## From First Estimates to Final Decisions

[Mean squared error of the first payoff gaps](../../../../measurements/samples.md) (`differences.tsv`) for a single continuation fell from 17.07 to 9.47 on Dots and from 6.70 million to 2.61 million on scheduling. At four continuations it fell from 5.33 to 3.18 and from 2.24 million to 1.24 million. Othello improved only with one continuation. The [covariance estimates](../../../../measurements/samples.md) (`differences.tsv`) use differences between the first draw and the average of the other three within a start. Estimated covariance among sibling scores rose from 0.02 to 2.95 on Dots and from −0.015 million to 1.81 million on scheduling. These estimates are noisy and need no extra evaluations.

On 164 Dots starts with a capture available, an informed prior, one continuation, and 32 visits, [elimination of all optimal actions](../../../../measurements/samples.md) (`cuts.tsv`) fell from 23 to 11 at the first cut. The second cut added 16 with independent draws and 28 with sharing. The two cuts together lost every optimum on 39 starts under each rule. Final errors fell from 45 to 44. Holding the independent empirical scale fixed while using the shared estimates lost 12 at the first cut. Changing only the scale lost 21. The [offline crossover](../../../../measurements/samples.md) (`scale.tsv`) concerns the first ranking alone. With four continuations the first cut lost 14 under either matched setting, and final errors rose from 32 to 34.

A **post hoc** check matched the single-continuation errors by panel and start. Only 18 of the 39 early losses were common to both methods. Of 23 starts eliminated in the first round by IM16, SM16 eliminated eight at the first cut and three at the second. It made one later error and chose an optimum on eleven. It also lost every optimum at the second cut on 15 starts where IM16 had made an optimal final choice. In all, sharing changed 20 wrong decisions to correct ones and 19 correct ones to wrong ones.

To reproduce this check, read the two blind files with an ordinary tab-separated reader after gzip decompression. Within each Dots block use the labels after the last vertical bar in field 4 of its E row. Retain starts where a square has only one edge in the label set. Form a bit mask from the IDs attaining the highest label. For each of the IM16 and SM16 P rows with settings 1, 0, and 32, intersect that mask with the two decimal masks before the first comma of field 15, then with the bit for the chosen ID in field 6. Use one-based field numbers. The first empty intersection identifies first cut, second cut, or final error. Count matched categories by start.

Equalizing root visits with independent draws scored −1.27, −3.10, and −1.36 points against sequential halving. The last two adjusted intervals exclude zero. Even within the balanced schedule, sharing gained only +0.32, +1.82, and +0.48 points, with all three intervals crossing zero. In scheduling, incomplete rounds favor jobs that receive one extra visit. The loss persisted at whole rounds of 24 and 120 visits, averaging −1.10 points there. At 32 visits on Dots each candidate had just one visited reply. T, W, and M gave identical outcomes with balanced visits in this setting. Forced coverage and shallow replies cannot distinguish their backups.

## Work and Limits

The [four stages](../../../../measurements/samples.md) (`work.tsv`) used 292,864 decisions, 22,324,904 visits, 19,577,478 model rows at one row per request, and 627,296,554 simulated steps including prior probes. Direct controls added 11,264 menus and no model rows. Dots and scheduling recomputed permutations at every first child, totaling 18,304,000 permutations across 9,898,240 distinct stream positions summed within decisions. No cached timing was measured. Each decision clock covers method setup through disposal. Writing the trace and formatting the labels take place outside that clock. Decision clocks totaled 42.587 s. Setup, exact solving, and label formatting took 0.002, 0.791, and 0.006 s. T16 repeats had identical choices and work with total time ratios of 1.004, 1.002, and 1.003.

A separate exact recomputation checked selection, timing totals, and all nine screens with rational arithmetic. Numerical integration verified the Student multiplier of 3.020754. An independent tally from the first-action labels agreed with all nine severe loss unions. Python 3.15.3 repeated the archive review.

The original optimized worker built in 47.64 s. Four launches with compression took 47.95 s and the workers consumed 45.22 CPU seconds. They ran sequentially on logical CPU 14 of the shared machine [HW4](../../../../measurements/hardware.md) Linux host with glibc 2.44, Rust 1.101.0, and Python 3.12.12. These are descriptive single-pass times. A step here counts a simulated move or prior probe. Search tree operations, draws, comparisons, and sorting contribute to elapsed time separately. Results apply to fresh trees, these continuation policies, and the tested budgets.

## Reproduction

Use Python 3.12 or later, Rust 1.101.0, and the measured `compute-siblings` source export. The first command checks tiny examples offline. The following commands check the Rust adapters, build an optimized worker, test an end-to-end fixture, and replay all four [released schedules](../../../../measurements/samples.md) (`reveals.json`). They need no measurement archive. A replay must match every [non-clock field](decisions.sha256) and every development selection. Its tables retain the new timings separately.

~~~sh
d=crates/bench/compare/compute/width/siblings
python3 -BS "$d/test_siblings.py"
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/siblings.XXXXXXXX")
python3 -BS "$d/build.py" --work "$w/check" --check
python3 -BS "$d/build.py" --work "$w/run"
python3 -BS "$d/test_siblings.py" --worker "$w/run/worker"
python3 -BS "$d/review.py" --worker "$w/run/worker" --records "$w/replay" --fresh "$w/tables"
~~~

Use `scripts/test/compute siblings` with the [measurement cache](../../../../measurements/README.md) for full archive review. Alternatively run `python3 -BS "$d/review.py" --records DIR` on the folder containing the four [compressed stages](records.sha256). This checks exact bytes including clocks, independently recomputes the labels, first draws, Dots cuts, and selection gates, and requires agreement with all the published tables.
