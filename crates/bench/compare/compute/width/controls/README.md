# Does a Common Search Rule Transfer Between Control Tasks?

**Keep the current settings.** The common rule Q32 beat the T16 play control on mean regret in eight of twelve settings. It beat a search rule selected separately for each setting in only two. **No setting cleared both statistical comparisons.** A setting is one task, prior, and visit budget. The tests cover one decision with optimal continuation on synthetic control tasks.

The most useful result came from a simpler comparison. **On these tasks, the strongest direct control chose the action with the highest mean of two cached forecasts.** This took less than a microsecond per root after fitting. None of the 434 fixed search results had lower observed mean regret. This pattern prompted a [retrospective check](#how-reliable-is-the-forecast-comparison). A system without full state coverage and a second independent predictor may face a different choice.

## Which Information Did Each Rule Use?

Each pool shared an empirical model across eight decisions. The three tasks were an eight by eight slippery lake with four moves, continuing inventory with 24 order sizes, and a new four leg [dispatch task](dispatch.rs) with 48 possible destinations at the root. At each later leg a driver can choose one of three routes. The [protocol](protocol.md) gives the dynamics and margins. Each of the two final panels contains 128 independent pools per task, giving 2,048 roots per task across the two panels.

For **every legal state and action** we drew three separate blocks of 16 transitions from the same stationary simulator. Call their empirical models A, B, and C. They share the underlying world, with separate samples conditional on that world. Each model uses observed frequencies. The [MDP constructor](../../../../../../src/rl/mdp.rs) removes branches with zero observations. No hidden transition probability or unobserved branch reward reaches search.

- Solve B by value iteration. Evaluate each action with A's dynamics and rewards and B's continuation values to get q. Search uses this same model and bootstrap value.
- Solve C separately and compute its own action values r. This is another fitted model of the same task. Infinite horizon solves use discount 0.9 and a Bellman residual at most 1e-12.
- Mean selects the largest `(q + r) / 2`. The informed search prior uses the same ranking at every decision, with probabilities proportional to the exponential of standardized mean scores. The uniform prior ignores r. All rules share the cost of preparing both forecasts. Root order is shuffled once per decision and shared across rules.
- Only after creating the search inputs do we solve the original simulator for the scoring labels. The [worker](main.rs) passes only the fitted inputs to search. The [reader](panels.py) reconstructs lake and inventory labels from the [independent reference](../oracle.py) and dispatch labels by backward induction. It checks the sampled states, root orders, candidate masks, visits, and model bills.

Regret is best true action value minus chosen true action value. Lower is better. All three tasks share the same way to construct A, B, and C. These results measure the value of extra search **after** two full empirical solves and two forecasts per action. They give limited evidence about other ways of fitting or forecasting. Search can deepen the use of A, but it never gets a fresh observation of the true simulator.

## What Passed the Registered Tests?

The [development and validation selections](../../../../measurements/samples.md) (`selection.tsv`) used 32 pools per task at each stage. Among four development finalists plus T16, validation selected **Q32** across all twelve settings. Q32 uses Sequential Halving with up to 32 root actions and PUCT below the root with exploration 1.25 and a first play reduction of 0.2. T16 uses up to 16 candidates and Tracking. The lake clips both to four actions, and inventory clips 32 to 24. Noise was zero. We selected the common rule by average opportunity normalized regret. The test uses each task's absolute payoff units.

The table shows **Q32 minus control regret in millionths of payoff**. Negative favors Q32. Brackets give marginal 95% paired Student intervals over 256 pools. Local denotes the separately selected search rule. Its estimate can miss stronger grid settings. Severe counts are pools with at least one root losing more than 0.02 on the lake or 0.05 on either other task relative to that control.

| Task | Visits | Prior | Against T16 [95%] | Severe | Local | Against Local | Severe |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: |
| Lake | 32 | Uniform | −100 [−295, 96] | 3 | T16 | −100 | 3 |
| Lake | 32 | Informed | 155 [−69, 379] | 4 | Q0 | 527 | 13 |
| Lake | 128 | Uniform | −93 [−326, 140] | 2 | R0 | 97 | 6 |
| Lake | 128 | Informed | −45 [−122, 32] | 1 | Q0 | 394 | 7 |
| Inventory | 32 | Uniform | 206 [−1,222, 1,634] | 70 | T16 | 206 | 70 |
| Inventory | 32 | Informed | 220 [−659, 1,099] | 39 | G2 | 1,746 | 46 |
| Inventory | 128 | Uniform | −1,624 [−2,582, −666] | 16 | P32 | −311 | 16 |
| Inventory | 128 | Informed | 180 [−252, 611] | 10 | P2 | 1,542 | 22 |
| Dispatch | 32 | Uniform | −38,760 [−43,185, −34,335] | 143 | G32 | 0 | 0 |
| Dispatch | 32 | Informed | −4,757 [−6,718, −2,797] | 76 | R2 | 2,945 | 133 |
| Dispatch | 128 | Uniform | −38,982 [−43,179, −34,785] | 140 | U0 | 14,570 | 219 |
| Dispatch | 128 | Informed | −2,570 [−3,918, −1,223] | 41 | R2 | 3,998 | 133 |

**Only the two uniform lake settings qualified as engineering candidates.** Both panel means, observed severe frequency, and model row ratio passed their point thresholds against both controls. The stricter [simultaneous tests](../../../../measurements/samples.md) (`paired.tsv`) split 0.05 over 24 one sided Student mean bounds and 24 exact binomial risk bounds. Mean increases must stay below 0.0002 on the lake and 0.0005 elsewhere. Severe pool upper bounds must stay below 5%. At most three severe pools can meet that bound. The row ratio must stay at or below 1.02. Of 24 paired checks only the informed lake at 128 visits passed against T16 alone. It failed against Q0.

The uniform lake at 32 visits illustrates limited precision. The estimated change was −0.000100, yet the simultaneous upper bound was +0.000209 against a margin of 0.000200. A rare loss may go unseen. A one unit decline at one of eight roots in 0.2% of pools would add 0.00025 to mean regret. With 256 pools there is about a 60% chance of observing none. The separate Hoeffding sensitivity bounds clear no margin. They are too wide to certify these small changes.

On dispatch with 32 visits and a uniform prior, Q32 admitted an optimal action in 1,363 of 2,048 roots, compared with 681 for T16. Both spent 67,584 model rows. The mean gain came with 367 individual losses, including 215 severe ones in 143 pools. The largest decline was 0.3900 at panel B pool 115, slot 5, with action 25 instead of 11. The [cases](../../../../measurements/samples.md) (`cases.tsv`) restore the panel, original pool number, and slot from the even and odd worker order. The `pool` field in the registered table is the concatenated record offset.

**Transfer was uneven.** Leaving out the entire lake, inventory, or dispatch family selected R32, Q32, or G16 respectively. The omitted family rules had lower mean regret than T16 in six settings and than the local choice in two. Only the lake map here was tested. Its intervals cover new fits and starting states on this map. The [companion Othello study](../../../../measurements/samples.md) (`../defaults/selection.tsv`) selected T16 independently, so its transfer duplicates the play control. Each team locked its choice before either looked at the final results.

## How Reliable Is the Forecast Comparison?

The direct Mean control was specified in advance. The full ranking, comparison with r alone, and multiplicity checks below are **post hoc**. The 434 comparisons reuse the same pools. Repeated policies often make identical decisions. They do not supply 434 independent replications.

| Task | Cached `q` | Direct `r` | Mean | Best Observed Search | Setting |
| --- | ---: | ---: | ---: | ---: | --- |
| Lake | 0.001887 | 0.002837 | 0.001087 | 0.001119 | Q0 |
| Inventory | 0.013022 | 0.013386 | 0.010444 | 0.010524 | V0 |
| Dispatch | 0.057059 | 0.058887 | 0.034556 | 0.034556 | U0 and V0 |

The lowest search regrets in the [full grid](../../../../measurements/samples.md) (`matrix.tsv`) all occurred at 32 visits with the informed prior. These are descriptive minima after looking at the panels. Of 434 search results, 432 had higher mean regret than Mean. In the two ties, UCT tried 32 different actions out of 48 and never went below the first layer. Every completed action had one visit. The [native tie rule](../../../../../../src/search/_root/_play.rs) favored the largest prior. Both UCT variants reproduced every Mean choice after paying 33 model rows each.

The [forecast audit](../../../../measurements/samples.md) (`forecast.tsv`) compares each rule to Mean on the same 256 pools. It sets paired changes within 1e-9 of zero to zero. Two sided paired Student tests with Holm correction across 434 search settings detected higher search regret in 351. Adding the twelve direct controls (q, r, an explicit sweep, and action zero on each task) gave the same 351. Among those were **135 of 217 informed** comparisons and 216 of 217 uniform comparisons. The latter include an information advantage for Mean, since uniform search never uses C. With only A and B as inputs, uniform Q32 lost on point estimates to cached q in all six settings. Informed Q32 beat q in all six but lost to Mean in all six.

All twelve marginal 95% intervals for Q32 against Mean favored Mean. After Holm correction over 446 comparisons, ten remained significant. The two exceptions were the informed lake settings. For cached q against Mean the adjusted probability on the lake was 0.0510. Lower point estimates do not establish strict superiority everywhere.

The `lo` and `hi` fields of the forecast audit give two sided Bonferroni Student intervals across 446 comparisons. For 334 search results the whole interval favored Mean. Separately, two sided exact sign tests on nonzero pool differences, corrected with Holm over the same 446 comparisons, favored Mean in 328 search results and search in none. The sign test concerns frequency of improvement. Its result can differ from a test of the mean. Neither analysis corrects for choosing which question to study after seeing results. Sparse differences can limit the Student approximation.

### When Could the Forecasts Be Available?

A small stationary simulator can support repeated sampling of every legal action from every state. An offline planner with sufficiently dense, independent transition logs might also form separate empirical tables. In either case, solving those tables and storing their predictions are prerequisites. A planner that sees only the trajectory it follows usually lacks this coverage. An application with a learned latent model, changing demand, or a large continuous state space would need a different experiment.

This study does not compare against pooling all 48 observations into a single model and solving it. Nor does it isolate the value of extra data from the value of combining predictors. The third table improves the information available to the informed methods, even though its collection and fit were charged to every method. Direct r alone uses C and is weaker here. The learned transition model used by search sees only A. Errors in A can matter more when search revisits the same model many times. The experiment did not establish that mechanism.

## What Did the Decisions Cost?

The [cost ledger](../../../../measurements/samples.md) (`costs.tsv`) aggregates measured work by stage and task. Each model fit serves eight roots and every search setting. Dividing the final fit total by the 2,048 roots per task gives the following amortization. The last columns are microseconds per root on one shared two core x86 host.

| Task | Transition Samples | Forecast Actions | Fit | Mean | Fresh Sweep |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lake | 1,272 | 61 | 1,042.5 | 0.178 | 1.551 |
| Inventory | 3,456 | 192 | 3,978.5 | 0.336 | 9.268 |
| Dispatch | 4,896 | 300 | 493.0 | 0.328 | 12.478 |

The three fits use 10,176, 27,648, or 39,168 transition samples per pool respectively. Forecast actions count the q and r passes over the full tables and the repeated root reads. The fit clock includes drawing these observations, two value iterations, preparing the two priors, and compiling both model graphs. It excludes creating the original world and solving the true labels. There are no separate solve clocks or measurements of the savings from omitting a fit. Mean time covers reading both cached rows, averaging, and taking the maximum. It excludes any extra model request. The ledger's mean and sweep clocks cover eight decisions per pool. Search clocks and rows cover **all** grid executions in the `roots` column.

A fresh sweep requests one initial row and a single batch of all root actions. It recovers the scores already available as q. Search instead requests one row at a time. A 32 visit dispatch search uses at most 33 rows compared with 49 for a fresh sweep. Equal visits need not give equal work. On informed dispatch at 128 visits Q32 used 259,189 rows against R2's 202,697, exceeding the 2% limit. All Q32 comparisons against T16 passed that cost threshold.

Across development, validation, and the two final panels, the grid used 1,111,040 decisions, 90,603,520 visits, 87,683,214 model rows, and 4,031,346 cached visits. It shared 24,637,440 fit samples, 1,415,680 explicit forecast actions, and 14.18 seconds of fit clocks. Search timers summed to 183.15 seconds. Separate sweeps cost 202,240 model rows. Selection and numerical verification were offline.

The two single threaded workers shared two virtual CPUs on [HW8](../../../../measurements/hardware.md) with Ubuntu 24.04 and glibc 2.39. The development and validation command took 21.70 seconds of wall time and 42.48 seconds of CPU time. Both final panels took 87.01 seconds and 171.58 CPU seconds. These clocks include compression, checks, and bundling, excluding transport. An earlier throughput trial of the [original grid](../src/main.rs) used 376,832 decisions on separate seeds and 31.57 seconds of wall time. No trial scores informed selection. Latencies are descriptive.

## Audit and Reproduce

The [source inventory](source.sha256) and [commitments](../../../../measurements/samples.md) (`registration.tsv`) were local. The experiment has no outside timestamp. The worker was built with the prebuilt workspace libraries shared by the two studies. Rebuilding the worker against those libraries between two source checks reproduced the exact executable. The [selection lock](locked.sha256) binds both development panels and the chosen rules. The [transfer record](../../../../measurements/samples.md) (`transfer.tsv`) binds the companion's selection before reading the final panels.

The [registered reader](review.py) verifies the full record inventory and all original summary tables. The separate [diagnostic reader](diagnose.py) checks the external selection file and reproduces [joint status](../../../../measurements/samples.md) (`status.tsv`), [rounding sensitivity](../../../../measurements/samples.md) (`rounded.tsv`), the cases, and the [forecast audit](forecast.py). These scripts were frozen at different times. The supplemental diagnostics leave the registered source and outcomes intact.

Status `same` means the same configuration by construction. Status `constant` means the observed difference was constant for distinct configurations, so the registered mean bound is unavailable. The `upper` field then shows a dash. The other categories are `outside` for missing point thresholds, `point` for engineering candidates without sufficient evidence, `pass` for clearing the bounds, and `better` for improvement. All 16 selections and all twelve joint categories survived setting losses within 1e-9 of zero to zero, rounding selection scores to nine decimals, and removing paired changes within 1e-9. The `distinct` column counts different vectors of 2,048 actions. Uniform dispatch at 32 visits has 31 such vectors among 42 settings. Seven settings, including Q32 and G32, agreed on every action.

Use Python 3.11 or later and Rust 2024 at the registered revision. Restore the [record directory](records.sha256) as `$r`. The two Python test files require no records.

```sh
d=crates/bench/compare/compute/width/controls
other="$d/../defaults/selection.tsv"
python3 -BS "$d/test_controls.py"
python3 -BS "$d/test_diagnose.py"
python3 -BS "$d/review.py" --records "$r"
python3 -BS "$d/diagnose.py" --records "$r" --other "$other"
```

For fresh measurements, run the following from the repository root on Linux. The build extracts the unchanged task definitions before `impl Pool` in the original [task source](../src/tasks.rs). The isolated runner handles only the stripped executable, checksums, queue, and synthetic inputs. Omit `--seeds` for fresh panels. Comparing with the stored companion rule uses its existing selection digest.

```sh
d=crates/bench/compare/compute/width/controls
other="$d/../defaults/selection.tsv"
w=$(mktemp -d)
r="$w/records"
python3 -BS "$d/build.py" --work "$w" --check
python3 -BS "$d/build.py" --work "$w"
python3 -BS "$d/review.py" --work "$w" --records "$r" --register --seeds "$d/seeds.tsv"
python3 -BS "$d/review.py" --work "$w" --records "$r" --bundle tune
(cd "$w" && bash run.sh tune)
cp "$w"/dev-*.gz "$w"/validation-*.gz "$r/"
python3 -BS "$d/review.py" --records "$r" --choose
python3 -BS "$d/review.py" --work "$w" --records "$r" --bundle final
(cd "$w" && bash run.sh final)
cp "$w"/blind-*.gz "$r/"
python3 -BS "$d/diagnose.py" --records "$r" --other "$other" --bind "$(cut -f3 "$d/transfer.tsv")"
python3 -BS "$d/review.py" --records "$r" --out "$w/report"
python3 -BS "$d/diagnose.py" --records "$r" --other "$other" --out "$w/report"
```

The fresh run writes its own timings and checksums. Before resuming after an interruption, check every completed shard with its matching `.sum` file. A shard without a valid checksum stops the runner. Preserve both files separately for investigation and rerun the missing shard with identical inputs before reading its scores. A completed shard with a valid checksum can be reused.
