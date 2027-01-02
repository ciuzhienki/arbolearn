# Can Support Guide Neural and Empirical Policy Blending?

**Retain the existing choices, including empirical planning.** Learning a split on coordinate reliability reduced large shortfalls against the tuned fixed mixture in one of 20 settings after the safety check. In that setting simple coverage used the same candidate on every fit. Coverage recorded 322 large shortfalls, adaptive recorded 367, and the tuned quadratic table had only 131. No conditional rule earned a recommendation on the four transfer comparisons. All four adaptive development choices used reliability. On ordered Throughput with two visible actions, the quadratic table outperformed both fixed and adaptive mixtures on mean and shortfall criteria at both budgets, although the table incurred 30 severe declines against fixed at 336 updates and 28 at 672.

**Mean return and protection diverged.** In shuffled Recovery with two observed actions at 672 updates, adaptive blending cut the large shortfall count from 1,687 to 1,427. Direct pooling had just 1,354 shortfalls. Adaptive still lost at least 0.025 to the fixed blend on 51 fits, with a worst loss of 0.097. This is a reason to retain individual decline checks alongside average and threshold outcomes.

## What the Gate Can See

The [missing actions experiment](../missing/README.md) found a reversal. With a single action observed per training state, neural averages often helped on ordered coordinates. Pooling was stronger on many shuffled cases. A learner does not get a flag telling it which kind of data it has.

Each [fit](worker.rs) receives one or two action labels per training state across 30 states, with 336 or 672 draws per state in total. Each action at each stage and condition has at least one donor somewhere. A single donor gives constant completion. The tasks, the five training coordinates, and the empty central interval are familiar. Both budgets and all coordinate settings share a training prefix, initialization, and underlying physical draws. The full action set remains legal in training targets and deployment.

The [development procedure](gate.py) selects one fixed policy among 157 for each task and budget. The candidates combine seven neural averages and three empirical planners in eighths, including pure endpoints. Separate neural and table controls optimize their own families on exactly the same fits. The direct pooled control ignores location, has no development step, and remains a competitor even when the table family picks another planner. The best interior mixture is descriptive.

**Coverage** chooses one fixed policy below or at 1.5 observed actions per state and another above. **Adaptive** cross-validates a single split on coverage or a [reliability statistic](mix.rs) against no split. Reliability measures how strongly differences in observed rewards and successor frequencies track displayed distance. Few shared actions make this statistic noisy. The reward correlation has 12 pairs with one action and 72 with two. The successor correlation has 8 and 48. These pairs share anchors.

Two disjoint development panels each used 64 base fits per task. Each saw the four corners of the support and distortion design. A base fit contributed four presentations, evaluated using one common set of 24,192 independent observations at 1/16 and 15/16. The [candidate scores](../../../../measurements/samples.md) (`development.tsv`) maximize empirical return. The [split scores](../../../../measurements/samples.md) (`splits.tsv`) use both directions of training on one panel and predicting on the other. Refit on the combined panels. Freeze the [controls](../../../../measurements/samples.md) (`selected.tsv`), then use 32 new base fits per task to [check the procedure](../../../../measurements/samples.md) (`validation.tsv`) on the same exterior probes. Validation cannot alter a choice.

Only the two blind panels query the 16 interior midpoints. The query assignment and evaluation samples stay outside the worker. Each panel has 1,024 new fits per task. Transfer gives each fit an independent uniform probability of adding the second action and an independent uniform distortion level. Realized action counts and permutations are discrete. The distortion affects both anchors and queries. Physical coordinate and a uniform random key determine the order independently for the two grids. This tests a shift in coverage and coordinate quality on two known tasks.

## Reading the Estimates

The [protocol](protocol.md) pairs policies within each base fit. It averages discounted returns over 96 interior starts before testing. A large shortfall means falling at least 0.025 below the exact optimum. A severe decline means losing at least 0.025 to the named alternative. A method can reduce shortfalls on average while causing frequent severe declines on different fits.

The [180 contrasts](../../../../measurements/samples.md) (`contrasts.tsv`) use positive signs for higher return and fewer shortfalls. The family error budget allocates 2% to approximate paired normal intervals, 1.5% to exact directional McNemar tests, and 1.5% to exact directional upper limits on severe declines. The mean gate requires a lower bound above 0.0005 and positive changes in both panels. The shortfall gate requires a reduction of at least one percentage point, favorable changes in both panels, a corrected tail below 0.015/360, and a mean lower bound above −0.0005. A suffix of `_risk` means the severe decline limit blocks a gain. At most four declines in 2,048 can pass. Reverse labels apply the same tests in the opposite direction.

Inference conditions on the development panels. It does not capture variation from choosing the entire procedure again. The tests retain repeated controls and correlated budgets in the correction. An exact tie between two presentations of the same rule says nothing about superiority. The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) also gives first-stage return, mean regret against optimal continuation, best-action hit rate, average neural weight, selected candidate counts, and counts within 0.001 of the shortfall cutoff.

## Which Rule Transferred?

All four cross-validation choices split on estimated coordinate reliability. This permits a blind comparison against simple coverage. On ordered Throughput at 672 updates with two visible actions the two rules and fixed chose the same policy on every fit. The table winner was always quadratic. Every fixed winner was an interior blend, so its descriptive interior control repeats it. In the table, each entry names the neural average, planner, and fraction assigned to the neural Q. An exponential average uses the stated incoming weight. A tail average uses the stated number of final checkpoints.

| Task | Updates | Fixed Mixture | Reliability Cut | At or Below Cut | Above Cut |
| --- | ---: | --- | ---: | --- | --- |
| Recovery | 336 | Exponential 0.25, quadratic, 3/8 | 0.4441 | Tail 7, pooled, 4/8 | Exponential 0.25, quadratic, 2/8 |
| Recovery | 672 | Tail 5, quadratic, 3/8 | 0.4590 | Tail 5, pooled, 3/8 | Tail 7, quadratic, 2/8 |
| Throughput | 336 | Exponential 0.50, quadratic, 6/8 | 0.4787 | Tail 5, quadratic, 5/8 | Exponential 0.25, quadratic, 6/8 |
| Throughput | 672 | Tail 7, quadratic, 6/8 | −0.0490 | Tail 3, pooled, 1/8 | Tail 7, quadratic, 6/8 |

The split choices depend on the development sample. For every selected feature both leaf policies differed between fits on D1 and D2. For example, Throughput at 336 updates switched from candidates 128 and 57 to 126 and 43. Its cross-validation improvement over no split was only 0.00074. When evaluating on D2 it even trailed no split by 0.00014.

A lower reliability score triggered pooling in three of four settings. At 336 updates on Throughput the split only changed the average and weight. Coverage and reliability can both vary with the number of usable pairs. This contrast compares complete procedures, including which planners each one selected.

### Continuous Transfer

The table compares adaptive against fixed on the previously unused joint distribution of support and distortion. Changes in shortfall rate are in percentage points. The last two columns count severe losses of the first and second methods respectively. Each row has 2,048 paired fits.

| Task | Updates | Return Change | Adjusted Interval | Fewer Shortfalls | Severe | Reverse |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Recovery | 336 | +0.001449 | +0.000327 to +0.002570 | +0.83 | 46 | 99 |
| Recovery | 672 | +0.002339 | +0.001155 to +0.003522 | +1.86 | 43 | 131 |
| Throughput | 336 | +0.000016 | −0.000660 to +0.000692 | +0.63 | 25 | 14 |
| Throughput | 672 | +0.000332 | −0.000765 to +0.001429 | −0.39 | 54 | 69 |

Only Recovery at 672 updates met the mean criterion before safety. Its adjusted severe decline upper limit was 3.64%. It avoided 145 shortfalls and introduced 107. The one-sided paired probability was 0.00979, above the corrected threshold of about 0.0000417. No setting passed the shortfall criterion against fixed or coverage. At 336 updates on Throughput the sign of the mean changed across panels. At 336 updates on Recovery, adaptive increased shortfalls by 0.49 percentage points on panel A and reduced them by 2.15 points on B.

Coverage reduced shortfalls against fixed by 0.29 and 0.44 percentage points in Recovery. Throughput showed a reduction of 1.03 points at 336 and an increase of 2.05 at 672. That last increase met the reverse shortfall test, but fixed incurred 23 severe declines against coverage. A safety failure for one direction does not establish the alternative.

Adaptive also had higher mean return than each pure control in every transfer setting. Severe losses ranged from 38 to 228 per comparison. On Recovery it reduced shortfalls by 7.32 to 13.28 percentage points against the pure methods, with none of these reductions clearing safety.

The worst transfer [case](../../../../measurements/samples.md) (`cases.tsv`) against fixed occurred in Throughput at 672 updates, panel A, zero-based fit 630. The low branch selected candidate 108 and lost 0.09509 to candidate 148. The high branch used the same policy as fixed on 1,718 fits. Only 330 fits switched candidates, yet 54 of those suffered severe declines. This descriptive conditional rate was 16.36%, compared with 2.64% over all 2,048 fits. The full sample is the registered risk denominator. The other three transfer comparisons against fixed switched candidates on every fit. Different candidates can still produce identical actions.

### Known Coverage and Distortion Levels

The only safe reduction in shortfalls for either conditional policy against fixed was in ordered Throughput with two visible actions and 336 updates.

| Policy | Return | Shortfalls | Severe Declines against Fixed | Reduction against Fixed |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 0.01661 | 486 | 0 | 0 |
| Adaptive | 0.01877 | 367 | 2 | 5.81 points |
| Coverage | 0.01941 | 322 | 1 | 8.01 points |
| Quadratic | 0.02232 | 131 | 30 | 17.33 points |

Adaptive gained 0.002161 over fixed with an interval from 0.001676 to 0.002647. Coverage gained 0.002801 with an interval from 0.002303 to 0.003299. Here coverage always used candidate 126. Its advantage in this setting cannot be attributed to switching among fits. Reliability switched away from it in 550 fits. Coverage avoided 53 shortfalls relative to adaptive and introduced eight. Neither caused a severe decline against the other. Quadratic surpassed adaptive by 0.003541 and fixed by 0.005702, clearing the mean and shortfall criteria against both. Its 33 and 30 severe declines respectively exceeded the limit. At 672 updates, quadratic had 68 shortfalls against 276 for either mixture. It still had 28 severe declines. The formal family compared coverage to fixed and adaptive. Comparisons of coverage to the pure controls are descriptive. These tests therefore cannot support replacing a pure method with coverage.

Ordered Recovery with one observed action went the other way. Adaptive increased shortfall rates against fixed by 4.69 and 4.10 percentage points, with 67 and 60 severe declines. The reverse comparison also failed the severe decline limit. Shuffling two-action Recovery favored adaptive on both mean and shortfalls before safety. At 672 updates the gain was 0.009430 with an interval from 0.007750 to 0.011111. The paired shortfall reduction was 12.70 percentage points. The largest loss was on panel B, fit 593. Candidates 131 and 124 both used the last five checkpoints with neural weight 3/8. They differed in the use of pooled or quadratic Q.

Direct pooling is essential to interpret the apparent wins on shuffled two-action Recovery. Adaptive used a blend with pooled Q in 1,929 and 1,928 fits at the two budgets. Against direct pooling, it had 5.32 and 3.56 percentage points more shortfalls. At 672 updates the return change was +0.000747 with an interval from −0.000560 to +0.002055. At 336 the shortfall test favored pooling with a one-sided probability of 5.50 × 10⁻⁷. Pooling still failed the mean and decline requirements. These results leave open whether the gains against fixed mostly reflect changing the planner.

Fixed mixtures passed both gain and safety criteria against the tuned neural control in all four ordered two-action settings. None did so against the tuned table in any setting. These results support testing the simple controls separately. Their relative strengths depend on location quality and action coverage.

## What the Split Misses

Training and query order need separate checks. The `quartile` field in the routing table identifies fixed distortion bands of width 0.25, starting at zero. Realized band sizes can differ. In transfer, the [mean Spearman rank correlations](../../../../measurements/samples.md) (`routing.tsv`) between displayed and physical order were 0.678 for anchors and 0.479 for queries on Recovery. On Throughput they were 0.674 and 0.491. Even in the same middle-high distortion band from 0.5 through just below 0.75, Recovery averaged 0.623 and 0.279 respectively. The corresponding Throughput values were 0.603 and 0.281. A learner can observe similarity on the outside while the interior has lost much of its order.

The calibration points are at most 1/16 from a training anchor. The nearest anchor to the inner midpoints can be nearly 1/4 away. With two exterior points, even full distortion leaves their order unchanged half the time. The probes miss an interior action boundary on Throughput. These data cannot distinguish an inadequate statistic from poor transfer of the easier calibration task. They also cannot establish how well another method could handle an entirely unseen interval.

On the 16 exterior validation settings, adaptive beat fixed in six means, trailed in eight, and tied in two. A post hoc check compared the sign of the adaptive return change against fixed on the exterior validation probes and the blind interior. Of 16 settings with matching support and distortion, ten reversed sign, four agreed with nonzero changes, and two had at least one tie. This observation mixes calibration distance, noisy labels, and sampling error from only 32 validation fits per task. The settings share draws.

The development objective maximizes mean return. It does not penalize rare declines directly. The 0.025 cutoff is absolute. The optimal mean returns are 0.99976 in Recovery and 0.03573 in Throughput. Comparing percentages relative to a near-zero return would be sensitive to the choice of reward origin. Use the action regret in the matrix as a separate check. In shuffled Throughput with one visible action, 1,945 of 2,048 adaptive fits had shortfalls at each budget, leaving little room to detect further deterioration. Adaptive had between 18 and 162 fits within 0.001 of that cutoff per setting. A next test could reserve several disjoint exterior gaps of different lengths and tune on a bound for paired declines as well as return. Charge every additional observation and preserve a fresh interior test.

## Cost

The following estimates average fit times over the ten task and setting pairs at each budget. The development labels alone cost 153.6 times the transition budget of a 672-update fit for any tuned method. The last column spans all twenty means in nanoseconds per interior start on batches of 96. Treat small timing differences as noise.

| Method | Development Labels per Task | Numeric Fit Bytes | Milliseconds at 336 | Milliseconds at 672 | Nanoseconds per Start |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive | 3,096,576 | 15,888 | 4.613 | 9.114 | 126 to 140 |
| Fixed | 3,096,576 | 14,072 | 4.602 | 9.109 | 128 to 171 |
| Coverage | 3,096,576 | 14,072 to 15,888 | 4.603 | 9.115 | 117 to 171 |
| Neural | 3,096,576 | 9,800 | 4.471 | 8.862 | 117 to 137 |
| Table | 3,096,576 | 4,272 | 0.521 | 1.030 | 11 to 12 |
| Pooled | 0 | 2,112 | 0.518 | 1.027 | 8 to 9 |

Adaptive and fixed used one neural and one table prediction per start. The pure methods need just their own prediction. Coverage in Throughput at 672 updates used only a neural prediction on the lower branch. The extra reliability calculation took 1.57 to 3.78 microseconds per fit, compared with 0.15 to 0.17 for coverage. The conditional rules rarely save prediction work in this setup.

The [panel ledger](../../../../measurements/samples.md) (`panels.tsv`) counts 21,760 paired worker jobs. They generated 438,681,600 training transitions from 133,539,840 distinct draws. Both development panels together used 6,193,152 additional exterior transitions. Validation added 1,548,288. Direct pooling needs no development or validation labels. A standalone tuned table can omit neural training. Its `dev_fits` column counts zero neural fits even though its `dev_draws` column includes the observations needed for planning. For a mixed method, each task uses 512 development fits and 3,096,576 exterior observations. The two budgets share fit prefixes and all development labels. The `dev_` columns in the [cost ledger](../../../../measurements/samples.md) (`costs.tsv`) describe a standalone tune for one task and budget. Never add those columns across repeated settings or to the panel totals.

Each job trains through both budgets and maintains all seven averages per budget for comparison. It plans all three tables, rotates prediction and decision timing order, and shares model predictions between candidates. Timers exclude serialization. The longer budget includes earlier sampling and training. The learned rule can require two averages during training, then a single retained average after routing. Standalone estimates charge both possible averages and the larger planning workspace. They assume planning after routing and weight mean planning times by observed choices. They charge conditional methods the full time to route all seven recorded methods. Timed inference includes prediction, mixing, and action selection. Fit time includes sampling, training, aggregation, maintaining averages, planning, routing, and features as needed.

Numeric storage includes optimizer moments, target values, the prediction cache, retained averages, empirical counts, and planning arrays as needed. It excludes temporary gradients, allocator overhead, scalar policy identifiers, and audit records. Deployment stores the chosen neural model and planner. Direct pooling stores 18 Q values. Quadratic prediction stores 54 coefficients. Local prediction inside the gap uses the 36 Q values at the two adjacent anchors.

Two workers used the shared machine [HW4](../../../../measurements/hardware.md) on Linux with Rust 1.101.0 and Python 3.15.3. Collection took 164.53 seconds, including compilation. D1 and D2 ran for 3.37 and 3.37 seconds. Computing independent probe labels, checking the training observations, scoring, and locking the choices took 11.05 seconds, including 0.29 seconds for split fitting and summarizing the candidate scores. Validation took 1.42 seconds plus 1.79 seconds for replay and scoring. The blind panels took 71.79 and 67.28 seconds. Wall times include shared host contention. The component times inside control fitting and validation overlap their totals.

The first full review took 122.88 seconds. A separate binary pass checked all 1,294,740 repeated training entries with the same physical state, action, and sample count. Their observed rewards and outcomes matched exactly. An additional forward calculation of all 157 exterior policy scores reconstructed the same thresholds, leaves, and fixed winners for every task and budget.

An independent decimal calculation verified all 360 directional probabilities and 360 decline limits. It summed the paired binomial tails from integer coefficients and checked the coverage bounds by direct binomial summation on both sides of each rounded limit. All 180 paired mean identities and forward and reverse decisions matched.

Both the separate backup and the independently regenerated records passed full replay. Their reviews took 290 to 294 seconds while running concurrently. A clean source copy under Python 3.11.18 reproduced all 206,735,216 uncompressed panel bytes, probe counts, and selected policies exactly. The second collection took 330.93 seconds under changing host load. Panel B alone ranged from 67.28 to 213.61 seconds across collections. Do not infer speed differences between Python versions from these runs.

## Reproduce

Use Python 3.11 or newer and Rust 1.91 or newer from the repository root. Ordinary checks use no archive or network.

```sh
study=crates/bench/compare/compute/history/blend
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/blend.XXXXXXXX")
(cd "$study/.." && sha256sum --quiet -c blend/source.sha256)
(cd "$study" && sha256sum --quiet -c commitment.sha256)
python3 -BS "$study/test_blend.py"
rustc --edition 2024 --test "$study/worker.rs" -o "$work/tests"
"$work/tests"
```

To [review](check.py) the archive, set `records` to the directory holding exactly the [eight input files](records.sha256). Missing, extra, or changed inputs fail review. No earlier measurement archive is needed.

```sh
python3 -BS "$study/check.py" --records "$records"
```

The [replay](blend.py) reconstructs masks, coordinate assignments, empirical planners, scores, and actions independently of the training worker. A separate [counter](count.rs) regenerates outcomes from the indexed draws. Python checks the first base fit of each task and panel directly and can count every outcome when Rust is unavailable. The first fit in each setting also preserves the nine checkpoints for each budget. Review reconstructs the seven averages and compares their single-precision predictions to the recorded scores. Other blind fits retain the neural scores used for decisions. Review repeats both development folds, the refit, validation, and each blind return by forward propagation and backward induction.

Use the [collector](fit.py) to regenerate the experiment directly from source. The second command compares every uncompressed [numerical payload](../../../../measurements/samples.md) (`payload.tsv`), selected control, and numerical result. Compression, worker order, and timings can differ.

```sh
python3 -BS "$study/fit.py" --records "$work/records"
python3 -BS "$study/check.py" --records "$work/records" --retrained
```
