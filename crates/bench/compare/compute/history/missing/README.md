# Choosing an Average with Missing Actions

**On ordered coordinates the leading mean differed across masking settings.** On ordered coordinates, local or quadratic planning had the highest return in all eight settings with two or three observed actions. With only one observed action, all four neural averaging methods had higher means than all three tables on both tasks and at both budgets. Each of those 48 paired comparisons still had 132 to 404 severe declines among 2,048 fits. Some also missed the mean criterion. All eight intervals against local and quadratic crossed zero on ordered Recovery with one visible action at 336 updates. The masking settings also change the precision of each observed action.

**No selector earned a recommendation over tuned fixed or uniform averaging.** None of the five neural methods cleared the gain and safety criteria against even one table. The experiment supports keeping both neural and empirical controls when coverage is sparse. It does not support changing the default.

## What the Comparison Measures

[Recovery and Throughput](../regions/protocol.md) are familiar three-stage tasks. Both have five anchor coordinates and a gap covering the central half of the context range. Each fit leaves all 16 midpoints and their 96 starts outside training, tuning, and selection. The [protocol](protocol.md) uses new independent seeds.

We vary the number of observable actions at each anchor state from three to one. Even the least observed action has a donor at another anchor for the same stage and condition. With only one visible action, one of three actions per stage and condition has a single donor. Its local completion is constant. Doubling or tripling observations per remaining action holds total transitions fixed. It also changes estimation noise.

In the shuffled condition we permute anchor coordinates and separately permute midpoint coordinates. This changes training and deployment together. It retains the grid, region membership, stages, and conditions. We cannot isolate the effects of shifting the boundaries and reordering the unseen states. Some random permutations preserve much of the order.

The simulator exposes one transition per observed start and update. A missing label contributes exactly zero direct gradient. The target still maximizes over every action including unobserved ones. A hidden prediction can therefore affect future targets. The learner has no access to the physical map. The worker receives neither the map of test states nor the development evaluation seed.

### Controls

**Select** ranks seven averages using the current fit's samples. It fills missing reward and transition entries by linear interpolation, using the nearest value outside the donors' range. **Shared** uses an average over donors for missing entries. Both preserve all observed entries and break return ties in favor of the tuned average. With all actions visible, their scores and decisions must agree bit for bit.

**Fixed** deploys the [development choice](../../../../measurements/samples.md) (`selected.tsv`), **uniform** averages all nine checkpoints, and **final** uses the last checkpoint alone. Each deployed neural method uses one forward pass. **Local** solves the interpolated model, then interpolates its Q values between the two boundaries. **Quadratic** fits all five completed Q values equally. **Pooled** merges transitions across anchors before solving and ignores the coordinate throughout. **Tuned** deploys the development winner among the three tables. Its comparisons are descriptive.

Each task uses 64 [development fits](../../../../measurements/samples.md) (`development.tsv`) with a separate evaluation set of 60,480 balanced anchor samples per base fit, shared by the two families and all conditions. Selection applies only to the seven averages and the three table methods. A separate [validation panel](../../../../measurements/samples.md) (`validation.tsv`) checks coverage, empirical rankings, and selected actions before the first blind run. Only development has the extra labels. No per-fit choice requests them.

## Reading the Comparisons

Each row below represents 2,048 independent paired base fits across two panels. The values are exact policy returns averaged over the 96 unseen starts and then over fits. Bold marks the largest observed mean within a row. That ordering alone has no significance guarantee. The [full matrix](../../../../measurements/samples.md) (`matrix.tsv`) also reports returns from stage zero, optimal-action regret, and hit rates.

The [576 paired comparisons](../../../../measurements/samples.md) (`contrasts.tsv`) use Bonferroni correction with half the 5% family error for two-sided normal intervals and half for 1,152 exact one-sided binomial limits. A useful gain requires a lower mean limit above 0.0005, positive means in both panels, and an upper limit below 1% for losses of at least 0.025. Losses apply the reverse rule. Mean intervals are approximate. At most four severe losses can pass. A risk flag means the mean criteria passed but the corresponding safety limit failed. Practical parity requires the mean interval inside ±0.0005 and safety in both directions. Among other comparisons, an upper limit below 0.0005 rules out a useful gain. Remaining cases stay open.

Both budgets, masks, methods, and presentations are paired within a fit. The correction retains duplicate comparisons when development chose uniform or both selectors coincide. Inference conditions on these development choices. The adjusted [risk limits](../../../../measurements/samples.md) (`contrasts.tsv`) can block a large positive mean when losses vary widely. The [protocol](protocol.md) quantifies that distinction. Differences between rows are descriptive.

### Returns on Ordered Coordinates

| Task | Visible | Updates | Select | Shared | Fixed | Uniform | Final | Local | Quadratic | Pooled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Recovery | 3 | 336 | 0.98111 | 0.98111 | 0.98114 | 0.98094 | 0.97215 | **0.98509** | 0.98414 | 0.97685 |
| Recovery | 3 | 672 | 0.98442 | 0.98442 | 0.98428 | 0.98428 | 0.97403 | **0.98996** | 0.98938 | 0.97799 |
| Recovery | 2 | 336 | 0.97580 | 0.97496 | 0.97465 | 0.97465 | 0.96852 | **0.98348** | 0.98190 | 0.96402 |
| Recovery | 2 | 672 | 0.97889 | 0.97819 | 0.97840 | 0.97840 | 0.97107 | **0.98641** | 0.98487 | 0.96456 |
| Recovery | 1 | 336 | **0.95650** | 0.95645 | 0.95510 | 0.95544 | 0.95307 | 0.95462 | 0.95393 | 0.94543 |
| Recovery | 1 | 672 | **0.95876** | 0.95833 | 0.95824 | 0.95802 | 0.95506 | 0.95436 | 0.95358 | 0.94535 |
| Throughput | 3 | 336 | 0.01701 | 0.01701 | 0.01619 | 0.01619 | 0.00871 | 0.02567 | **0.02722** | 0.00065 |
| Throughput | 3 | 672 | 0.02257 | 0.02257 | 0.02219 | 0.02219 | 0.01391 | 0.02914 | **0.03053** | 0.00425 |
| Throughput | 2 | 336 | 0.01130 | 0.01046 | 0.01003 | 0.01003 | 0.00480 | 0.01835 | **0.02213** | −0.02780 |
| Throughput | 2 | 672 | 0.01590 | 0.01520 | 0.01592 | 0.01571 | 0.00889 | 0.02016 | **0.02483** | −0.02820 |
| Throughput | 1 | 336 | **−0.01027** | −0.01059 | −0.01067 | −0.01127 | −0.01314 | −0.02642 | −0.02206 | −0.04341 |
| Throughput | 1 | 672 | −0.00702 | −0.00730 | **−0.00697** | −0.00751 | −0.00955 | −0.02675 | −0.02183 | −0.04324 |

### Returns on Shuffled Coordinates

| Task | Visible | Updates | Select | Shared | Fixed | Uniform | Final | Local | Quadratic | Pooled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Recovery | 3 | 336 | 0.96615 | 0.96615 | 0.96664 | 0.96664 | 0.95904 | 0.96106 | 0.96046 | **0.97685** |
| Recovery | 3 | 672 | 0.96396 | 0.96396 | 0.96445 | 0.96579 | 0.95569 | 0.96436 | 0.96316 | **0.97799** |
| Recovery | 2 | 336 | 0.95768 | 0.95800 | 0.95582 | 0.95825 | 0.95291 | 0.95254 | 0.95026 | **0.96402** |
| Recovery | 2 | 672 | 0.95623 | 0.95655 | 0.95482 | 0.95751 | 0.95179 | 0.95331 | 0.95058 | **0.96456** |
| Recovery | 1 | 336 | 0.94194 | 0.94212 | 0.94153 | 0.94245 | 0.94039 | 0.94282 | 0.94177 | **0.94543** |
| Recovery | 1 | 672 | 0.94099 | 0.94113 | 0.94137 | 0.94137 | 0.93910 | 0.94273 | 0.94163 | **0.94535** |
| Throughput | 3 | 336 | −0.01780 | −0.01780 | −0.01665 | −0.01651 | −0.02184 | −0.01951 | −0.02280 | **0.00065** |
| Throughput | 3 | 672 | −0.01867 | −0.01867 | −0.01781 | −0.01730 | −0.02158 | −0.01899 | −0.02241 | **0.00425** |
| Throughput | 2 | 336 | −0.02882 | −0.02835 | −0.02869 | **−0.02775** | −0.02982 | −0.03512 | −0.03508 | −0.02780 |
| Throughput | 2 | 672 | −0.02907 | −0.02897 | −0.02927 | **−0.02813** | −0.03048 | −0.03511 | −0.03495 | −0.02820 |
| Throughput | 1 | 336 | −0.03954 | −0.03937 | −0.03932 | **−0.03921** | −0.03991 | −0.04520 | −0.04512 | −0.04341 |
| Throughput | 1 | 672 | −0.03938 | **−0.03928** | −0.03941 | −0.03937 | −0.03967 | −0.04548 | −0.04525 | −0.04324 |

### Ordered Coordinates

At full coverage, select lost to local on both tasks and at both budgets under the full criteria. At 672 updates, select gained 0.01039 over final on Recovery with an adjusted interval of [0.00905, 0.01173]. Throughput gained 0.00866 [0.00739, 0.00992]. Uniform gained 0.01026 [0.00886, 0.01166] over final on Recovery. These were the only distinct useful gains. The two selectors coincide at full coverage, and the fixed Recovery winner was uniform. Those duplicates account for the other three passing comparisons. At 336 updates select had eight severe losses against final on Recovery and twelve on Throughput, failing the safety requirement in both. At 672 on Throughput uniform also missed it by one case. The protocol requires replication at both budgets.

At two visible actions on Throughput with 336 updates, select gained 0.00127 [0.00067, 0.00187] over fixed. Six severe losses put the upper risk limit at 1.135%, above the 1% ceiling. In the other settings, select had only one more positive mean that met the magnitude and panel criteria against fixed. That was shuffled Recovery at two visible actions and 336 updates, with 37 severe losses.

At one visible action the largest gains over strong tables did not require per-fit selection. Consider Throughput with 672 updates.

- Select gained 0.01481 [0.01144, 0.01819] over quadratic. Fixed gained 0.01486 [0.01146, 0.01825] and even final gained 0.01228 [0.00877, 0.01579]. All three failed the safety requirement. The differences between select and fixed averaged −0.000046 [−0.000601, 0.000510].
- Against quadratic, select won 1,359 pairs and lost 689. It lost severely 312 times. Quadratic lost severely 841 times in the reverse direction. The upper risk limits were 18.70% and 45.57% respectively. The [worst decline](../../../../measurements/samples.md) (`cases.tsv`) was 0.10648 on panel B, fit 289. Select chose the last three checkpoints.
- At 67.02% of observed anchor starts, every optimal action was missing. Select hit an optimum at 64.44% of those starts, fixed at 64.93%, and quadratic at 48.01%. Inside the unseen region the corresponding hit rates were 49.86%, 49.93%, and 43.81%. The conditional anchor rates pool eligible starts. They describe a different decision problem from the 96-start primary outcome.
- The [ranking diagnostics](../../../../measurements/samples.md) (`ranking.tsv`) measure the winning estimate minus the actual return at the observed anchors. At this budget, select overestimated full coverage performance by 0.00394. At one visible action, select underestimated performance by 0.02389, and shared by 0.03990. With the coordinates shuffled, select overestimated performance by 0.09958 in that sparse case. Task matters too. On ordered Recovery with one visible action and 672 updates, select overestimated performance by 0.00352.

### Shuffled Coordinates

Pooled gave the highest mean in eight of twelve shuffled settings. It ignores position and gave the same mean in both presentations at each coverage and budget. Uniform had the largest mean in three shuffled Throughput settings and shared in one. With two actions visible the uniform advantages over pooled were just 0.00004 and 0.00008. Both adjusted intervals crossed zero. [Development](../../../../measurements/samples.md) (`development.tsv`) chose local or quadratic for every setting. Evaluating on the training anchors favors methods that can exploit those particular coordinates, even if the coordinates transfer poorly. Relying only on the tuned table would miss the value of pooling here.

The largest decline of select was 0.16056 against pooled on Recovery, panel A, fit 783, at 336 updates and one visible action. Select used the last two checkpoints. The worst decline across all comparisons was 0.16238 when final faced pooled on the same fit. The reverse tail matters too. Inspect both directions in the [case summary](../../../../measurements/samples.md) (`cases.tsv`).

### Limits

There were three distinct useful gains, 27 distinct useful losses, and one empirical parity result. The latter compared select with fixed on ordered Throughput with two visible actions at 672 updates. Counting all registered comparisons gives six useful gains, 41 useful losses, nine practical ties, and 328 risk flags. Eight of those ties compared the two identical selectors at full coverage. Another 47 comparisons ruled out a useful gain and 145 remained open. Risk flags include 243 positive means, 83 negative means, and two cases inside the parity margin. The safety test can be demanding for high variance pairs. We keep the preregistered threshold.

These findings concern two smooth laws and these particular masks. They cannot establish that masking alone helped the network, or that averaging alone produced a higher gap return. No training sample identifies a change confined to the missing region.

## What It Cost

The [four panels](../../../../measurements/samples.md) (`panels.tsv`) contain 4,352 base fits and 26,112 training jobs. Each job made 672 updates, with the first 336 also serving the shorter budget. The 17,547,264 updates used 526,417,920 training transitions. The counter design deliberately reused draws across conditions. For each physical state the three action streams contributed 672, 336, and 224 distinct draws, giving 160,849,920 distinct training draws. Development added 7,741,440 separate evaluation observations.

Each neural comparison shares seven running averages, the final model, and the same 210 candidate predictions per budget. Each selector makes 210 policy backups using either completion. The two blind panels also used 37,748,736 neural and 14,155,776 table decisions to score all eleven policies in the gap. The selectors, fixed rule, and tuned table share development. Final, uniform, and each individual table need no tuning.

The [standalone estimates](../../../../measurements/samples.md) (`costs.tsv`) include sampling, fitting or planning, and selection when needed. They exclude the separate 3,870,720 labels per task for development. The table shows the mean of the twelve condition means per budget. The last column spans condition means across both budgets. Each deployment timing averages 96 decisions. Neural timings include tie checks.

| Method | Fit Bytes | Deployed Bytes | Milliseconds at 336 | Milliseconds at 672 | Nanoseconds per State |
|---|---:|---:|---:|---:|---:|
| Select | 24,082 | 1,816 | 3.207 | 6.333 | 85 to 98 |
| Shared | 24,370 | 1,816 | 3.207 | 6.332 | 85 to 95 |
| Fixed | 9,800 | 1,816 | 3.090 | 6.140 | 85 to 100 |
| Uniform | 9,800 | 1,816 | 3.090 | 6.138 | 86 to 103 |
| Final | 7,984 | 1,816 | 3.087 | 6.136 | 85 to 95 |
| Local | 3,840 | 288 | 0.367 | 0.728 | 6 to 7 |
| Quadratic | 4,272 | 432 | 0.368 | 0.728 | 6 to 9 |
| Pooled | 2,112 | 144 | 0.366 | 0.727 | 4 to 5 |

Fit bytes count numeric arrays for one method and budget. They include Adam moments and the target cache for neural fits, plus averages, empirical tables, and planning or ranking arrays as needed. They exclude allocator overhead, transient gradients, activations, instrumentation, and stored witnesses. Deployment inside the gap needs only two adjacent rows of six states for local interpolation. The paired worker retains all five for evaluation at the anchors.

Two workers used the shared machine [HW4](../../../../measurements/hardware.md) on Linux with Rust 1.101.0 and Python 3.15.3. Development and validation took 3.64 and 2.95 seconds. Checking development counts, scoring independent labels, and freezing the choices added 2.78 seconds. Replaying validation before the first blind panel took 2.06 seconds. Panels A and B took 52.50 and 56.84 seconds. Total collection including compilation and setup took 127.27 seconds.

The controller recorded worker invocation and completion order. Workers rotate gap timing order across fits. Select always precedes shared, which could affect cache behavior. Component clocks include contention and timer overhead and exclude serialization. Long-budget sampling and training clocks include the first half. They are dependent measurements.

The first complete review and offline scoring took 170.78 seconds. The two parallel checks of regenerated records and the backup each took about 147 seconds. Retraining from the isolated source inventory on Python 3.11.18 took 142.00 seconds. The four numerical payloads matched all 139,408,128 uncompressed bytes collected under Python 3.15.3. An additional arithmetic check inverted the binomial limits with decimal probabilities and verified all 1,152 reported bounds.

## Reproduce

Use Python 3.11 or newer and Rust 1.91 or newer. The ordinary checks require no archive or network.

```sh
study=crates/bench/compare/compute/history/missing
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/missing.XXXXXXXX")
(cd "$study/.." && sha256sum --quiet -c missing/source.sha256)
(cd "$study" && sha256sum --quiet -c commitment.sha256)
python3 -BS "$study/test_missing.py"
rustc --edition 2024 --test "$study/worker.rs" -o "$work/tests"
"$work/tests"
```

For the [full review](check.py), set `records` to the directory holding exactly the [six archived files](records.sha256). Missing, extra, or changed inputs fail review. No earlier measurement archive is needed.

```sh
python3 -BS "$study/check.py" --records "$records"
```

The [replay](masked.py) reconstructs each permutation and mask in Python. An [independent Rust counter](count.rs) regenerates every sampled outcome count. Python checks the first base fit of each task and panel directly and can count every sample when Rust is unavailable. Review repeats both completions, every table decision, and both rankings. It checks gap returns by forward propagation and backward induction. For the first fit of each task, panel, mask, and presentation, it reconstructs neural actions from weights and checks the polynomial forecasts against integer determinants. Other fits retain actions and tie counts.

Regenerate from the frozen sources in an empty folder. The second command compares every uncompressed [numerical payload](../../../../measurements/samples.md) (`payload.tsv`) and numerical summary. Timings, process order, and compression may change.

```sh
python3 -BS "$study/run.py" --records "$work/records"
python3 -BS "$study/check.py" --records "$work/records" --retrained
```
