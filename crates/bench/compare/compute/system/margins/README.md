# When a Batch Changes a Score

**Keep ordinary CPU inference and preserve replay groups when resuming on the same runtime.** Across eight snapshots per run, grouping changed score bits on Arm in 14,805 of 16,128 state reads. All measured greedy choices at those snapshots agreed. Both timed alternatives cost extra time. The [constructed counterexample](../public/README.md) shows how even a small score change can reverse a choice at a near tie.

## Exposure during Training

The [protocol](protocol.md) uses 32 independent seeds, four tasks, and 64 Double DQN updates per run. The first three tasks use the existing [control benchmark](../../../../../burn/bench/q_control/problem.rs) with four transitions per batch. That benchmark shuffles legal pairs and samples outcomes. It does not sample visits from a trained policy. The fourth task always leaves one live successor by design. We report that control separately. All 2,048 training batches per task kept their original membership.

The [worker](probe.rs) compared target labels before each update. It did not record the online action chosen for each successor. Two different choices can produce the same label when the frozen model gives both actions the same value. The label counts cannot tell us how often the online choice changed during training.

| Task | Batches With One Live Row | Seeds Exposed | Changed after Duplication | Changed after Splitting |
|---|---|---|---|---|
| Lake | 71 | 29 | 36 of 71 | 739 of 1,334 |
| Cliff | 0 | 0 | No exposure | 7 of 51 |
| Inventory | 0 | 0 | No exposure | No exposure |
| Control | 2,048 | 32 | 529 of 2,048 | No exposure |

These are **Arm** counts. The x86-64 run had exactly the same exposures and no changed labels. Lake had 19 changes in 41 duplicate comparisons in panel A and 17 in 30 in B. For the control those counts were 210 and 319 of 1,024 respectively. The largest absolute change over both interventions on Arm was about 0.000000238. The counts treat different binary32 words as different even when their values compare equal.

Duplication evaluates the single live row twice and discards its extra label. On Lake only 71 of 2,048 original batches (3.47%) had one live row. Splitting deliberately reads the four original rows as two adjacent pairs, preserving the total number of live inputs. We count a pair as exposed if it has one live row and the other pair has at least one. The 55.4% change rate on Lake applies only to those 1,334 exposed pairs. The largest absolute shift there was about 0.0000000894.

All 32 Lake and Cliff seeds had such a pair. Lake changed 382 of 673 exposed labels in A and 357 of 661 in B. Cliff changed 4 of 25 in A and 3 of 26 in B. No other split label changed. The [label counts](../../../../measurements/samples.md) (`labels.tsv`) include all five batch occupancy counts and raw pair counts. They are dependent observations within seeds. Neither Inventory nor Cliff supplied a denominator for the duplication rate. Inventory also supplied none for the split rate.

## Decisions at Fixed Weights

After updates 8, 16, and every eighth update through 64, we evaluated every live state. We compared a normal single state with the same state twice, the full list of live states, and a single state using explicit reductions. All models saw the same weights within each contrast. The full list and separate ordinary calls have equal total input rows. The first three tasks represent new random histories on familiar problems. The control varies initialization only.

| Task | State Reads | Arm Rows Changed by Duplication | Smallest Arm Top Gap | Largest Arm Score Change |
|---|---|---|---|---|
| Lake | 2,816 | 2,746 | 0.00001290 | 0.000000119 |
| Cliff | 9,472 | 8,697 | 0.00000535 | 0.000000715 |
| Inventory | 3,328 | 3,070 | 0.00012298 | 0.000000238 |
| Control | 512 | 292 | 0.00693801 | 0.000000238 |

Duplication and full evaluation produced identical legal scores throughout the blind panels. Explicit reductions matched the ordinary single row on Arm. On x86-64 the ordinary, duplicate, and full results agreed. Explicit reductions changed 14,779 rows there. Inventory has 256 reads with only one legal action, leaving 15,872 reads per CPU with a measurable gap.

The [gap indicators](metrics.py) answer different questions. The `near` column counts gaps at most eight binary32 epsilons times the maximum of one, the absolute best score, and the absolute runner-up score. This descriptive threshold can miss a reversal if errors are larger. The `vulnerable` column compares each gap with twice the largest absolute score change for that state and contrast. A larger gap rules out a reversal for those observed scores. Both counts were zero. On Cliff the smallest Arm gap was 0.00000535. Even the largest threshold there was 0.00000143, giving a ratio of about 3.74. This bound uses observed errors only.

The [policy table](../../../../measurements/samples.md) (`policies.tsv`) shows each comparison, including both panels separately. The [action change table](../../../../measurements/samples.md) (`changes.tsv`) has a header only. For each task and CPU the primary event was any change across the three comparisons at the eight snapshots of one seeded run. Both processors used the same seeds. The repeated readouts and matching arms add no independent trials. With zero events in 32 runs the simultaneous one-sided 95% upper bound is **14.67% per task and CPU**, using eight comparisons. The family includes both control cells as planned. This bound applies to the full set of snapshots per run. It cannot quantify training errors or the risk conditional on a near tie or a single live successor. The data leave room for changes on new runs. We did not measure policy return or train on the alternative labels.

The [paired CPU comparison](../../../../measurements/samples.md) (`cross.tsv`) checked replay and starting model fingerprints, legal order, and masks. Even though the ordinary greedy actions agreed at the eight snapshots, the training paths diverged. Final online weight fingerprints differed for 23 Lake seeds and 31 control seeds. Loss bits differed at 470 Lake and 1,279 control updates. Neither difference appeared on Cliff or Inventory. The processors train separately. Their differences mix training and inference effects. The fingerprints are diagnostic 64-bit hashes, so matching them cannot establish exact parameter equality.

## How Much Does the Extra Work Cost?

The [timing table](../../../../measurements/samples.md) (`timing.tsv`) gives ratios for one requested state's legal scores. The Arm medians below use 32 seed pairs. The two-sided intervals use ranks 8 and 25 after correction for eight comparisons. The duplication column charges both host rows. The explicit column times a model that was already constructed.

| Task | Ordinary Time in Microseconds | Duplication Ratio and Interval | Explicit Ratio and Interval |
|---|---|---|---|
| Lake | 4.13 | 1.15 [1.14, 1.17] | 2.25 [2.23, 2.27] |
| Cliff | 5.01 | 1.23 [1.22, 1.24] | 2.21 [2.19, 2.22] |
| Inventory | 4.14 | 1.27 [1.25, 1.29] | 2.29 [2.28, 2.32] |
| Control | 3.02 | 1.22 [1.21, 1.24] | 2.30 [2.28, 2.33] |

Both Arm panels spent over 99% of their elapsed time on CPU. Each passed the 90% requirement separately. Ordinary repeat medians were within 0.3% of one. Individual ratios ranged from 0.918 to 1.104. All eight lower limits and both panel medians per comparison exceeded 1.10. Using either ordinary arm alone left every median above 1.15.

Rotating the four arms balanced their positions. It kept the same cyclic predecessor for each measured block, including the transition from warmup. Position medians differed by at most 0.042 within a comparison, but the design cannot separate the effect of the preceding workload. The smaller duplication overhead on Lake deserves particular caution. The intervals assume comparable load across sequential blocks. On the shared x86-64 machine one repeat ratio fell to 0.432. Its timings are descriptive only. These results cover warm calls, independent rows, and these two CPU builds.

Each processor used 8,192 blind updates. Diagnostic reads included 24,784 live successors per network in each grouping plus 4,238 additional rows per network for duplication. Each of the 128 final models used 32 warm and 256 timed calls per arm. The [cost table](../../../../measurements/samples.md) (`costs.tsv`) includes both in the clock column. Across blind Arm runs, fitting took 1.049 seconds, label checks 0.647, score checks 0.400, and explicit reconstruction 0.036. The last reconstruction in each run accounts for 0.0045 seconds of that total. Timing blocks took 0.827 seconds. The two Arm [processes](../../../../measurements/samples.md) (`panels.tsv`) took 3.047 seconds including startup and output. Development and validation added 0.213 seconds. The corresponding x86-64 totals were 7.167 and 1.065 seconds. The shared host spent 0.352 seconds on Lake label checks in development alone. The cost table keeps A and B separate. Add their times for blind totals. Before freezing, two additional x86-64 development checks used 512 updates and about 1.04 seconds combined. They informed the split comparison and did not enter the analysis. No hyperparameters were selected.

## Reproduction

Use the measured checkout from the [source inventory](source.sha256) and the [analysis inventory](analysis.sha256). Run from the repository root. The first command reads no saved observations. The full check needs all eight files from the [record inventory](records.sha256). It reconstructs the tables from the scores, labels, masks, and timings.

```sh
study=crates/bench/compare/compute/system/margins
python3 -BS "$study/test_review.py"
scripts/test/compute margins
python3 -BS "$study/review.py" --records DIR --sources
```

A fresh run on either Linux processor needs the locked Cargo dependencies available offline. It needs no saved observations. Use a new output directory per host. To match the Arm affinity, start the second command on a reserved core. Timings and executable digests will differ on another build. The archive check requires the recorded bytes.

```sh
study=crates/bench/compare/compute/system/margins
python3 -BS "$study/run.py" archives/lab/local-margins
```

We used Rust and Cargo 1.101.0, the default CPU features, and one worker thread. The shared x86-64 processor was [HW4](../../../../measurements/hardware.md). The reserved Arm processor was [HW1](../../../../measurements/hardware.md) with affinity to logical CPU 2. The Arm worker used release libraries built with cargo-zigbuild 0.24.0 and Zig 0.17.1. The compiler remapped paths. We replaced 121 remaining registry prefixes in read-only strings with equal-length neutral text and verified the executable digest before running it. Both builds used the same collection function. Each panel ran in a fresh process. The CPU fraction divides the worker's user and system time by elapsed time including host output.

For an independent check we also decoded each blind score as a rational number, walked the legal lists to find the first maximum, enumerated the exposing masks, and recomputed paired timing ratios from integer nanoseconds. All 16,128 paired choices and the reported exposure counts agreed.
