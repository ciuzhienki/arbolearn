# Wider Output Heads on the A16

**A short upload and a Burn transaction cut median latency by 37% for one row of 1,024 scores, but added 1.3% for a full batch of 64 rows.** Both estimates compare paired process medians with the padded baseline. The same change made little difference on the residual network and increased full-batch P95 there. Keep full requests as a separate control when evaluating the short path.

## Scope

The [reproduction script](../../../../../../crates/bench/compare/cubecl/prediction-prefix/README.md#wider-output-heads) stages a clean production tree for this follow-up to the [small-output comparison](../README.md). A frozen Burn model serves all three paths within each process. The baseline keeps the existing `Captured::score` method and pads the last batch with copies of live input rows. Both candidates upload only the live prefix of a short batch. One retains ordinary Burn materialization and the other uses one public Burn transaction. Every replay still computes and downloads a full matrix. A request one row over capacity triggers two replays.

| Panel | Network | Capacity | Requested Rows |
| --- | --- | ---: | --- |
| Odd | MLP, 37 inputs, width 73, 129 outputs | 17 | 1, 16, 17, 18 |
| Wide | MLP, 128 inputs, width 128, 1,024 outputs | 64 | 1, 64, 65 |
| Board | Two residual blocks of width 16 on an 8 × 8 × 3 input with 65 policy and 2 value outputs | 16 | 1, 16, 17 |

The inputs are synthetic. The board panel measures inference on a game-shaped tensor. It does not evaluate playing strength. Each network opts into short writes only when output rows are independent. A private matrix holds initialized inputs for all rows, including the tail. A shorter write must preserve the original storage extent, shape checks, CUDA stream, and write status. The candidate discards unused outputs before validating the requested scores. Regression tests cover a model with cross-row dependencies, an overflowing stale row, wrong shapes, failed writes, and a stream change.

## Sampling and Comparison

Twelve new processes each measure every request size in all six orders of the three paths. Within the triplets each path occupies each position twice and each ordered pair of different paths occurs twice in adjacent positions. Before every block the worker warms up for at least 30 ms and at least three calls. Each block then cycles through seven input patterns 29 times. The worker checks every output against the padded reference after each timed request. The clock runs from the owned feature vector to synchronized host scores.

[Block values](../../../../../../crates/bench/measurements/index.md#burn-a16-prediction-prefix) give each process one median and one nearest-rank P95 from six blocks of 203 calls per path and shape. Lower [paired ratios](../../../../../../crates/bench/measurements/samples.md) (`paired.csv`) favor the numerator. The study uses a separate family of 60 tests with one-sided Holm correction for slowdowns and two-sided 95% Bonferroni sign intervals. With twelve pairs the family intervals span the observed extremes. [Pooled values](../../../../../../crates/bench/measurements/samples.md) (`pooled.csv`) aggregate calls across all processes, with throughput based on live rows.

## Results

All nine prediction and snapshot tests passed before measurement. So did the board smoke test and every score comparison during the 438,480 timed calls. [Clock samples](../../../../../../crates/bench/measurements/index.md#burn-a16-prediction-prefix) recorded 1,755 MHz in all 2,160 blocks. One block missed the 10 ms coverage requirement. The sixth dense round for 64 wide rows in process 5 had a 10.323 ms gap. The tables retain this process. Omitting it for that case moved the six ratios by at most 0.0059.

Each cell gives median and P95 ratios, in that order. Dense pads the input. Write shortens uploads and keeps the ordinary read. Transaction shortens uploads and uses Burn's public eager read. All three download the same number of bytes.

| Model | Rows | Write / Dense | Transaction / Write | Transaction / Dense |
| --- | ---: | ---: | ---: | ---: |
| Odd | 1 | 0.966 / 0.960 | 0.855 / 0.866 | 0.825 / 0.844 |
| Odd | 16 | 1.015 / 1.038 | 0.854 / 0.850 | 0.867 / 0.888 |
| Odd | 17 | 1.008 / 1.017 | 0.851 / 0.866 | 0.856 / 0.871 |
| Odd | 18 | 0.985 / 0.985 | 0.852 / 0.870 | 0.842 / 0.841 |
| Wide | 1 | 0.646 / 0.667 | 0.979 / 0.979 | 0.633 / 0.648 |
| Wide | 64 | 1.063 / 1.069 | 0.953 / 0.948 | 1.013 / 1.012 |
| Wide | 65 | 0.857 / 0.864 | 0.968 / 0.964 | 0.830 / 0.832 |
| Board | 1 | 0.975 / 0.971 | 1.012 / 0.998 | 0.986 / 0.971 |
| Board | 16 | 1.001 / 1.003 | 1.012 / 1.004 | 1.014 / 1.011 |
| Board | 17 | 0.989 / 0.981 | 1.011 / 1.010 | 0.998 / 0.990 |

Four slowdowns survived the family correction. All twelve pairs were slower in each, with adjusted p = 0.01465. Write lost on both metrics for 64 wide rows. Transaction lost on the median for 64 wide rows and on P95 for 16 board rows. The 16-row odd median for transaction had an interval of 0.856 to 1.132 against dense, despite the low central estimate.

The full 64-row case has no suffix to discard. It uses identical transfer sizes and GPU work across paths, but the candidate reaches the full prediction through a different host entry point. At one wide row, the short path checks 1,024 scores for finiteness while dense checks 65,536. That difference and the saved host padding are part of the measured speedup. The experiment cannot assign the gain to the upload alone. Verify the complete host path before changing the default.

## Transfer Costs

Each [trace](../../../../../../crates/bench/measurements/samples.md) (`traces.csv`) covers seven requests at every size for its model after capture and preparation. The [queue table](../../../../../../crates/bench/measurements/samples.md) (`queue.csv`) follows the [same correlation rules](../README.md#when-the-host-check-overlaps-gpu-work) as the smaller heads. The timed blocks run separately without Nsight.

The table sums physical bytes across each profiled range. The last column divides `tail_dtoh_ns` by `tail_replays` in the transaction trace and converts to microseconds. It measures the whole download on a partial replay, including the required rows.

| Panel | Dense Upload Bytes | Short Upload Bytes | Download Bytes | Unused Download Bytes | Partial Replays | Mean Download in Microseconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Odd | 88,060 | 53,872 | 307,020 | 119,196 | 21 of 35 | 1.83 |
| Wide | 917,504 | 465,920 | 7,340,032 | 3,612,672 | 14 of 28 | 40.18 |
| Board | 344,064 | 182,784 | 120,064 | 56,280 | 14 of 28 | 1.31 |

At one wide row the caller needs 4,096 of 262,144 bytes per replay. A shorter download merits a separate experiment there. Its net gain would depend on row stride, alignment, the cost of forming a view, and whether slicing launches another kernel. The [next experiment](../window/README.md) measures that change directly.

Each replay used one stream and one graph, with three kernel calls on either MLP and 30 on the board model. Switching from write to transaction reduced the median submission gap on the odd panel from 18.60 to 11.68 µs. All 35 downloads still entered the queue after the graph finished. On the board panel, all 28 downloads in both paths entered before graph completion. The submission gap fell from 18.95 to 12.53 µs while the median event wait rose from 83.85 to 89.71 µs.

All three odd traces contain 36 event waits for 35 replays. After the 23rd upload, the submitting thread waited on a separate event before launching the graph. Its event synchronization ID had no matching recording in the trace. The queue table reports this wait separately in `prelaunch_wait_ns`, totaling 5,793 nanoseconds for dense, 6,185 for write, and 5,226 for transaction. The read statistics retain exactly one correlated download and wait per replay. The trace table counts every wait.
