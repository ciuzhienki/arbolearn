# Packing Changing Inputs for CUDA Replay

On one A16, grouping features and targets by field reduced median latency in all 36 pairs at width eight. The improvement was largest with one row per update. The [launch audit](../../profiling/columns/README.md) confirmed that each replay needed two direct refresh kernels instead of four. Graph sizes stayed the same. Some classification kernels also changed, so this comparison measures the layout as a whole.

The tradeoff matters for short jobs. Packing added a median 49.76 ms to the first request on classification and saved about 0.11 ms per subsequent fit. The same layout added a median 46.21 ms on soft labels and saved about 0.31 ms per fit. The setup time, memory demand, and number of fits that share the recording all affect the choice.

## Warm Fits

The [protocol](protocol.md) fixed the seeds, order, checks, and reporting rules before measurement. Each case used 12 pairs of processes at different seeds. Each process supplied 31 intervals. An interval starts after a separate first Adam step and includes 32 updates with inputs already on the GPU, the final loss read, and completion. Each fit starts from a fresh learner. See the separate [JAX comparisons](../../archive/columns/README.md) for the cost relative to a compiled scan.

The first three rows compare packed and separate inputs at width eight. The other rows compare one bound group of 32 with four packed groups of eight. Binding changes both the number of replays and the graph size. The smaller improvement in these rows depends on access to all 32 batches at recording time.

Times are in milliseconds. Values within cells follow the control name from left to right. P50, P95, and throughput pool the intervals. Paired ratios give the median of the 12 latency ratios for P50 / P95. Lower counts give the number of pairs favoring the first layout on those two measures.

| Control | Case | P50 | P95 | Rows per Second | Paired Ratios | Lower Counts | First Request |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| columns8-plain8 | ce-odd | 1.191 / 1.301 | 1.228 / 1.418 | 456,830 / 418,005 | 0.913 / 0.894 | 12 / 12 | 510.2 / 451.6 |
| columns8-plain8 | mse-wide | 1.543 / 1.641 | 1.569 / 1.671 | 2,654,443 / 2,496,365 | 0.941 / 0.935 | 12 / 12 | 325.5 / 322.1 |
| columns8-plain8 | soft-tiny | 0.683 / 0.996 | 0.836 / 1.161 | 46,881 / 32,144 | 0.686 / 0.725 | 12 / 12 | 455.8 / 408.6 |
| bound32-columns8 | ce-odd | 1.176 / 1.193 | 1.206 / 1.232 | 462,727 / 456,161 | 0.985 / 0.983 | 12 / 10 | 508.5 / 513.9 |
| bound32-columns8 | mse-wide | 1.526 / 1.547 | 1.565 / 1.581 | 2,684,688 / 2,647,490 | 0.986 / 0.990 | 12 / 10 | 368.5 / 344.2 |
| bound32-columns8 | soft-tiny | 0.668 / 0.685 | 0.716 / 0.814 | 47,893 / 46,719 | 0.971 / 0.865 | 12 / 11 | 451.5 / 444.3 |

## Numerical Checks and Memory

All 72 pairs agreed exactly on the checked losses, parameters, and held-out scores. Checks count the pairs passing through step 33 / at step 129. Gaps are maximum absolute differences at 0, 1, 33, and 129 steps. Memory values in MiB give the largest process peak RSS and device sample. Device samples can include pool storage and miss transient allocations.

| Control | Case | Peak RSS | Device Sample | Checks | Loss Gap | Parameter Gap | Score Gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| columns8-plain8 | ce-odd | 468.57 / 461.15 | 102.00 / 102.00 | 12 / 12 | 0 | 0 | 0 |
| columns8-plain8 | mse-wide | 442.87 / 440.92 | 114.00 / 108.00 | 12 / 12 | 0 | 0 | 0 |
| columns8-plain8 | soft-tiny | 450.66 / 446.99 | 102.00 / 102.00 | 12 / 12 | 0 | 0 | 0 |
| bound32-columns8 | ce-odd | 462.58 / 445.89 | 106.00 / 102.00 | 12 / 12 | 0 | 0 | 0 |
| bound32-columns8 | mse-wide | 443.36 / 419.82 | 112.00 / 114.00 | 12 / 12 | 0 | 0 | 0 |
| bound32-columns8 | soft-tiny | 449.19 / 435.91 | 106.00 / 102.00 | 12 / 12 | 0 | 0 | 0 |

## Startup Costs

Setup and the first request have separate timers. The request includes communication and three fits, including any lazy work. Changes subtract the reference from the candidate within each pair. P50 change gives the median. First request time and peak RSS changes list the minimum / median / maximum. Lower count refers to the first request alone.

| Control | Case | P50 Change | Setup | First Request Change | Lower Count | Peak RSS Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| columns8-plain8 | ce-odd | -0.113 | 247.5 / 252.3 | -6.64 / +49.76 / +224.31 | 1 | +3.24 / +3.75 / +7.42 |
| columns8-plain8 | mse-wide | -0.097 | 302.0 / 303.2 | -29.28 / +8.40 / +158.26 | 4 | -0.58 / +0.05 / +1.95 |
| columns8-plain8 | soft-tiny | -0.313 | 225.7 / 222.7 | -10.22 / +46.21 / +121.59 | 2 | +0.86 / +2.30 / +4.69 |
| bound32-columns8 | ce-odd | -0.018 | 242.5 / 249.9 | -57.08 / +9.96 / +37.24 | 5 | -1.41 / -1.01 / +17.21 |
| bound32-columns8 | mse-wide | -0.021 | 310.7 / 297.7 | -3.58 / +31.38 / +108.39 | 1 | +2.19 / +3.05 / +23.91 |
| bound32-columns8 | soft-tiny | -0.020 | 221.8 / 226.0 | -39.72 / +8.34 / +69.88 | 6 | -1.84 / +0.65 / +14.03 |

The [controller](../../variants.py) sampled SM frequency in MHz at the start and end of each worker. These snapshots cannot rule out changes inside a fit. The first layout appears as `rust` and the second as `reference`.

| Control | Case | Worker | Range | Start | End |
| --- | --- | ---: | ---: | ---: | ---: |
| columns8-plain8 | ce-odd | rust | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| columns8-plain8 | ce-odd | reference | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| columns8-plain8 | mse-wide | rust | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| columns8-plain8 | mse-wide | reference | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| columns8-plain8 | soft-tiny | rust | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| columns8-plain8 | soft-tiny | reference | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| bound32-columns8 | ce-odd | rust | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| bound32-columns8 | ce-odd | reference | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| bound32-columns8 | mse-wide | rust | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| bound32-columns8 | mse-wide | reference | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| bound32-columns8 | soft-tiny | rust | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| bound32-columns8 | soft-tiny | reference | 1755 to 1755 | 1755 × 12 | 1755 × 12 |

## Validation Scores

These are mean held-out metrics across 12 seeds per task and treatment. Accuracy is a fraction. The other metrics measure cross-entropy, root mean squared error, or mean absolute error.

| Control | Case | Metric | After 33 | After 129 |
| --- | --- | ---: | ---: | ---: |
| columns8-plain8 | ce-odd | CE | 0.882496 / 0.882496 | 0.511371 / 0.511371 |
| columns8-plain8 | ce-odd | Accuracy | 0.660645 / 0.660645 | 0.790202 / 0.790202 |
| columns8-plain8 | mse-wide | RMSE | 0.319414 / 0.319414 | 0.239599 / 0.239599 |
| columns8-plain8 | mse-wide | MAE | 0.253496 / 0.253496 | 0.190793 / 0.190793 |
| columns8-plain8 | soft-tiny | CE | 1.151033 / 1.151033 | 1.119006 / 1.119006 |
| columns8-plain8 | soft-tiny | Accuracy | 0.370931 / 0.370931 | 0.432617 / 0.432617 |
| bound32-columns8 | ce-odd | CE | 0.882496 / 0.882496 | 0.511371 / 0.511371 |
| bound32-columns8 | ce-odd | Accuracy | 0.660645 / 0.660645 | 0.790202 / 0.790202 |
| bound32-columns8 | mse-wide | RMSE | 0.319414 / 0.319414 | 0.239599 / 0.239599 |
| bound32-columns8 | mse-wide | MAE | 0.253496 / 0.253496 | 0.190793 / 0.190793 |
| bound32-columns8 | soft-tiny | CE | 1.151033 / 1.151033 | 1.119006 / 1.119006 |
| bound32-columns8 | soft-tiny | Accuracy | 0.370931 / 0.370931 | 0.432617 / 0.432617 |

## Audit

From the repository root, check the stored protocol, process order, worker identities, raw timings, numerical checks, and tables with the Python standard library.

```sh
d=crates/bench/compare/training/supervised/controls/columns
python3 -BS "$d/review.py"
python3 -BS "$d/test_review.py"
```

The [reader](review.py) also accepts `--raw` with the original report directory. SHA-256 of the uncompressed [records](../../../../../measurements/index.md#supervised-controls) is `60e67b79200a50a62ac3faecb3239bfa66d30765b1a5ef583a6f6b872f674742`. The records include the [version list](versions.txt) digest.
