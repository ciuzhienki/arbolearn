# Binding a Full Block of Resident Batches

Recording one fixed graph for all 32 updates saved the most time on the single-row classification task. The median paired reduction in P50 was 10.58% there and below 3% on the other two networks. In wide regression, median setup increased from 70.58 to 113.19 ms. The larger graph also gives up the ability to change group order between intervals.

Keep the replay width a caller choice. A larger recording has the most appeal when the data order stays fixed and the learner can spread setup costs over enough future work. The [earlier experiment](../window/README.md) already reduced waits across groups without binding the whole block.

## Measurements

The [protocol](protocol.md) compares `bound / window` on one A16. Each mode starts with the same ordinary Adam update and publishes one state per block. The [worker](../probe.rs) replays one graph with 32 fixed inputs or four groups of eight inputs on one smaller graph. Seeds 8401 through 8412 form 12 process pairs per case, with six pairs in each order. Three blocks warm up each worker.

Times in milliseconds include schedule preparation, graph execution, loss checks, publication, and device completion. P50 and P95 give medians across workers at ranks 16 and 30 of each worker's 31 measured blocks. Paired ratios use each seed's two times before taking the median. Lower counts give the number of pairs where the larger graph lowered P50 and P95 respectively. Rows per second use the unrounded P50. Blocks in a process share training state.

| Case | P50 | P95 | Rows per Second | Paired P50 | Paired P95 | Lower Counts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ce-odd | 1.299 / 1.296 | 1.339 / 1.352 | 418,916 / 419,846 | 0.9817 | 0.9745 | 8 / 8 |
| mse-wide | 1.618 / 1.641 | 1.672 / 1.705 | 2,531,398 / 2,495,560 | 0.9744 | 0.9667 | 11 / 9 |
| soft-tiny | 0.761 / 0.827 | 0.823 / 0.913 | 42,068 / 38,703 | 0.8942 | 0.8798 | 10 / 10 |

Setup in milliseconds includes recording and adoption. Adoption and publication are host times in microseconds. The maximum peak process RSS and maximum device sample use MiB. The device sample follows the last block and can miss transient allocations.

| Case | Setup | Adoption | Publication P50 | Publication P95 | Peak RSS | Device Sample |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ce-odd | 196.159 / 187.316 | 386.548 / 394.968 | 30.816 / 28.369 | 43.832 / 39.050 | 451.75 / 469.24 | 92 / 88 |
| mse-wide | 113.188 / 70.579 | 393.351 / 405.802 | 30.558 / 30.683 | 43.928 / 38.627 | 430.79 / 447.00 | 98 / 96 |
| soft-tiny | 180.760 / 169.673 | 364.533 / 403.969 | 26.384 / 33.710 | 38.496 / 40.078 | 440.88 / 456.87 | 92 / 88 |

## Numerical Checks

All 36 pairs matched in f32 across 1,090 losses and four snapshots of scores, model weights, and both Adam moments. The last step returns to ordinary updates. The table gives mean held-out metrics over the 12 seeds. These small synthetic tasks test the scheduling change within Burn. See the [separate JAX comparison](../jax/README.md) for cross-framework differences.

| Case | Measure | Passed | Step 33 | Step 129 | Step 1089 | Step 1090 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ce-odd | Accuracy | 12 | 0.634766 / 0.634766 | 0.772624 / 0.772624 | 0.800293 / 0.800293 | 0.800293 / 0.800293 |
| mse-wide | MAE | 12 | 0.252533 / 0.252533 | 0.190704 / 0.190704 | 0.066266 / 0.066266 | 0.066204 / 0.066204 |
| soft-tiny | Accuracy | 12 | 0.385091 / 0.385091 | 0.458496 / 0.458496 | 0.550130 / 0.550130 | 0.550130 / 0.550130 |

## Reproduce the Comparison

The [archive](../../../../../../../measurements/index.md#cubecl-optimizer) has uncompressed SHA-256 `059739de2bdfd04f13a072c950853a7186124b6bc1c8926f7b885cfc93953267`. Check it with Python 3.11 or later from the repository root.

```sh
study=crates/bench/compare/cubecl/optimizer-state/published/labelled/timing
python3 -BS "$study/review.py" --bound --readme
```

For new measurements, follow the [worker build](../README.md#collect-new-measurements) on an idle A16 with the recorded [versions](versions.txt). In the same shell, use fresh directories and pass `--bound` to both commands.

```sh
python3 -BS "$study/run.py" --bound "$worker" "$base/bound-raw"
python3 -BS "$study/review.py" --bound --raw "$base/bound-raw" \
    --directory "$base/bound-check" --create
```
