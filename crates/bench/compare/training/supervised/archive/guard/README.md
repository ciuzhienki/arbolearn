# Grouped Gradient Checks in Burn Compared with JAX

The [six instrumented runs](../../profiling/guard/README.md) count the graph kernels separately from the timing trials. See the [continuous training comparison](../../../../cubecl/optimizer-state/published/labelled/timing/jax/README.md) for the longer numerical test.

On one A16 the Burn prototype had lower P50 and P95 latency than JAX in all 24 classification pairs. **Wide regression remained mixed.** Burn had lower P50 in seven of 12 pairs and lower P95 in ten. Its median paired P50 ratio was 0.978. The central eight ratios spanned 0.948 to 1.019, so the observed 2.2% median advantage is small relative to the variation across processes. This panel establishes neither a consistent P50 advantage nor performance equivalence for regression.

All 36 pairs passed the numerical checks. The [protocol](protocol.md) uses the prototype from the [Rust comparison](../../controls/guard/README.md), which checks reduced gradients while loading them for Adam. This experiment pairs that executable directly with the [JAX worker](../../jax_peer.py). No timing ratio combines observations from different experiments.

## Steady Latency and Throughput

Each task uses one synthetic fixture at seed 41, with 12 fresh pairs of processes. The pairs measure timing variability on the same inputs. Each fit starts a new learner and takes a separate first step. Both workers then time 32 updates on resident data through the loss read and completion. Burn uses four groups of eight with packed inputs. JAX runs a compiled scan with native f32 powers, highest matrix precision, and `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

P50 and P95 pool the 372 measured intervals per worker type and case, in milliseconds. Throughput divides rows processed in an interval by the pooled P50. Values list Burn / JAX. Paired columns give medians of the 12 within-pair latency ratios. Lower counts show how many ratios were below one for P50 / P95.

| Case | Mode | P50 | P95 | Rows per Second | Paired P50 | Paired P95 | Lower Burn Counts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | guard | 1.134 / 1.284 | 1.175 / 1.434 | 479,605 / 423,546 | 0.874 | 0.830 | 12 / 12 |
| mse-wide | guard | 1.480 / 1.488 | 1.512 / 1.647 | 2,767,415 / 2,753,304 | 0.978 | 0.939 | 7 / 10 |
| soft-tiny | guard | 0.616 / 1.074 | 0.682 / 1.279 | 51,967 / 29,786 | 0.572 | 0.567 | 12 / 12 |

## Rank and Measurement Order

Each process contributes 31 intervals. Its P95 is rank 30. Ranks 3 and 10 below describe the spread of the 12 sorted paired ratios. Burn First and JAX First give medians over the six pairs in each order. The last column counts lower Burn times in those two orders.

For wide regression, Burn had lower P50 in four pairs when measured first and three when measured second. Its P95 was lower in all six pairs when measured first and in four of six when measured second. The two orders give similar medians, but neither guarantees lower latency on every run.

| Case | Mode | Metric | Rank 3 | Median | Rank 10 | Burn First | JAX First | Lower Burn by Order |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | guard | P50 | 0.8671 | 0.8739 | 0.9046 | 0.8722 | 0.8766 | 6 / 6 |
| ce-odd | guard | P95 | 0.7990 | 0.8302 | 0.8702 | 0.8356 | 0.8140 | 6 / 6 |
| mse-wide | guard | P50 | 0.9478 | 0.9780 | 1.0186 | 0.9780 | 0.9897 | 4 / 3 |
| mse-wide | guard | P95 | 0.9048 | 0.9392 | 0.9933 | 0.9392 | 0.9561 | 6 / 4 |
| soft-tiny | guard | P50 | 0.5575 | 0.5720 | 0.5830 | 0.5784 | 0.5698 | 6 / 6 |
| soft-tiny | guard | P95 | 0.5376 | 0.5673 | 0.5864 | 0.5737 | 0.5586 | 6 / 6 |

## Startup and Memory

Setup and first request are medians in milliseconds. The first request includes communication and three warmup fits, which can include lazy recording or compilation. These timings do not isolate compilation. Peak host RSS and device samples show the largest reported value in MiB for each worker type. A device sample can miss peaks. SM clocks were sampled in MHz before and after the timed blocks.

| Case | Mode | Setup | First Request | Peak RSS | Device Sample | Clock Range |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ce-odd | guard | 271.72 / 370.28 | 497.00 / 4,583.83 | 445.73 / 952.61 | 102.00 / 328.00 | 1755 / 1755 |
| mse-wide | guard | 320.97 / 361.66 | 298.97 / 18,227.26 | 419.60 / 996.72 | 114.00 / 328.00 | 1755 / 1755 |
| soft-tiny | guard | 250.55 / 378.85 | 432.96 / 1,423.26 | 433.47 / 940.96 | 102.00 / 328.00 | 1755 / 1755 |

## Numerical Checks

The [controller](../../panel.py) checks each pair at steps 0, 1, 33, and 129. A failure withholds the timings of the entire case. Gaps give maximum absolute differences across all checkpoints and pairs. The last two columns report median validation results after 129 updates on 512 held-out rows. Classification reports cross-entropy and accuracy. Regression reports root mean squared error and mean absolute error. Long uninterrupted training requires separate checks.

| Case | Mode | Failed through 33 | Failed at 129 | Loss Gap | Parameter Gap | Score Gap | CE or RMSE | Accuracy or MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | guard | 0 | 0 | 1.9073e-06 | 1.2219e-06 | 1.3828e-05 | 0.555970 / 0.555969 | 0.761719 / 0.761719 |
| mse-wide | guard | 0 | 0 | 6.1095e-07 | 1.0729e-06 | 4.1723e-06 | 0.243070 / 0.243070 | 0.192682 / 0.192682 |
| soft-tiny | guard | 0 | 0 | 4.2915e-06 | 9.8348e-07 | 6.0797e-06 | 1.088743 / 1.088743 | 0.437500 / 0.437500 |

## Verify the Archive

The [reader](review.py) verifies the [compressed records](../../../../../measurements/index.md#supervised-archive), the registered protocol, and all tables using Python 3.11 or later. It checks the prototype fingerprint against the Rust comparison and the fixtures and settings against the [packed layout records](../columns/README.md). The JAX worker file changed since those records. Both comparisons used native powers. The [package list](../columns/versions.txt) is identical.

```sh
d=crates/bench/compare/training/supervised/archive/guard
python3 -BS "$d/review.py" --readme
python3 -BS "$d/test_review.py"
```

The SHA-256 digests cover the protocol, packages, and uncompressed records.

```text
ba04df97f179d443e13d979140162746a8542b4144b9fc4c73ddd8473d62494e protocol.md
3223eebf3107714c1c709ac922e3bfc7e467412e851d82b14300341e9e3e7f81 versions.txt
16fc4f0e8ebf5f1e900577698ecb44cd06b4f04726428ade1b74c1219fd18b7c runs.jsonl
```

For the prototype build see the [Rust experiment](../../controls/guard/README.md). To check original files, add `--raw DIR --readme` to the reader. The directory must contain `hashes`, `versions.txt`, and the three pairs of `*-group.json` and `*-group.exit` files. Add `--create` to rebuild a missing archive. The reader compares the original executable digest, so a fresh build with a different fingerprint belongs in a separate run.
