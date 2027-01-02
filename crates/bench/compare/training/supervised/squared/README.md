# Squared Error on One CPU

The new [squared error calculation](../../../../../burn/src/_loss/flex.rs) reduced the paired median time for 32 supervised updates by **9.6% to 21.1%** across ten combinations of shape and completion schedule. Of 120 process pairs, 108 had lower P50 and 96 had lower P95. Both [Rust workers](../../../../../burn/bench/supervised.rs) returned matching digests for the selected numerical outputs in every pair.

The earlier worker took the mean after separate subtraction and square operations. The current [supervised loss](../../../../../burn/src/supervised.rs) computes the squared error d² and derivative 2d in one Flex loop, where d is the prediction minus the target. [One differentiation node](../../../../../burn/src/_loss/rows.rs) handles the mean over all rows and outputs. Both builds used `cpu-fast`. This comparison covers the complete update, including the network and Adam. It does not isolate the cost of a single operation or compare either build with JAX.

## Paired Times

Shape gives batch size, input width, hidden width, and output width. Each worker produced 41 durations. Its P50 and P95 are the 21st and 39th sorted times. The time columns show the median of each statistic across 12 workers, before / after. Each ratio is the median of the 12 **after / before** ratios computed within pairs. Brackets give the minimum and maximum of those ratios. Wins count pairs below one.

| Shape | Wait | P50 in Milliseconds | P50 Ratio and Range | Wins | P95 in Milliseconds | P95 Ratio and Range | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 12 × 7 × 3 | Step | 2.597 / 2.028 | 0.7994 [0.697, 0.905] | 12 | 3.895 / 3.132 | 0.8569 [0.629, 0.911] | 12 |
| 1 × 12 × 7 × 3 | Group | 2.709 / 2.137 | 0.7895 [0.588, 0.858] | 12 | 4.093 / 3.480 | 0.8414 [0.610, 1.251] | 10 |
| 17 × 12 × 31 × 3 | Step | 3.111 / 2.480 | 0.8326 [0.738, 0.904] | 12 | 4.345 / 3.847 | 0.8623 [0.779, 1.037] | 10 |
| 17 × 12 × 31 × 3 | Group | 2.976 / 2.437 | 0.8892 [0.630, 0.972] | 12 | 4.033 / 3.781 | 0.9658 [0.572, 1.098] | 7 |
| 128 × 32 × 128 × 8 | Step | 7.202 / 6.436 | 0.8738 [0.800, 1.186] | 8 | 9.789 / 8.209 | 0.9068 [0.677, 1.454] | 9 |
| 128 × 32 × 128 × 8 | Group | 7.619 / 6.847 | 0.9036 [0.797, 1.120] | 11 | 11.266 / 8.924 | 0.8424 [0.515, 0.973] | 12 |
| 11 × 9 × 23 × 2 | Step | 2.887 / 2.320 | 0.8152 [0.581, 1.212] | 11 | 4.060 / 3.888 | 0.8744 [0.690, 1.895] | 9 |
| 11 × 9 × 23 × 2 | Group | 3.015 / 2.431 | 0.8499 [0.673, 1.532] | 10 | 4.398 / 3.614 | 0.8730 [0.701, 1.733] | 8 |
| 4 × 124 × 63 × 31 | Step | 4.629 / 4.130 | 0.8762 [0.726, 1.039] | 10 | 5.754 / 4.827 | 0.8716 [0.691, 1.100] | 9 |
| 4 × 124 × 63 × 31 | Group | 4.473 / 3.967 | 0.8839 [0.702, 1.009] | 10 | 5.478 / 5.056 | 0.9275 [0.585, 1.167] | 10 |

* The widest hidden layer in step mode won on P50 in eight pairs. The grouped batch of 17 won on P95 in seven. All ten median ratios favored the new calculation on both statistics.
* The largest reversals both occurred with batch size 11. Seed 462 had a grouped P50 ratio of 1.532. Seed 468 had a step P95 ratio of 1.895. For this shape, grouped P95 had a median ratio of 1.015 with the old executable first and 0.805 with the new one first. Each order used different seeds. These observations cannot separate an order effect from variation between workloads or host conditions.

## Measurement and Checks

The [HW4](../../../../measurements/hardware.md) run used logical CPU 14 and one Rayon thread. No other heavy project jobs ran alongside it. Each seed from 460 through 471 covered all ten cases. Python `Random(276)` shuffled the same list in place before each seed. The old executable ran first on even seeds, the new one on odd seeds. The first worker exited before the second started. The CSV records zero in `first` for the old worker and one for the new worker.

Each [worker](../README.md#choose-the-completion-boundary) trained a two-layer ReLU network at learning rate 0.004 on 16 batches in cyclic order. After four warmup runs, each of 41 repetitions started with the initial weights and fresh Adam state. The first update ran outside the timer. Step mode waited for each of the next 32 updates. Group mode submitted them in one `fit_prepared` call and waited at the end. Both timings include reading the losses and completing the final update. Preparing inputs, exporting the model, and scoring the 512 evaluation rows were outside the timer. A separate 129-update run checked a longer trajectory.

**What matched.** Python decoded each response and hashed a compact JSON array containing the initial weights, training examples, evaluation features, evaluation labels, and then the final parameters, raw evaluation scores, and loss trace at 33 and 129 updates. The 33-update trace came from the first repetition. The worker exported parameters and scores for the last repetition at each length. The capture checked that all 41 short traces matched and that the long trace had the same first 33 losses. Each of the 120 before / after digest pairs agreed. Step and group also agreed for every shape and seed, leaving 60 distinct digests.

These SHA-256 digests compare JSON values after Python reads and writes them. They say nothing about the binary representations of the original tensors, unreported optimizer state, or parameters at intermediate steps. The [CSV](../../../../measurements/index.md#supervised-squared) retains both digests and all 9,840 measured durations in nanoseconds. It omits the numerical arrays, so offline review can check digest equality but cannot regenerate those digests. The timing distributions describe this run on one CPU.

## Verify or Compare Other Builds

From the repository root, verify the original CSV digest after restoring its CRLF line endings, the exact schedule, the digest pairs, and the table. This command starts no workers.

```sh
d=crates/bench/compare/training/supervised/squared
python3 -BS "$d/pairs.py" --readme "$d/README.md"
```

The measured executables had SHA-256 digests `42b3ae0fb4c615cd3207557f98e2235473b6ddd5683fee4a6e0ab3ec91933ba3` before and `8cbe086b364c9e1da8e466064d87380d85c184bb84a793c112cdfe6e0fd09d17` after. The old implementation is absent from this archive. Build each revision separately, keep distinct executable paths, and set `before` and `after` to those paths.

```sh
cargo build --offline --locked --manifest-path crates/burn/Cargo.toml \
  --features cpu-fast --example supervised --release
RAYON_NUM_THREADS=1 taskset -c 14 python3 -BS "$d/pairs.py" \
  --run "$before" "$after" new.csv
python3 -BS "$d/pairs.py" new.csv
```

The [runner](pairs.py) creates a new file and prints both executable hashes. Incomplete samples, inconsistent traces, or unequal digests prevent a timing summary. The same protocol accepts two GPU workers with `--backend gpu --timeout 300`. It still requires exact digest equality. This archive contains CPU measurements only.
