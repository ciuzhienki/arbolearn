# Publishing Adam State During Continuous Training

On one NVIDIA A16, publishing the learner every 32 updates reduced the paired median time by 3.5% to 5.6% compared with publishing every eight updates. The improvement varied by seed. Only 7 to 9 of 12 pairs per task had lower median latency. The [window study](window/README.md) tests a separate change to the work between publications.

## What Changes at Publication

The [test session](../resume.rs) binds the new weights and Adam moments to an ordinary Burn learner. The [protocol](protocol.md) compares two ways to train for 32 updates on the same four recorded groups of eight.

- `once` publishes the learner after all four groups succeed. A failure leaves the previous 32-update boundary intact.
- `each` publishes after every group. A later failure preserves earlier successful groups. Use this contract when callers need intermediate results.

Both paths check losses and copy weights and moments into independent tensors after every group. The longer transaction also shares temporary storage. Its timing cannot isolate the cost of binding the optimizer.

## Measurements

The [worker](probe.rs) makes one ordinary update and records a graph. It carries model weights, moments, and the Adam clock through 34 intervals of 32 updates at rate 0.004. The same 16 resident training batches repeat. The synthetic tasks use a single hidden layer. Hard labels use 17 rows and widths 12, 31, 3. Regression uses 128 rows and widths 32, 128, 8. Soft labels use one row and widths 12, 7, 3.

Each case has 12 fresh process pairs with seeds 8101 through 8112. The [controller](run.py) shuffles cases within each seed and runs each mode first six times per case. Both modes use the same release executable. Each interval starts after a device wait and includes schedule preparation, replay, loss checks, state copies, publication, and the final device wait. Staging, snapshots, and memory queries run outside the interval.

Values appear as `once / each`. Times in milliseconds summarize the 31 intervals after three warmups. Take the median and rank 30 within each process, then the median across seeds. Rows per second use 32 batches divided by the reported median time before rounding. The paired columns take the ratio within each seed first, then the median. Lower counts give the number of ratios below one for P50 and P95 respectively.

| Case | P50 | P95 | Rows per Second | Paired P50 | Paired P95 | Lower Counts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ce-odd | 1.798 / 1.780 | 2.020 / 2.203 | 302,535 / 305,593 | 0.9625 | 0.9658 | 8 / 10 |
| mse-wide | 2.173 / 2.185 | 2.354 / 2.436 | 1,884,916 / 1,874,334 | 0.9648 | 0.9151 | 7 / 7 |
| soft-tiny | 1.309 / 1.321 | 1.616 / 1.846 | 24,449 / 24,219 | 0.9438 | 0.9382 | 9 / 8 |

For `ce-odd`, the median P50 across all `once` workers is slightly higher even though eight matched pairs favor `once`. The median of paired ratios and the ratio of the two medians answer different questions. Consecutive intervals share learner state, so the unit of replication is the process pair.

Setup measures milliseconds from the trained prefix through a ready recording. It includes adoption of the existing Adam state. Adoption and publication use host timers in microseconds. Publication accumulates all optimizer bindings and replacements of the learner and its private state per interval. The timer excludes the preceding tensor copies and the final device wait.

Memory columns give the maximum across processes in MiB. Peak RSS covers the process. The device sample comes from `nvidia-smi` after interval 34 with the session still active. These measurements cannot establish peak live tensor storage.

| Case | Setup | Adoption | Publication P50 | Publication P95 | Peak RSS | Device Sample |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ce-odd | 171.961 / 175.661 | 376.476 / 377.673 | 31.293 / 99.227 | 43.854 / 146.881 | 452.59 / 452.41 | 88 / 88 |
| mse-wide | 64.987 / 65.666 | 451.539 / 399.443 | 31.698 / 97.311 | 44.008 / 134.042 | 428.41 / 428.56 | 96 / 96 |
| soft-tiny | 155.425 / 161.534 | 341.024 / 379.913 | 33.411 / 111.340 | 47.712 / 137.369 | 441.75 / 441.63 | 88 / 88 |

## Training Checks

Every pair matched bit for bit on all 1,090 f32 losses and on the four snapshots of weights, both Adam moments, and predictions for 512 held-out rows. The worker checks the clock after each interval. Step 1090 tests one ordinary update after the session ends. The table gives mean accuracy or mean absolute error across seeds. The [review](review.py) withholds timing for a case if any pair fails.

| Case | Measure | Passed | Step 33 | Step 129 | Step 1089 | Step 1090 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ce-odd | Accuracy | 12 | 0.652669 / 0.652669 | 0.777995 / 0.777995 | 0.812012 / 0.812012 | 0.812012 / 0.812012 |
| mse-wide | MAE | 12 | 0.252565 / 0.252565 | 0.190251 / 0.190251 | 0.066746 / 0.066746 | 0.066816 / 0.066816 |
| soft-tiny | Accuracy | 12 | 0.351562 / 0.351562 | 0.418294 / 0.418294 | 0.544759 / 0.544759 | 0.544759 / 0.544759 |

## Sensitivity to Periodic Cleanup

The [replay](../../../live/live.rs) accounts for four parameter tensors per group. The [root counter](../../../../../../../burn/src/_capture/gradient.rs) reaches 256 every 16 intervals in both modes. With the first warmup as interval 1, the expected cleanup points are intervals 16 and 32. Of 24 such observations per case, the second column counts those at or above their own process P95.

| Case | Marked at or Above P95 | Full Ratio | Reduced Ratio | Reduced Wins |
| --- | --- | ---: | ---: | ---: |
| ce-odd | 15 / 16 | 0.9658 | 0.9627 | 10 |
| mse-wide | 17 / 17 | 0.9151 | 0.9628 | 7 |
| soft-tiny | 17 / 21 | 0.9382 | 0.9373 | 8 |

This [post hoc check](window/sensitivity.py) removes the same two positions from both sides of each pair and recomputes P95 at rank 28 of 29. Reduced wins count pairs with a ratio below one after removal. The main tables retain every measured interval. Cleanup timing can affect the estimated tail, particularly for regression. The association does not establish the duration of cleanup.

## Check the Archive

From the repository root, use Python 3.11 or later. The [archive](../../../../../../measurements/index.md#cubecl-optimizer) contains timing samples, numerical comparison records, and digests. Its uncompressed SHA-256 is `98f8ecec5da790a82d71fbe603b741d538a761126bbcf677b287a56362d5fc76`.

```sh
study=crates/bench/compare/cubecl/optimizer-state/published/labelled/timing
python3 -BS "$study/review.py" --readme
python3 -BS "$study/window/sensitivity.py" --readme
```

## Collect New Measurements

Use GNU patch, jq, and an idle A16 with [CUDA 13](../../../../workspace/README.md). The archived [versions](versions.txt) include Rust 1.100.1 and Burn 0.22.1. Build the [temporary test tree](../prepare.py) and run the [rollback tests](../README.md) before timing. Keep the same shell for the [window experiment](window/README.md#collect-new-measurements).

```sh
set -eu
study=crates/bench/compare/cubecl/optimizer-state/published/labelled/timing
base=$(mktemp -d)
echo "$base"
unset MCTS_EXPORT MCTS_WINDOW_LAYOUT MCTS_WINDOW_PROFILE
unset CUDA_LAUNCH_BLOCKING CUBECL_TRACE_GUARDS
export CUDARC_CUDA_VERSION=13000 CARGO_INCREMENTAL=0 MCTS_TEST_CUDA=1
python3 -BS "$study/../prepare.py" "$base/gpu"
manifest="$base/gpu/burn/Cargo.toml"
cargo fetch --locked --manifest-path "$manifest" --target x86_64-unknown-linux-gnu
cargo test --locked --offline --release --manifest-path "$manifest" \
    --no-default-features --features profile-rolling,cube-blas --lib \
    --no-run --message-format=json >"$base/build.jsonl"
worker=$(jq -r 'select(.reason == "compiler-artifact" and .profile.test
    and .executable != null) | .executable' "$base/build.jsonl")
test -x "$worker"
"$worker" labelled:: --test-threads=1
python3 -BS "$study/run.py" "$worker" "$base/raw"
python3 -BS "$study/review.py" --raw "$base/raw" --directory "$base/check" --create
```

The controller requires a new output directory. Record new results separately because the worker hash and elapsed times can change across builds. These measurements concern one experimental CUDA path on synthetic workloads. They leave the default backend unchanged.
