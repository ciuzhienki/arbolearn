# CPU Replay and Recovery

The optional CPU MLP path can reuse immutable replay and action groups across fits. Each fit starts with its own online weights, frozen target, and Adam state. On the two hosts tested, preparing one plan for two fits was already worthwhile. A single fit showed no consistent benefit.

## Cost including Preparation

The [second experiment](setup-protocol.md) times a whole group of independent 1,024-step Huber fits. Rebuild prepares a new plan for each fit. Reuse prepares one for the group. Both timers include replay conversion, action grouping, optimizer initialization, training, model export, and plan destruction. Both exclude problem generation, initial model weights, equality checks, and disk I/O.

For each pair, divide rebuild time by reuse time. The table gives the median of those 12 ratios. The last two columns give median elapsed milliseconds for the **whole group of four**. The [summary](../../../../../../measurements/samples.md) (`summary.tsv`) also reports the median time spent preparing plans within each group.

| CPU | Task | 1 Fit | 2 Fits | 4 Fits | Rebuild Four | Reuse Four |
|---|---|---:|---:|---:|---:|---:|
| x86-64 | Cliff | 1.001× | 1.156× | 1.277× | 920.15 | 737.58 |
| x86-64 | Lake | 1.005× | 1.154× | 1.270× | 166.95 | 131.62 |
| x86-64 | Inventory | 0.999× | 1.150× | 1.243× | 255.13 | 203.65 |
| AArch64 | Cliff | 0.998× | 1.115× | 1.186× | 1460.99 | 1236.70 |
| AArch64 | Lake | 1.001× | 1.161× | 1.264× | 255.80 | 202.33 |
| AArch64 | Inventory | 1.001× | 1.157× | 1.258× | 346.73 | 275.75 |

For a single fit the paths execute identical work. Reuse finished first in 33 of 72 pairs. For two and four fits reuse finished first in all 144 pairs.

The [x86-64](../../../../../../measurements/index.md#q-system) and [AArch64](../../../../../../measurements/index.md#q-system) records each cover one single-threaded process on one host ([HW4](../../../../../../measurements/hardware.md) and [HW1](../../../../../../measurements/hardware.md), respectively). Each task uses one recorded dataset. Groups overlap in model seeds, and each size has six pairs in each order. These counts describe the measurements. They give no independent estimate of variation across hosts or datasets.

## Cost with a Prepared Plan

The [original experiment](protocol.md) measured initial plan setup only once per task and host. The [x86-64](../../../../../../measurements/index.md#q-system) and [AArch64](../../../../../../measurements/index.md#q-system) files repeat that single value on every row. Only the rebuild timer includes preparation. Its ratio to reuse measures the benefit **when a plan is already available**. The table gives median milliseconds over 12 initializations per task and host. Speedups again use paired ratios.

| CPU | Task | Reference | Rebuild | Reuse | Resume | Speedup |
|---|---|---:|---:|---:|---:|---:|
| x86-64 | Cliff | 154.39 | 203.15 | 159.07 | 157.22 | 1.28× |
| x86-64 | Lake | 28.21 | 39.57 | 29.25 | 29.19 | 1.37× |
| x86-64 | Inventory | 39.95 | 54.95 | 40.73 | 40.73 | 1.36× |
| AArch64 | Cliff | 287.03 | 380.16 | 289.98 | 290.09 | 1.31× |
| AArch64 | Lake | 45.21 | 63.92 | 46.28 | 46.27 | 1.38× |
| AArch64 | Inventory | 62.40 | 87.52 | 63.26 | 63.36 | 1.38× |

The reference already reuses replay and remains the simpler choice for uninterrupted Huber fits. The cursor took about 1--3% longer on paired medians. With 15 in-memory restarts per fit, the median ratio to uninterrupted cursor time was within 0.3% of 1 on each task and host. Treat differences this small cautiously.

The [benchmark](../../../../../../../burn/bench/q_control/reuse.rs) checks update steps, copy decisions, every pre-update loss bit and both final models bit for bit across corresponding paths on each host. All 36 final loss bit patterns per original path agreed between hosts. All 504 measured fits per host in the second experiment matched their original seed's final loss bits. This cross-host check covers the final loss only. Run both experiments from the repository root.

```sh
set -o pipefail
RAYON_NUM_THREADS=1 cargo test --release --locked --manifest-path crates/burn/Cargo.toml \
  --features cpu-fast,mlp-plan --example q_control reuse::setup_profile -- \
  --ignored --exact --nocapture --test-threads=1 | grep '^setup,'
RAYON_NUM_THREADS=1 cargo test --release --locked --manifest-path crates/burn/Cargo.toml \
  --features cpu-fast,mlp-plan --example q_control reuse::profile -- \
  --ignored --exact --nocapture --test-threads=1 | grep '^reuse,'
```

To verify both archives, run these checks in this directory.

```sh
sha256sum -c protocol.sha256 records.sha256 setup-protocol.sha256 setup-records.sha256
python3 -BS review.py | diff -u summary.tsv -
python3 -BS test_review.py
```

## Optimizer Recovery in Memory

The [cursor checkpoint](../../../../../../../burn/bench/q_control/plan/cpu/decision.rs) borrows its original plan and keeps both networks, the Adam moments and clock, the objective, and the next batch. The caller owns the target-copy clock and any probe history. Each update runs on a private copy of the optimizer state. Only a successful step publishes the new state.

An [overflow test](../../../../../../../burn/bench/q_control/plan/cpu/decision_tests.rs) forces a finite gradient whose square overflows single precision on the second update. The update returns an error and leaves the online weights, frozen target, both moments, optimizer clock, and replay position intact. After removing the injected fault, the test retries with the same scratch buffers and resumes from a checkpoint before the third update. Both steps match an uninterrupted run.

## Restart after Interrupted Writes

The [four-lane test](../../../../../../../burn/tests/resume/parallel.rs) uses the regular Burn learner with both DQN and Double DQN. A worker pool takes two steps per lane. The learner consumes rows in time order with a stable lane order. Each queued row carries its absolute position in this stream, identifying both lane and step.

1. After 28 rows the replay ring has wrapped, an update is pending and the frozen target trails the online model. The writer commits this generation with four queued rows. At row 39 it writes half of another generation and exits.
2. The test rejects the partial file. Three fresh processes each load the previous committed generation, continue training, and commit a new generation. The checkpoints after 33, 34, and 35 rows hold seven, six, and five queued rows respectively.
3. The test checks the recovered stream against serial and uninterrupted parallel collection through row 120, comparing transitions, replay clocks, updates, and both models. It rejects missing rows, swapped runners, and reordered rows, including all six possible swaps of two steps from the same lane across the three new cuts.

The writer creates a fresh staging file, skips occupied names, syncs the file, and publishes a hard link under the generation's final name. It tries to remove only its own staging name. Republishing an existing generation fails. The test checks that all previous commits, the partial file, and an unrelated staging file remain unchanged.

The hard link makes a generation visible immediately. An injected failure test checks how the writer reports errors at this boundary.

- If linking fails, the writer returns the original link error even if cleanup also fails.
- After linking succeeds, the writer always attempts to sync the directory on Unix. A cleanup failure can leave an extra staging name. Readers use only the final name.
- If directory sync fails, durability remains uncertain. If cleanup also fails, the writer reports both errors and gives the sync error priority. All errors after linking say that the generation is already visible. The writer leaves the final name in place.

The interrupted-write test passed on both CPU architectures. This example assumes a single writer, a known committed generation, a private directory on a filesystem supporting hard links, and a collection barrier. It covers a process exiting during a write. Power loss, concurrent publication, silent corruption and an external simulator failing mid-step remain untested.

```sh
cargo test --locked --release --manifest-path crates/burn/Cargo.toml --test resume
cargo test --locked --release --manifest-path crates/burn/Cargo.toml \
  --features cpu-fast,mlp-plan --test resume
cargo test --locked --release --manifest-path crates/burn/Cargo.toml \
  --features cpu-fast,mlp-plan --lib decision::
```
