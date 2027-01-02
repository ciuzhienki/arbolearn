# Storage and Time for Bounded Returns

Each branch tracks lower and upper totals for a fixed number of visits. The [control](../../../../crates/bench/compare/settled/compact/compact.patch) stores two full exact accumulators inline. The compact version starts with a repeated value, can keep an exact sum in two floating-point words, and allocates a full accumulator if those words cannot retain every bit. Replacing an endpoint removes the old term and adds the observation separately to avoid forming an overflowing difference.

On one x86-64 Linux CPU, `BoundedReturns` shrank from **1,160 to 88 inline bytes**. Neither version requested heap storage during the two measured passes. Inputs that need promotion can allocate up to two 560-byte accumulators per branch. Inline size alone does not bound total memory use.

| Bounds | Control P50 | Compact P50 | Control P95 | Compact P95 | P50 B/A | P95 B/A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 22.711 | 2.406 | 24.226 | 2.867 | 0.106 | 0.118 |
| Ordered | 22.894 | 2.937 | 23.577 | 3.290 | 0.128 | 0.135 |

Times are microseconds per panel. Lower is faster. The [probe](../../../../crates/bench/compare/settled/compact/measure.rs) uses all 51 panels from the [width 32 validation stream](../../learning/replay/screen/README.md), including the pilot. Each panel builds two branches, observes all 32 pairs of returns, and reads the settled slot and both mean intervals after every pair. Uniform limits apply to every start in a task. Ordered limits depend on each initial observation. This isolates the arithmetic and storage costs. Parsing, model inference, early exits, and allocator accounting are outside the timed loop.

Each of eight blocks starts a fresh control (A) and compact (B) process in balanced order on one logical CPU. After two warmups, each process times 31 full passes. P50 and P95 use ranks 16 and 30. Times are medians over blocks, and the last columns are medians of the paired ratios. B was faster in every block on both metrics for both workloads. Exact one-sided sign tests with Holm correction across four comparisons per direction gave `p = 0.015625` for each improvement. The tests assume independent blocks. The host was shared, and the same fixed inputs recur.

## Replay

From the project root, use Python 3.10 or newer to recompute the table from [raw nanoseconds](../../../../crates/bench/measurements/index.md#regression-compact). The second command also regenerates the inputs and builds both versions. It requires Linux, GNU patch, and Rust. The original run used Rust 1.100.1.

```sh
driver=crates/bench/compare/settled/compact/run.py
python3 -BS "$driver"
work=$(mktemp -d)
python3 -BS "$driver" --replay "$work/study"
```

The [driver](../../../../crates/bench/compare/settled/compact/run.py) checks the regenerated stream against its SHA-256 digest. It reverses and reapplies the two-file change in scratch copies with zero fuzz. Both builds use the same `rng`, `root`, and `utility` module layout with the `search` feature and `rustc -O`. Use a revision carrying this change. Later edits outside the patch apply to both builds. Add `--prepare-only` to check the round trip without compiling, or `--cpu N` to select an idle allowed CPU.

The work directory keeps the allocation reports and fresh timing data. Both probes check a rolling digest of the winner and all four endpoints after each pair. The [separate full replay](../../../../crates/bench/compare/learning/replay/screen/README.md) checks the 14 decision fields against an independent implementation.
