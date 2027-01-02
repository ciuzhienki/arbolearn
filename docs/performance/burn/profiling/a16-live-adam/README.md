# Live Adam Updates on the A16

**Keep grouping experimental.** On Inventory, grouping four Adam updates cut the typical paired training median by 3.1% and P95 by 3.9%. Lake and Cliff showed smaller estimated gains and wider upper bounds. The [reproduction guide](../../../../../crates/bench/compare/cubecl/live-adam/README.md) compares two Rust builds on an NVIDIA A16 with driver 580.178.04. JAX was outside the scope of this comparison.

Burn owns parameter IDs, moments, update counts, and checkpoints in both builds. During gradient replay the candidate collects compatible jobs on one thread and stream for the duration of a single optimizer step. It reuses the existing grouped kernel. A change in coefficients or first-use state splits a group. Ineligible parameters keep the ordinary update path. The candidate adds a queue, lock acquisitions, and an ownership check. The experiment relies on the built-in models completing a step without changing streams or consuming a partially updated model.

## Training and Inference

These Double DQN fits use 35 updates of 17 rows, hidden width 31, a target copy every 8 updates, and seed 41. Models and batches stay on the GPU. Both builds return the same losses at the fit boundary. Each task has 12 fresh [process pairs](../../../../../crates/bench/measurements/index.md#burn-a16-live-adam), two CPU workers, five warmups, and at least 2.2 seconds of additional training before measurement. Blocks contain 79 fits or 151 graph inference calls. All pairs met the 5% clock spread limit at request boundaries. Clocks can move within a request.

Arrows point from baseline to candidate. Times are in milliseconds and throughput in transitions per second. The last two columns list the median first and P95 second.

| Task | Median | P95 | Throughput | Paired Ratios | Simultaneous Upper Bounds |
|---|---:|---:|---:|---:|---:|
| Lake | 12.504 → 12.463 | 13.143 → 13.360 | 47,586 → 47,742 | 0.992 / 0.987 | 1.070 / 1.216 |
| Cliff | 12.819 → 12.130 | 13.733 → 13.332 | 46,416 → 49,054 | 0.977 / 0.976 | 1.017 / 1.120 |
| Inventory | 9.821 → 9.470 | 13.829 → 12.566 | 60,586 → 62,831 | 0.969 / 0.961 | 0.983 / 0.998 |

[Times and throughput](../../../../../crates/bench/measurements/samples.md) (`timing.csv`) pool calls. Paired ratios take the median of live / base within pairs. The [5% slowdown screen](../../../../../crates/bench/measurements/samples.md) (`evidence.csv`) checks the 95% simultaneous sign intervals across 12 comparisons, pooled ratios, and sensitivity to deleting one pair. Inventory cleared both training checks. Cliff cleared only the training median. Lake's pooled training P95 rose 1.65%. All six inference comparisons were unresolved, including a pooled median increase of 8.34% on Cliff. The one-sided Holm tests flagged no slowdown.

Median setup plus first fit took 677 → 648, 637 → 615, and 589 → 560 ms in table order. These are descriptive samples.

The largest recorded differences in Q values, losses, online weights, and target weights were zero. No action differences appeared. This one seed cannot establish policy stability. Peak process RSS increased by 0.54, 2.30, and 2.82 MiB in table order. Each worker sampled 96 MiB of GPU residency. Burn's allocator reported the same live bytes per task and reserved 30 MiB on each side after inference.

## What Changed in the Trace

The separate [warm Lake captures](../../../../../crates/bench/measurements/samples.md) (`traces.csv`) cover three fits after 24 warmups. Gradient replay issued 1,132 → 817 host launches, including 105 graph launches. All 315 saved launches came from Adam, which went from 420 individual kernels to 105 grouped kernels. The 1,680 kernels inside the graphs stayed fixed. Ordinary eager training kept 420 individual Adam kernels and 2,499 launches in both builds.

Adam fell from 0.518 to 0.236 ms of kernel time. The 921 main matrix products took 2.599 ms, 55% of the candidate's kernel time. GPU idle time accounted for 95.6% of the difference in traced spans. Profiling overhead changes with launch count, so use the independent pairs for latency.

Each capture had one context and six event synchronizations. All downloaded 420 bytes and uploaded none. Gradient replay queued 105 scalar copies, eager training three vector copies. The driver recorded no warm allocation or module API calls. Peak device storage was 38.13 MiB in both gradient traces and 24.13 MiB in both eager traces, plus 8 MiB pinned host memory each. Driver events cannot rule out internal pool allocations or compiler work.

The CUDA test selection passed 28 tests, including rollback, checkpoint restoration, and alternating replay and eager updates. Nine timing or lifetime tests were ignored. Concurrent learners on separate streams, long runs, and other model sizes still need measurement.
