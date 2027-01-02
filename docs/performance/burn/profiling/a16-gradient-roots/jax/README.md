# Matching Burn and JAX Update Groups on the A16

**The scope of the recorded work changed the training result.** Packed gradient replay took 3.72 to 4.67 times as long as the JAX scan on three Double DQN tasks and 1.86 to 2.00 times as long on two DQN tasks. Recording the entire group of Burn updates brought those ratios to 0.89 on Lake and 0.65 on Cliff. Against static JAX on Lake the rolling ratio was 0.93. Only these two tasks received the extra group tests. The [earlier HW5 study](../../../updates/continuous/timing.md) found closer results on the 35-step workload and left four timing comparisons unresolved at a 5% margin.

The [reproduction guide](../../../../../../crates/bench/compare/cubecl/gradient-roots/jax/README.md) uses the [same Rust binaries](../../../../../../crates/bench/measurements/samples.md) (`../programs.csv`) as the [gradient experiment](../README.md), an NVIDIA A16 with driver 580.178.04, two logical CPUs, and JAX 0.12.2. All 160 [process pairs](../../../../../../crates/bench/measurements/index.md#burn-a16-gradient-roots) ran Rust and JAX separately, in seeded order. Training ran first. Each worker timed 51 fits and 101 predictions. Both measurements followed three warmup calls for that operation and at least 500 ms of additional training. All clock comparisons met the 5% endpoint limit.

## Training Boundaries

Double DQN used one group of 35 updates, 17 rows each, hidden width 31, target interval 8, and seed 41. DQN used four groups of eight updates, 128 rows, hidden width 127, target interval 7, and seed 9109. Both sides kept inputs and weights on the GPU. Every group returned all losses and waited for state to finish. Each new fit restarted from identical weights with zero Adam moments. Within a fit the optimizer and target clocks ran across groups.

The gradient worker replays one graph per update and submits Adam separately. The rolling worker records all updates in a group, including Adam and target copies. It uses the packed executable but takes a separate path through Burn's private group recording. JAX compiles a scan for the same group length. For four groups it initializes state once and donates it between calls. For one group XLA includes initialization in the fit. Rolling Rust and the grouped scan both prepare the same four single-precision controls per update before timing. The gradient path computes Adam corrections on the host during the fit. Both workers used single-precision math with strict matrix multiplication settings. JAX used deterministic GPU operations and allocated memory on demand.

The [pooled times](../../../../../../crates/bench/measurements/samples.md) (`timing.csv`) and throughput below are Rust / JAX. Ratios are medians of ten paired block ratios per row. Lower favors Rust. Each [evidence family](../../../../../../crates/bench/measurements/samples.md) (`evidence.csv`) covers both quantiles, both operations, and every task in that invocation. The timing gate uses one-sided sign tests with a Holm correction. The 95% simultaneous sign intervals apply within a family. Passing the separate 5% screen also requires the pooled ratio to stay within 1.05 after removing any one pair.

| Rust Path | Task | JAX Fit | Median Milliseconds | P95 Milliseconds | Rows per Second | Median Ratio | P95 Ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gradient | Lake | Scan 35 | 9.541 / 2.019 | 10.958 / 2.242 | 62,365 / 294,642 | 4.706 | 4.861 |
| Gradient | Cliff | Scan 35 | 10.016 / 2.053 | 12.721 / 2.225 | 59,402 / 289,772 | 4.928 | 5.138 |
| Gradient | Inventory | Scan 35 | 10.183 / 2.116 | 13.739 / 2.222 | 58,433 / 281,213 | 4.846 | 4.820 |
| Packed | Lake | Scan 35 | 9.763 / 2.098 | 10.626 / 2.189 | 60,943 / 283,544 | 4.669 | 4.831 |
| Packed | Cliff | Scan 35 | 9.503 / 2.109 | 10.722 / 2.243 | 62,614 / 282,091 | 4.517 | 4.558 |
| Packed | Inventory | Scan 35 | 7.599 / 2.059 | 8.664 / 2.166 | 78,303 / 288,927 | 3.724 | 3.803 |
| Gradient | Cliff | Scan 8 | 10.318 / 4.187 | 11.310 / 4.492 | 396,973 / 978,201 | 2.451 | 2.386 |
| Gradient | Inventory | Scan 8 | 10.144 / 3.837 | 11.270 / 4.096 | 403,766 / 1,067,606 | 2.611 | 2.545 |
| Packed | Cliff | Scan 8 | 7.039 / 3.796 | 7.718 / 3.951 | 581,937 / 1,078,905 | 1.857 | 1.855 |
| Packed | Inventory | Scan 8 | 7.088 / 3.518 | 10.203 / 4.022 | 577,841 / 1,164,215 | 1.997 | 2.017 |
| Rolling | Lake | Scan 35 | 1.827 / 2.048 | 1.893 / 2.199 | 325,656 / 290,520 | 0.894 | 0.847 |
| Rolling | Cliff | Scan 8 | 2.717 / 4.187 | 2.872 / 4.512 | 1,507,457 / 978,213 | 0.650 | 0.635 |
| Packed | Lake | Static | 7.280 / 1.920 | 9.582 / 2.208 | 81,733 / 309,860 | 3.811 | 3.875 |
| Packed | Lake | Step | 8.259 / 17.203 | 8.773 / 19.217 | 72,046 / 34,587 | 0.481 | 0.452 |
| Rolling | Cliff | Unrolled 8 | 2.603 / 4.655 | 2.658 / 4.840 | 1,573,767 / 879,892 | 0.558 | 0.553 |
| Rolling | Lake | Static | 1.806 / 1.944 | 1.854 / 2.156 | 329,539 / 306,021 | 0.929 | 0.926 |

The Lake step comparison exposes a scalar loss and waits after every update on both sides. That changes the result in favor of Rust. A training loop that can submit 35 updates at once needs a different comparison. Static JAX specializes on target copies and projects only the live successor rows at each update. Its setup plus first fit took 10.601 seconds in the packed comparison, against 0.634 seconds for Rust. This interval excludes process creation, imports, and preparation of the shared replay.

Rolling Rust finished sooner in every pair against both JAX versions on both tasks. The simultaneous median ratio intervals against the scans were 0.862 to 0.915 on Lake and 0.634 to 0.687 on Cliff. Against static JAX on Lake the interval was 0.868 to 0.957, with a P95 ratio interval of 0.791 to 0.952. Against the unrolled scan on Cliff the corresponding intervals were 0.551 to 0.567 and 0.530 to 0.577.

Each comparison pairs one Rust path with JAX. To compare the Rust builds directly use the earlier [paired study](../README.md). In the packed Lake and Cliff runs, five workers took 7.2 to 7.7 ms per fit and fifteen took 9.5 to 10.5 ms. Their service threads received 42 to 120 and 249 to 1,128 time slices respectively during the measured training blocks. The association does not identify a cause. The analysis retains both sets.

## GPU Work and Host Submissions

Each [Nsight Systems trace](../../../../../../crates/bench/measurements/samples.md) (`traces.csv`) spans three fits after 24 warmups in a separate worker. Busy time covers kernels, copies, and memory fills. Tracing graph nodes can change relative latency. Use the separate timing runs for latency.

| Case | Worker | Host Launches | GPU Kernels | Busy Milliseconds | Idle Milliseconds | Loss Downloads |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Lake | Gradient | 1,132 | 2,707 | 5.112 | 30.339 | 105 |
| Lake | Packed | 736 | 3,046 | 5.915 | 24.472 | 105 |
| Lake | Rolling | 12 | 2,427 | 5.197 | 3.616 | 3 |
| Lake | JAX scan | 108 | 2,640 | 4.996 | 2.811 | 3 |
| Cliff | Gradient | 961 | 2,305 | 7.087 | 22.871 | 96 |
| Cliff | Packed | 673 | 2,401 | 7.143 | 18.334 | 96 |
| Cliff | Rolling | 48 | 1,872 | 6.468 | 2.432 | 12 |
| Cliff | JAX scan | 123 | 2,244 | 6.282 | 7.832 | 12 |
| Cliff | JAX unrolled | 15 | 2,112 | 6.187 | 19.680 | 12 |
| Lake | JAX static | 3 | 2,202 | 3.893 | 24.379 | 3 |

The JAX scan rows use the captures paired with rolling replay. Rolling grouped four Adam launches per update into one, refreshed inputs per group, and returned one loss vector per group. No worker uploaded data during the warm fits. Lake downloaded 420 bytes and Cliff 384. The JAX scan also issued 240 and 231 device copies respectively. Rust used kernels for refresh. Copy counters exclude the data moved by those kernels.

Static JAX on Lake projected 461 successor rows per fit while rolling Rust projected 595. Across three fits JAX needed only three graph launches, no graph parameter updates, and 3.893 ms of GPU work. Rust needed 5.198 ms of GPU work. The static JAX trace spanned 28.273 ms despite separate timing at 1.944 ms per fit. This large difference limits what the trace can explain about the smaller end-to-end timing gap.

For Rust, the largest change was the reduction in host launches and idle GPU time. Rolling replay still spent slightly more time on GPU work than the scan. Its explicit synchronization time on Lake rose from 0.053 ms for packed gradients to 5.123 ms as the host waited for submitted work. Summing waits and GPU time would count overlapping intervals twice.

**Fewer launches alone did not predict lower latency.** Unrolling all eight JAX steps on Cliff reduced launch calls from 123 to 15. Calls to `cuGraphExecNodeSetParams` rose from 276 to 1,056 and took 2.033 ms in total, up from 0.611 ms. The CUDA graph launches themselves took 4.021 ms, up from 2.909 ms. Rust recorded no node parameter updates. Device copies increased from 231 to 411. The JAX process medians ranged from 3.790 to 4.340 ms with a scan and 4.583 to 4.735 ms with full unrolling. The two JAX variants ran in separate comparisons. The profiles identify extra work but cannot isolate its contribution to the time difference.

## Inference, Memory, and Numerical Checks

The ten original task comparisons used graph inference for Rust and a compiled JAX forward pass. Both returned predictions to the host. Rust took 31.6 to 46.8 microseconds at the pooled median and JAX took 257.7 to 316.7. The Rust process peak was 422 to 444 MiB and JAX used 889 to 911 MiB. Synchronized GPU residency was 96 MiB for ordinary gradient replay, 110 MiB for packed replay, and 80 MiB for JAX. Rolling replay used 102 MiB on Lake and 98 MiB on Cliff. Static JAX used 86 MiB on Lake. Process GPU samples can miss transient peaks.

The 14 warm traces had no driver allocation or module calls. The [allocator samples](../../../../../../crates/bench/measurements/index.md#burn-a16-gradient-roots) showed no growth in live or reserved bytes between calls 4 and 55 for gradient replay or JAX scans. Burn reserved 30 MiB for ordinary gradients and 44 MiB for packed gradients. JAX reported a 10 MiB pool. Internal allocation counters have different definitions. The [JAX scan compiler logs](../../../../../../crates/bench/measurements/samples.md) (`compilation.csv`) recorded one first-fit compilation for Lake and two for Cliff, then none during warmup or repeats. CubeCL's compiler logging interferes with graph capture, so these traces cannot rule out all internal activity.

The [quality checks](../../../../../../crates/bench/measurements/samples.md) (`quality.csv`) compare predictions, the entire loss sequence, online and target weights, and greedy actions. Both workers checked gradients and used single-precision Adam corrections. The largest absolute gaps were 1.43 × 10⁻⁶ in predictions, 3.34 × 10⁻⁶ in losses, and 8.94 × 10⁻⁸ in weights. Greedy actions and the mean and start scores agreed. Repeating a fit within a worker produced no measured prediction or loss drift.

Each setup covers only one seed and short repeated fits. Continued training, policy stability across seeds, and arbitrary resumed optimizer state remain open. The rolling benchmark owns a private initial model and zero moments. A reusable learner must also accept trained state, preserve parameter identities and leave the learner unchanged if any update fails.
