# Sharing the Online Projection in Double DQN

On an NVIDIA A16, sharing the online network's forward pass reduced the median time of a continuing 35-update group from **1.911 to 1.635 ms**. JAX still reached **1.517 ms**. The original three projections, two online and one target, became two. The target network, bootstrap rule, gradients, Adam state, and target refresh schedule stayed the same.

For short runs with a fresh optimizer, see the [paired fit controls](controls/README.md) and [kernel profiles](profile/README.md). In the three broad 16-update fits the shared prefix reduced the paired median by 4.5% to 6.2% relative to JAX. The continuing workload below still favors JAX. These comparisons use different batch sizes, update counts, and state lifetimes.

## Continuing Lake Training

This [comparison](../../../../../../crates/bench/measurements/index.md#burn-a16-live-layouts) repeats the [resident Lake experiment](../README.md#starting-with-a-trained-learner) with a fresh process for every arm in every block. Each of six possible orders occurs twice. Each worker trains two ordinary updates, warms up eight groups, times 64 groups, and then performs one ordinary update. These groups advance the same learner through 2,523 updates. They do not reset to a saved state. JAX uses the default XLA settings and scan unroll four. Both sides transfer controls and return losses within the measured boundary.

| Implementation | P50 in Milliseconds | P95 in Milliseconds | Updates per Second | Peak Host RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| Separate online passes | 1.911 | 1.956 | 18,264 | 504.7 |
| Shared pass and input prefix | 1.635 | 1.681 | 21,374 | 504.5 |
| JAX | 1.517 | 1.591 | 22,963 | 1,107.2 |

Each entry is the median of 12 process statistics. Throughput divides all timed updates by elapsed group time. RSS includes initialization and compilation in each process. The [paired ratios](../../../../../../crates/bench/compare/cubecl/optimizer-state/live/layouts/report.py) take a median after dividing within blocks. Their individual 95% sign intervals describe this panel only.

- Shared / separate was 0.861 [0.848, 0.864] for P50 and 0.857 [0.845, 0.879] for P95.
- JAX / shared was 0.923 [0.910, 0.948] for P50 and 0.950 [0.908, 1.028] for P95. JAX had the lower median in all 12 blocks. The P95 comparison remains uncertain.

The Rust workers matched the original Rust trajectory bit for bit. All JAX workers passed the checks on individual values despite producing eight distinct trajectories. The largest absolute deviations were below 1.4 × 10⁻⁸ in loss, 4.8 × 10⁻⁷ in parameters, and 8 × 10⁻⁸ in Q. No greedy action changed. These results say nothing about the separate [Cliff instability](../README.md#independent-processes-and-policy-quality).

## Which Work Disappeared

Double DQN trains on the current state, chooses a successor action with the online network, and scores that action with the target network. Only current rows need gradients. The shared projection processes current and successor rows together. It retains the current prefix for the backward pass. The selector reads the second half directly, keeping the original legal mask and tie order. The target projection still uses its own weights. Ordinary DQN does not need the extra selector.

The table uses [Nsight Systems exports](../../../../../../crates/bench/measurements/index.md#burn-a16-live-layouts) from separate profiled runs. Each row covers 64 measured groups on the same task. Counts and durations are per group. The matrix column sums durations of symbols containing `sgemm` or `gemm_fusion`. The slice column counts only the Rust `slice_kernel_e_f32` kernel. Graph events include copies inside the graph and omit work outside it, including five Rust `refresh_kernel` calls per group. Busy time is the union of GPU activity including copies in the loss-to-loss window under node tracing. Tracing itself changes the durations.

| Arm | Graph Launches | Graph Events | Matrix Calls | Slice Kernels | Matrix Time in Microseconds | Busy Time in Microseconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| separate | 1 | 806 | 315 | 0 | 1,009.3 | 1,736.1 |
| joined | 1 | 771 | 245 | 70 | 789.4 | 1,562.1 |
| rows | 1 | 841 | 245 | 140 | 781.0 | 1,634.8 |
| mapped | 1 | 701 | 245 | 0 | 791.5 | 1,480.6 |
| alias | 1 | 701 | 245 | 0 | 790.5 | 1,479.2 |
| jax4 | 10 | 808 | 245 | n/a | 321.6 | 978.9 |

The graph and node traces use separate processes. Their times cannot be added. The profiled kernels cover different work across libraries. The Rust matrix subtotal omits `globalKernel` and `splitKreduce_kernel`, which together account for another 133.9 µs in the shared arm. The JAX matrix symbols can include other operations. JAX also ran 16 `loop_slice_fusion_1` kernels and 70 device copies per group. Comparing matrix subtotals alone cannot measure a library speedup. Counting launches alone would give the wrong ordering. All arms still upload 560 bytes of controls and download 140 bytes of losses per group. There was no observed graph construction, module load, or device allocation in these steady-state windows.

## Controlled Changes

The [reproduction steps](../../../../../../crates/bench/compare/cubecl/optimizer-state/live/layouts/README.md) use the same frozen optimizer experiment in every Rust arm. Each row below refers to its own panel and its own pair of workers. Values below one favor the numerator.

| Change | Ratio | P50 | P95 |
| --- | --- | ---: | ---: |
| [Join online predictions](../../../../../../crates/bench/measurements/index.md#burn-a16-live-layouts) | joined / separate | 0.913 | 0.919 |
| [Extract rows with slices](../../../../../../crates/bench/measurements/index.md#burn-a16-live-layouts) | joined / rows | 0.963 | 0.960 |
| [Allow standard f32 computation](../../../../../../crates/bench/measurements/index.md#burn-a16-live-layouts) | fp32 / joined | 1.015 | 1.004 |
| [Reuse current rows and read the successor offset](../../../../../../crates/bench/measurements/index.md#burn-a16-live-layouts) | joined / mapped | 1.054 | 1.036 |
| [Reuse the current input prefix](../../../../../../crates/bench/measurements/index.md#burn-a16-live-layouts) | mapped / alias | 1.011 | 0.997 |

More slice operations consumed some of the gain from merging projections. The mapped arm reused the original current rows for the backward pass and passed an offset to the selector. Together these changes removed the two slice kernels per update. Reusing the current prefix reduced the logical number of feature rows per resident batch from four to three. The last panel's intervals include one for both latency statistics. It provides no evidence of a further speedup or a reduction in process peak memory. The precision control changed three cuBLAS descriptors and showed no clear benefit.

## A Workspace That Failed the Training Check

A separate [workspace patch](../../../../../../crates/bench/compare/cubecl/optimizer-state/live/layouts/ws.patch) offered the linear projections the same stream's 4 MiB of scratch storage. A workspace preference can change which algorithms the [`cuBLASLt` heuristic](https://docs.nvidia.com/cuda/cublas/index.html) considers. This trial changed the arithmetic observed by the learner.

The [trajectory comparison](../../../../../../crates/bench/measurements/samples.md) (`drift.json`) found identical inputs and initial snapshots. On Lake the first changed loss bit appeared at update 5. All differences stayed within tolerance. On Cliff the first change was at update 18. Loss first exceeded tolerance at update 390 and failed at 130 updates. The maximum absolute online weight gap was 0.01823 at the end of grouped training and 0.01874 after the ordinary handoff. Only the online snapshot at the end of the group changed the greedy action at state 17. The target snapshot and the next online snapshot both retained the reference actions. The first failing loss coincides with the earlier JAX failure. This comparison alone cannot identify the same activation or establish the same cause. The workspace change stays out of the learner.

## Additional Fresh Fits

A [separate comparison on three more shapes](shapes/README.md) paired the shared prefix and published optimizer with JAX for 17, 24, and 35 updates. Across nine task and shape combinations, Rust took 16.9% to 51.1% less time for the median fresh fit. Each fit began with the initial model and new optimizer state.
