# What Still Costs Time in a Recorded Fit?

With the [grouped optimizer](adam.md) Burn issued fewer kernels than the default JAX scan on both wide tasks. **The GPU still spent more time executing Burn's kernels.** Two tests narrow down the remaining gap. One changes how JAX evaluates terminal rows. The other asks the matrix library to produce bias gradients alongside weight gradients.

## Compare the Same Replay

These [HW5 traces](../../../../crates/bench/measurements/samples.md) (`../traces.csv`) use two logical CPUs, seed 41, Double DQN, and a target refresh every eight updates. Each worker warmed up with 115 fits. Each row below covers all three subsequent fits of 128 updates with 63 rows and 95 hidden units. Both workers used resident inputs, fit boundaries, and the same initial weights. Each returned three loss vectors totaling 1,536 bytes without uploading inputs during capture.

| Trace | Padded Rows per Fit in JAX | Kernels | Matrix Kernels | GPU Busy in Milliseconds | GPU Span in Milliseconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| `safe-wide`, lake | | 8,700 | 3,366 | 30.84 | 36.65 |
| `match-lake` | 1,878 | 9,615 | 2,688 | 24.82 | 32.46 |
| `safe-cliff` | | 8,700 | 3,366 | 32.47 | 35.70 |
| `match-cliff` | 54 | 9,615 | 2,688 | 25.74 | 32.89 |
| `compact-cliff` | 54 | 9,615 | 2,688 | 25.74 | 31.73 |
| `power-cliff` | 54 | 9,615 | 2,688 | 25.68 | 31.39 |
| `static-cliff` | 0 | 6,624 | 1,920 | 27.80 | 169.83 |

The [row check](../../../../crates/bench/compare/training/control_profile_checks.py) derives successor sizes from the replay and JAX options before compilation. A row with zero discount needs no successor. Both Double DQN branches use the same input, counted once. Lake had 6,186 live rows and cliff had 8,010. The replay digests start with `1af734fd1c7e` and `91c75f95cb84` respectively.

Cliff still reaches 63 live rows in at least one step. Compacting each step before a rectangular scan leaves all 54 padding rows in place. Changing only the Adam power calculation had little effect on these counts. Static expansion removes the padding and many kernels. The static trace also includes large host gaps and a clock drop from 1,590 to 825 MHz. Use the [paired measurements](../../../../crates/bench/measurements/samples.md) (`../control.csv`) for latency. A profiled span includes waiting, and different matrix kernels can perform different amounts of work.

To repeat, run the [node check](adam.md#repeat-the-protocol) on lake and cliff. Compare its output with a second run that adds `--jax`. On cliff, try `--jax-compact`, `--jax-powi`, and `--jax-static --jax-compact` separately. Keep a distinct output path for each. Check `replay_sha256` and `jax_successor_rows`.

## Does the Matrix Library Remove a Reduction?

The experimental build `5ca8758fe057` requested [the BGRADA epilogue in `cuBLASLt`](https://docs.nvidia.com/cuda/cublas/index.html#cublasltepilogue-t) for a projection with both parameter gradients. In column-major notation it formed `dWᵀ = dYᵀ X` and summed the first operand across examples for `db`. Both outputs were fresh. The tests covered incompatible layouts, submission failures affecting both outputs, different streams, and graph replay.

**Each update still ran two bias reductions.** On [HW5](../../../../crates/bench/measurements/hardware.md) the vendor library replaced two `reduce_kernel` calls with two `globalKernelBgradAB_v1` calls. In the one-row trace, each of 770 outer products also changed from `gemmk1_kernel` to a larger `volta_sgemm_128x64_nt` kernel.

| Trace Pair | Fits × Updates | Rows × Hidden | Kernels in Either Trace | GPU Busy in ms (Ordinary / BGRADA) |
| --- | ---: | ---: | ---: | ---: |
| `safe-wide` / `bg-wide` | 3 × 128 | 63 × 95 | 8,700 | 30.84 / 29.74 |
| `safe-cliff` / `bg-cliff` | 3 × 128 | 63 × 95 | 8,700 | 32.47 / 31.81 |
| `safe-small` / `bg-small` | 11 × 35 | 17 × 31 | 8,008 | 20.14 / 19.75 |
| `safe-one` / `bg-one` | 11 × 35 | 1 × 7 | 6,853 | 13.01 / 15.34 |

A separate [timing run](../../../../crates/bench/measurements/samples.md) (`../ab.csv`), `bg-safe-wide`, paired this build with `708746ff9f56`. It used the [wide protocol](adam.md#repeat-the-protocol), including 10 fresh process pairs per task. All clock endpoints matched within 5%. The paired median ratios on lake, cliff, and inventory were 0.964, 0.984, and 0.967. The corresponding P95 ratios were 0.966, 0.984, and 0.967. The largest absolute Q gap was below 0.00000287. All three policies had the same reported mean and start values.

The one-row trace gives a reason to keep the experimental epilogue out of the general path. The wide timing run alone cannot establish a speedup elsewhere. With a single example the bias derivative needs no summation at all.

## Remove Work Shared by Several Learning Rules

The [dense projection](../../../../crates/burn/src/_network/dense/cube.rs) can reshape the incoming gradient of a single example to a bias vector. The row already holds the whole derivative. The current implementation restricts reuse to contiguous f32 rows without tiling, on the submitting stream, in a buffer of exactly one row. This matters when two uses of the same bias accumulate gradients. Expanded views can share one element across the row. Burn still handles those reductions. A view can retain a negative zero that an accumulation starting at positive zero would lose.

The [mean row derivative](../../../../crates/burn/src/_loss/rows.rs) works for selected Huber and categorical losses. The [kernel](../../../../crates/burn/src/_loss/cube.rs) computes `slope × (incoming × reciprocal_count)` with the same scalar rounding as Burn. Changing the multiplication order changes results on ordinary f32 inputs. Forward means still use Burn. Unreduced rows can have different weights, so those keep their separate multiplication. The new kernel writes fresh storage and may prevent in-place reuse. Check memory on workloads with large output vectors.

Two [separate trials](../../../../crates/bench/measurements/samples.md) (`../ab.csv`) used `708746ff9f56` as the reference. Each used 10 new process pairs per task with matching clocks, the same order seed, and the [fixed fit protocol](adam.md#repeat-the-protocol). `view-ab-one` used `c6c4dc0f5d89` with 79 fits per worker. That prototype checked the stream and shape before the additional layout checks. `wgt-safe-wide` used `d5cf7866544e` with 29 fits per worker. Each row reports the median of within-pair ratios. Rates come from pooled median latency.

| Trial | Task | Median Ratio | P95 Ratio | Transitions per Second (Trial / Reference) |
| --- | --- | ---: | ---: | ---: |
| Single row | Lake | 0.898 | 0.874 | 34,095 / 30,539 |
| Single row | Cliff | 0.899 | 0.905 | 31,049 / 27,777 |
| Single row | Inventory | 0.900 | 0.905 | 31,583 / 28,315 |
| Mean gradient | Lake | 0.967 | 0.967 | 871,875 / 842,674 |
| Mean gradient | Cliff | 0.981 | 0.980 | 779,002 / 763,845 |
| Mean gradient | Inventory | 0.973 | 0.973 | 846,358 / 823,465 |

Both trials agreed exactly with the reference on the recorded Q values, losses, and weights. Peak sampled device residency stayed within 2 MiB of the reference in all six training comparisons. Peak RSS rose from 377 to 390 MiB in the inventory mean-gradient run. The P95 interval for single-row cliff extended to 1.291. A short run can miss tail regressions.

The `view-one` trace dropped all 770 bias reductions in 385 updates. Kernels fell from 6,853 to 6,083 and device busy time fell from 13.01 to 11.67 ms. The `wgt-wide` and `wgt-cliff` traces each replaced 384 scalar multiplications and 384 tensor multiplications with 384 `weighted_slope_` launches. Total kernels fell from 8,700 to 8,316. The single-row control `wgt-one` kept all 6,853 kernels.

## Inspect the Compiled Fit

The CUDA traces count seven matrix products per update in the JAX scan. Inspect the optimized XLA program for the same resident fit to see why. The [profile tool](../../../../crates/bench/compare/training/control_profile.py) asks the worker to compile the same function with the same arguments as training. It records the module digest and the replay digest separately. This mode measures no times. Use a fresh output prefix for each task.

```sh
for task in lake cliff
do
    prefix="$target/scan-$task"
    python3 crates/bench/compare/training/control_profile.py --program "$target/cube-lt" \
        --jax --hlo --workers 2 --task "$task" --seed 41 --method double \
        --engine graph --inference graph --boundary fit --steps 128 --batch 63 \
        --hidden 95 --sync 8 --output "$prefix" > "$prefix.json"
    grep -E 'concatenate\(|custom_call_target="__cublas' "$prefix.hlo"
done
```

On HW5 with JAX 0.12.2, lake and cliff each had seven `cuBLASLt` calls in the loop. The first projection for the two successor networks uses the same input. XLA joined their weights across columns, producing a result with 63 rows and 190 columns. For the final online projection, XLA combined two sets of hidden activations into 126 rows of 95 features and produced 126 rows of four scores. Two other projections and three backward products complete the seven calls. These shapes describe the two inspected programs. A one-row inventory fit had no matches for the same cuBLAS pattern.

In this build Burn handles the two online inputs separately and packs only live successors. The [follow-up](joint.md) tests sharing an online projection. In a fit with 128 updates and a refresh every eight, 15 updates reuse the preceding target refresh. All updates have live rows. The count for three fits is `3 × (9 × 128 − 2 × 15) = 3,366` matrix launches. The JAX count is `3 × 7 × 128 = 2,688`. Whole-graph replay lowers submission cost but retains the individual products.

## Repeat the Comparison After Both Gradient Changes

[Training results](../../../../crates/bench/measurements/samples.md) (`../control.csv`) for `9704ada59251` combine the guarded single-row view, the mean gradient, and grouped Adam. Each trial followed the [same timing protocol](adam.md#repeat-the-protocol) with the default JAX scan. The wide fit used 128 steps at 63 × 95 and 10 fresh pairs per task. The single-row fit used 35 steps at 1 × 7 and 12 pairs. All 66 clock pairs matched within 5%. The median and P95 columns are median paired ratios of Rust to JAX latency. Throughput uses each worker's pooled median. Memory columns show Rust / JAX in MiB.

| Trial | Task | Median | P95 | Transitions per Second | Peak RSS | Sampled GPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `combo-jax-wide` | Lake | 1.023 | 1.012 | 870,572 / 892,276 | 376 / 789 | 158 / 376 |
| | Cliff | 1.103 | 1.086 | 779,326 / 858,410 | 371 / 788 | 158 / 380 |
| | Inventory | 1.002 | 0.970 | 845,702 / 846,636 | 376 / 787 | 158 / 376 |
| `combo-jax-one` | Lake | 0.666 | 0.646 | 34,027 / 22,624 | 346 / 771 | 142 / 376 |
| | Cliff | 0.683 | 0.663 | 30,985 / 21,054 | 354 / 769 | 142 / 376 |
| | Inventory | 0.831 | 0.781 | 31,594 / 26,136 | 346 / 772 | 142 / 376 |

The wide median regressions on lake and cliff survived Holm correction (adjusted p = 0.01172 each). No P95 regression passed that test. Inference median ratios ranged from 0.080 to 0.085 and P95 ratios from 0.099 to 0.113. These calls predict on a small fixed resident input after training. At seed 41 the largest absolute gaps were below 0.000058 for Q, 0.0000058 for loss and 0.0000043 for weights. Reported mean and start values matched in every case.

The [warm traces](../../../../crates/bench/measurements/samples.md) (`../traces.csv`) for `combo-wide` and `combo-cliff` each show 8,316 launches inside three replays. GPU busy times were 29.87 and 31.73 ms. The profiler saw no driver allocations or input uploads during either capture. Each returned 1,536 bytes in three downloads. This narrows the remaining wide gap to work within the recorded fits and the cost of running them.

## Check Thirty Policies Across Three Tasks

The [quality records](../../../../crates/bench/measurements/index.md#burn-precision) for `combo-quality` and `combo-powi` repeat the [Adam power experiment](../replay.md#check-the-policy-after-128-steps) with the combined build. Both runs used the same Rust binary, JAX worker, CUDA libraries, and replay digests on all 30 fits. The recorded Rust losses, Q values, and policy metrics were identical across runs. The only change was `--jax-powi` on the second run. Use the wide fit above with `--seed 76200 76201 76202 76203 76204 76205 76206 76207 76208 76209 --policy-gate --blocks 1 --warmup 2 --repeat 2 --infer-repeat 2`. Omit the timing gate, minimum warmup time, and preconditioning.

| JAX Powers | Maximum Q Gap | Maximum Loss Gap | Maximum Weight Gap | Changed Actions |
| --- | ---: | ---: | ---: | ---: |
| Native | 0.009993 | 0.000493 | 0.035201 | 0 |
| Integer | 0.000003815 | 0.000004769 | 0.000000626 | 0 |

The bounds round upward. Both engines repeated the same losses and Q values within each run. All 30 policies agreed on mean and start returns. Inventory seed 76203 again produced the largest native gaps. Its maximum weight difference fell from 0.03520049 to 0.000000179 when the powers matched. This sensitivity survives changes to the projection and optimizer kernels. The measurements cover 128 updates and give no guarantee about longer training or new initializations.
