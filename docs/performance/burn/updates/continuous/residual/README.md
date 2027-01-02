# Othello Residual Training on HW5

See also the [A16 comparison with identical training records](a16/README.md). It includes all four schedules, a layer-by-layer check of numerical drift and a separate native activation comparison.

The [HW5](../../../../../../crates/bench/measurements/hardware.md) build, `heads91`, completed the 18-update fit in **7.478 ms for Burn and 10.468 ms for JAX** at the median. Only this schedule passed both the clock and library checks across all six pairs. At 32 updates the medians differed by about one microsecond, but four pairs failed the clock check.

Direct convolution took **73% of the time in standard Burn kernels** for the 32-step fit. The largest matrix kernel took another 11%. The 527.1 ms trace contained just 6.0 ms without recorded GPU work. The experiments below changed how Burn executed these operations.

## What Each Fit Includes

All four [training records](../../../../../../crates/bench/measurements/samples.md) (`records.csv`) came from `endgames-14.json`. The [Burn student](../../../../../../crates/burn/examples/othello/training/refit/student.rs) and the [JAX student](../../../../../../crates/bench/compare/python/othello_fit/student.py) used the same initial weights, solver labels, and batches of 32 on the GPU. Each fit restored the weights, reset Adam, and ran the groups in order. At the end of the fit, each worker returned the loss from before every update. The timer stopped after synchronization. Parameter export and the independent check of the first update came later.

| Updates | Group Size | Width | Residual Blocks | Augmentation | Value Batches | Optimal Moves |
| ---: | ---: | ---: | ---: | --- | --- | ---: |
| 2 | 1 | 8 | 1 | None | Roots | 11/32 |
| 12 | 3 | 16 | 1 | None | Separate | 34/64 |
| 18 | 3 | 13 | 2 | Balanced D4 | Roots | 41/64 |
| 32 | 8 | 32 | 2 | D4 | Separate | 34/64 |

The 2- and 18-update schedules use value targets on the policy roots. The [policy check](../../../../../../crates/bench/compare/python/othello_fit/quality_student.py) used a common double precision evaluation without tree search. Both policies chose the same moves on every held-out position in each pair.

Agreement between workers still left room for improvement against the solver. For example, both `heads91` policies made 34 optimal choices in 64 positions after 32 updates. Their mean regret was 0.78125, the difference between the best solver score and the score of the chosen move averaged over all 64 positions. Mean absolute errors against the best score were 0.5718 for the Burn value head and 0.5715 for JAX. Repeated fits of the same record provide no additional training seeds.

## Where Burn Spent Time

Each [Nsight Systems trace](../../../../../../crates/bench/measurements/samples.md) (`profiles.csv`) covers three fits after a 450 ms warmup. The table sums [kernel durations](../../../../../../crates/bench/measurements/samples.md) (`kernels.csv`) in milliseconds per fit. The standard build used direct convolutions. The tuned build added the `autotune` feature to the same source. The `head61` build used cuBLAS for the policy and value heads without bias and left automatic tuning off.

| Build | Updates | Direct Convolution | Transposed Convolution | Matrix | Copies and Slices | Other | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std58` | 12 | 12.04 | 0.61 | 4.45 | 0.68 | 1.47 | 19.25 |
| `tune59` | 12 | 1.24 | 0.00 | 2.63 | 3.91 | 2.09 | 9.87 |
| `head61` | 12 | 12.01 | 0.61 | 0.40 | 0.68 | 1.51 | 15.21 |
| `std58` | 32 | 126.92 | 9.68 | 23.07 | 4.30 | 9.72 | 173.69 |
| `tune59` | 32 | 42.87 | 0.00 | 29.60 | 37.91 | 16.48 | 126.85 |
| `head61` | 32 | 126.58 | 9.66 | 1.44 | 4.29 | 9.76 | 151.72 |

The columns group kernel names. Direct convolution includes work on filter gradients. The matrix column covers `matmul`, `gemm`, and `gemv` after matching explicit convolution names. The tuned traces contain no `conv_transpose2d` symbols. The gradient calculation still runs. Matrix kernels can serve several layers, and the other kernels include `col2im` and split reductions.

For 32 updates, tuning reduced direct convolution time by 84.06 ms per fit. Copy and slice kernels took an extra 33.61 ms. With the cuBLAS heads, matrix kernels took 1.44 ms and direct and transposed convolution together took 89.8% of kernel time. These traces show how work shifted across kernels. The builds changed independently, so the measurements cannot predict the effect of combining them.

## Why the First cuBLAS Capture Failed

Build 60 used cuBLAS heads with the default workspace. CubeCL rejected recordings with six memory nodes for groups of three updates and 16 for groups of eight. Neither recording reached the timing loop. NVIDIA [describes how cuBLAS can insert memory nodes during capture](https://docs.nvidia.com/cuda/cublas/index.html#cuda-graphs-support).

The [product implementation](../../../../../../crates/burn/src/_cube/blas.rs) in `head61` binds the stream first because setting the stream resets the workspace. It then calls [`cublasSetWorkspace`](https://docs.nvidia.com/cuda/cublas/index.html#cublassetworkspace) with a [buffer aligned to 256 bytes](../../../../../../crates/burn/src/_cube/vendor.rs). Both group sizes completed all three fits.

## Packing Convolution Inputs

The first two `cube-dnn` builds requested `IMPLICIT_GEMM` for the forward pass and algorithm 1 for each gradient. The first build, `dnn68`, accepted different input strides in NCHW order. Unsupported operations fell back to Burn. The [packed version](../../../../../../crates/burn/src/_cube/convolution.rs) made the inputs, filters, and incoming gradients contiguous. The two gradient operations shared the packed gradient.

On this HW5, packing removed the remaining direct and transposed Burn convolutions. The 32-step fit spent 36.70 ms less in kernels. The 12-step fit spent 0.40 ms more. Its filter kernel ran 108 times across three fits, up from 72.

| Run | Updates | Implicit | Filter | Data | Split K | Burn Fallback | Other | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dnn68` | 12 | 0.47 | 5.27 | 0.00 | 0.00 | 2.68 | 2.17 | 10.59 |
| `dnn68` | 32 | 4.49 | 31.67 | 0.00 | 0.00 | 19.76 | 10.32 | 66.25 |
| `packed70` | 12 | 0.47 | 7.93 | 0.55 | 0.00 | 0.00 | 2.04 | 10.99 |
| `packed70` | 32 | 4.49 | 0.65 | 5.56 | 9.70 | 0.00 | 9.16 | 29.55 |

The table shows milliseconds per fit. Implicit covers `implicit_convolve_sgemm`. Data covers `dgrad2d_alg1_1`. Filter covers `wgrad_alg1_engine` or, in the last row, `wgrad2d_grouped_direct_kernel`. The 32-step packed trace also contains 384 cuDNN kernels with `stridedB_splitK` in the name. Two filter gradient offset kernels immediately preceded each one. The offset kernels took 0.50 ms per fit and appear under Other alongside scaling, layout changes, and ordinary matrix operations.

## Selecting Convolution Algorithms

The `ranked73` candidate asks cuDNN to rank algorithms for each pass using tensor descriptors. It takes the first successful deterministic choice with default or FMA math. If none qualifies, it keeps the fixed algorithm for that pass. The query does not time trial convolutions. The [stricter selection rule](../../../../../../crates/burn/src/_cube/convolution/library.rs) in revision 80 rejects the cuDNN plan when no choice qualifies. The `ranked73` measurements cover the earlier rule.

The `matched80` build uses that stricter rule and falls back to Burn if the plan fails. Its Rust worker used cuDNN 9.24. The `ranked73` worker used 9.14.0. The library changed alongside the selection rule, so the difference between these rows cannot isolate either change.

| Run | Updates | Implicit | Filter | Data | Winograd | Matrix | Other | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ranked73` | 2 | 0.08 | 0.11 | 0.05 | 0.00 | 0.12 | 0.34 | 0.69 |
| `ranked73` | 12 | 0.07 | 5.50 | 0.00 | 0.76 | 1.10 | 1.63 | 9.05 |
| `ranked73` | 18 | 0.96 | 1.79 | 0.00 | 0.67 | 1.21 | 2.71 | 7.35 |
| `ranked73` | 32 | 0.23 | 0.66 | 0.00 | 7.11 | 7.02 | 7.39 | 22.42 |
| `matched80` | 2 | 0.04 | 0.06 | 0.00 | 0.03 | 0.09 | 0.18 | 0.40 |
| `matched80` | 12 | 0.47 | 1.55 | 0.00 | 0.50 | 0.87 | 1.64 | 5.04 |
| `matched80` | 18 | 0.97 | 0.00 | 0.00 | 2.18 | 2.59 | 2.73 | 8.46 |
| `matched80` | 32 | 0.23 | 0.00 | 0.00 | 7.76 | 7.87 | 7.50 | 23.37 |
| `shared84` | 2 | 0.04 | 0.06 | 0.00 | 0.03 | 0.08 | 0.15 | 0.36 |
| `shared84` | 12 | 0.47 | 1.55 | 0.00 | 0.50 | 0.88 | 1.40 | 4.80 |
| `shared84` | 18 | 0.95 | 0.00 | 0.00 | 2.10 | 2.56 | 2.16 | 7.76 |
| `shared84` | 32 | 0.23 | 0.00 | 0.00 | 7.63 | 7.85 | 5.93 | 21.64 |
| `heads91` | 2 | 0.04 | 0.06 | 0.00 | 0.03 | 0.08 | 0.12 | 0.33 |
| `heads91` | 12 | 0.47 | 1.55 | 0.00 | 0.50 | 0.75 | 1.23 | 4.50 |
| `heads91` | 18 | 0.94 | 0.00 | 0.00 | 2.08 | 2.52 | 1.64 | 7.18 |
| `heads91` | 32 | 0.24 | 0.00 | 0.00 | 7.64 | 7.40 | 5.56 | 20.83 |

Moving from `packed70` to `ranked73` reduced summed kernel durations by 1.94 ms per 12-step fit and 7.14 ms per 32-step fit. Winograd transforms appeared in both traces. A zero in Data means no `dgrad2d_alg1_1` kernel appeared. Other kernels still computed input gradients. These traces alone cannot establish an improvement in elapsed fit time.

## Sharing ReLU across Layers

The `shared84` build extended the [ReLU kernel](../../../../../../crates/burn/src/_network/rectifier.rs) from dense layers to convolution outputs and reused the gradient operation. It kept the convolution plan and runtime settings from `matched80`. The counts cover all three fits. Times are sums of kernel durations in milliseconds per fit. The new activation calls count toward Other above.

| Updates | Kernels in `matched80` | Kernels in `shared84` | New Activation Calls | Before | After | Reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 456 | 414 | 36 | 0.405 | 0.362 | 0.042 |
| 12 | 2,940 | 2,688 | 216 | 5.040 | 4.797 | 0.243 |
| 18 | 6,156 | 5,562 | 540 | 8.460 | 7.765 | 0.695 |
| 32 | 12,384 | 11,328 | 960 | 23.367 | 21.637 | 1.730 |

All reductions use unrounded times. The graphs contained fewer kernels at every size. Graph launch and synchronization counts stayed the same. For two updates the trace still grew from 2.84 to 2.89 ms as gaps between GPU activities increased.

## Selecting Rows for Each Output Head

In `shared84`, Burn evaluated both heads on every row, joined their outputs, and selected the rows and columns that each loss used. In `heads91` the [residual network](../../../../../../crates/burn/src/_residual.rs) runs the convolution layers once and [selects the features for each head](../../../../../../crates/burn/src/_network/heads.rs) before projection. The [loss](../../../../../../crates/burn/src/planning/_batch.rs) receives logits and values separately. This preserves both sets of labels and the initial parameters.

The two schedules that share policy roots needed no slice kernels in `heads91`. The other two kept two slice assignments per update. At 32 updates, slicing fell from 0.671 to 0.202 ms per fit. The total kernel count fell from 11,328 to 10,368 across three fits. The driver recorded the same peak allocation as in `shared84` at each size.

## JAX Convolution Kernels

The JAX traces use the same millisecond unit. The default runs used `wgrad_alg0_engine`. With deterministic operations, the 12-step trace used a grouped filter gradient kernel. The 32-step trace included Winograd filter gradient transforms, which count toward Winograd. A zero in the filter column means the trace lacked a separate filter kernel with one of the listed names.

| Run | Updates | Implicit | Filter | Winograd | Matrix | Other | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std58` | 12 | 0.53 | 0.65 | 0.26 | 0.42 | 1.07 | 2.93 |
| `std58` | 32 | 0.22 | 5.15 | 4.93 | 2.33 | 4.90 | 17.53 |
| `stable61` | 12 | 0.47 | 1.52 | 0.44 | 0.68 | 0.99 | 4.10 |
| `stable61` | 32 | 0.22 | 0.00 | 7.42 | 7.02 | 4.93 | 19.58 |
| `matched80` | 2 | 0.11 | 0.14 | 0.07 | 0.17 | 0.23 | 0.72 |
| `matched80` | 12 | 0.48 | 1.54 | 0.44 | 0.68 | 1.00 | 4.13 |
| `matched80` | 18 | 0.98 | 0.00 | 1.91 | 2.38 | 1.32 | 6.59 |
| `matched80` | 32 | 0.22 | 0.00 | 7.37 | 6.97 | 4.90 | 19.46 |
| `heads91` | 32 | 0.22 | 0.00 | 7.41 | 6.98 | 4.92 | 19.53 |

The [kernel table](../../../../../../crates/bench/measurements/samples.md) (`kernels.csv`) separates Winograd transforms, tile generation, and computation. Generic matrix kernels give no reliable indication of which layer used them. These symbol groups describe this HW5 and software stack. Check the names again on other systems.

## Launches and Memory

Burn launched one graph per group. Three fits took six launches for two updates, 18 for 18 updates, and 12 for the other schedules. All nine 32-step Burn traces recorded 84 refresh kernels outside graphs, six event synchronizations, and one context synchronization. The 12-step `packed70` trace recorded two context synchronizations. Event waits overlapped GPU work. The [transfer counts](../../../../../../crates/bench/measurements/samples.md) (`transfers.csv`) show 12 copies to the host totaling 384 bytes and no uploads per 32-step trace. Each fit requested its losses once.

| Build | Kernels Inside Graphs | Peak Device Allocation in MiB |
| --- | ---: | ---: |
| `std58` | 10,476 | 32.00 |
| `tune59` | 20,556 | 46.00 |
| `head61` | 10,572 | 54.13 |
| `dnn68` | 9,324 | 54.13 |
| `packed70` | 9,708 | 54.13 |
| `ranked73` | 12,012 | 56.13 |
| `matched80` | 12,300 | 56.13 |
| `shared84` | 11,244 | 50.13 |
| `heads91` | 10,284 | 50.13 |

Node traces measure busy time as the union of kernels, copies, and memory fills. The separate 12-step graph trace includes gaps inside each graph, so its busy time stays blank. Driver allocation peaks in the traces and process memory samples in the timing runs have different scopes.

JAX issued 219 graph launches per 32-step trace. The default run issued 4,327 kernel launch calls, `stable61` and `matched80` each issued 6,149, and `heads91` issued 6,146. All ran 2,316 kernels inside graphs. Outside graphs the counts were 4,320 for the default and 6,144 for each deterministic run. Host calls include capture activity. A stream waiting on an event can leave the host free to continue.

Nsight Systems can change dispatch timing. The 32-update JAX traces for `matched80` and `heads91` both recorded 8,460 kernels. GPU busy time across three fits changed from 58.48 to 58.68 ms, while gaps grew from 19.46 to 58.01 ms. The latter trace spanned 116.68 ms or 38.89 ms per fit. The separate timing run had a median of 22.67 ms. These traces lack clock samples. They cannot isolate profiler overhead or explain the change in gaps.

## Setup and Memory in `heads91`

Burn prepared device batches and recorded the CUDA graph during setup. JAX initialized the device, imported the Othello code, and grouped the batches during setup. Its first fit included JIT compilation. The table takes the median of **setup plus the first fit** across six fresh processes per worker. These times in milliseconds exclude process startup, input parsing, warmup, and the later audit. They include work beyond compilation. The [individual measurements](../../../../../../crates/bench/measurements/index.md#burn-continuous-residual) separate loading, setup, capture within setup, and the first fit.

| Updates | Burn Setup and First Fit | JAX Setup and First Fit | Burn GPU MiB | JAX GPU MiB |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1,605.3 | 9,599.3 | 140 | 134 |
| 12 | 1,454.0 | 10,863.6 | 148 | 138 |
| 18 | 1,586.9 | 10,691.3 | 142 | 138 |
| 32 | 1,698.2 | 11,119.4 | 164 | 154 |

GPU memory here is the largest [process sample](../../../../../../crates/device/bench/_isolated.py) after the final synchronized fit and before the weight audit. It includes runtime allocations and can miss transient peaks. At 32 updates, host process peaks reached 560 MiB for Burn and 1,027 MiB for JAX.

The [JAX worker](../../../../../../crates/bench/compare/python/othello_fit/worker.py) now drops references to the original arrays after grouping and releases the previous fit's parameters before the next timed call. Both changes happen outside the individual fit timer. The second falls inside the block that the clock sampler observes. These changes affect which buffers can remain live between fits. JAX still reported the same GPU memory samples as in `shared84`. A sample alone cannot tell whether the allocator reused a buffer.

## Earlier Timing Runs

**All 13 earlier comparisons failed the clock check.** These runs also lack a comparison of the CUDA files that each worker loaded. For example, `ranked73` recorded `libcudnn.so.9.14.0` for Rust and `libcudnn.so.9` for JAX. The latter resolved to 9.24 on this machine. Treat these earlier measurements as diagnostics.

All [paired runs](../../../../../../crates/bench/measurements/samples.md) (`pairs.csv`) used driver 580.82.07 and a 2,200 ms warmup. The medians include every timed fit and use milliseconds.

| Run | Updates | Pairs | Fits per Arm per Pair | Burn Median | JAX Median | Pairs with Gaps | Pairs above 5% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std58` | 12 | 4 | 51 | 19.501 | 5.110 | 1 | 0 |
| `std58` | 32 | 2 | 25 | 173.930 | 20.987 | 1 | 1 |
| `head61` | 12 | 4 | 151 | 15.497 | 5.605 | 1 | 0 |
| `head61` | 32 | 4 | 31 | 152.109 | 21.626 | 3 | 1 |
| `stable61` | 32 | 4 | 31 | 151.462 | 22.584 | 2 | 2 |
| `packed70` | 2 | 4 | 401 | 0.645 | 2.203 | 1 | 3 |
| `packed70` | 12 | 4 | 151 | 11.374 | 4.843 | 1 | 0 |
| `packed70` | 18 | 4 | 101 | 6.920 | 10.387 | 1 | 0 |
| `packed70` | 32 | 4 | 51 | 31.449 | 21.340 | 4 | 0 |
| `ranked73` | 2 | 4 | 401 | 0.640 | 1.988 | 0 | 4 |
| `ranked73` | 12 | 4 | 151 | 9.296 | 5.685 | 2 | 0 |
| `ranked73` | 18 | 4 | 101 | 7.590 | 9.145 | 1 | 0 |
| `ranked73` | 32 | 4 | 51 | 24.074 | 21.080 | 1 | 3 |

A valid window needs a reading on either side of the timed block, at least two readings inside, and gaps of at most 30 ms. The [individual pairs](../../../../../../crates/bench/measurements/index.md#burn-continuous-residual) show 19 pairs with longer gaps. Two lost coverage on both sides. The `clock_issue_counts` column counts each worker separately. Among the 31 pairs with complete coverage, 14 had a clock spread above 5% of the lowest frequency.

The first five runs polled every 15 ms. They retained the reasons and maximum gaps for failed windows but discarded the underlying samples. Their read durations and polling intervals stay blank. The `packed70` and `ranked73` runs polled every 10 ms under the same coverage rule and kept all samples for the exporter to check.

Both builds used identical records, seeds, worker order, and repetition counts for each schedule. Across their seven covered pairs with two updates, clocks ranged from 585 to 690 MHz for JAX and stayed at 1,590 MHz for Burn. With 32 updates, all four `packed70` JAX windows had gaps over 70 ms. For `ranked73`, the three covered pairs had clock spreads of 8.42% to 10.53%. Each build ran separately against JAX. The 18-step Burn median rose from 6.920 to 7.590 ms, while the 32-step median fell from 31.449 to 24.074 ms.

## Timing with Matching CUDA Libraries

These runs used cuDNN 9.24, enabled deterministic XLA operations, and kept the `ranked73` schedules, seeds, and 10 ms polling interval. The `heads91` runs used six pairs per schedule, with each worker starting first three times. The order changed from the earlier four-pair runs even though the seed stayed the same. Each pair had to pass two checks.

- The [CUDA file check](../../../../../../crates/device/bench/_isolated.py) compared file identities for libraries that both workers loaded. It required a common driver and rejected differing files or duplicate copies. Only the library names and verdicts survive in [the archive](../../../../../../crates/bench/measurements/index.md#burn-continuous-residual). Blank fields in earlier runs mean the check never ran.
- The clock check required complete sampling and a spread of at most 5% across the two workers. The runner kept all fits when a pair failed. A single failed pair makes the whole comparison diagnostic.

| Run | Updates | Pairs | Fits per Arm per Pair | Burn Median | JAX Median | Pairs with Gaps | Pairs above 5% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `matched80` | 2 | 4 | 401 | 0.665 | 2.003 | 0 | 4 |
| `matched80` | 12 | 4 | 151 | 5.620 | 5.308 | 2 | 2 |
| `matched80` | 18 | 4 | 101 | 8.692 | 12.908 | 0 | 0 |
| `matched80` | 32 | 4 | 51 | 26.017 | 23.307 | 1 | 2 |
| `shared84` | 2 | 4 | 401 | 0.691 | 2.188 | 0 | 4 |
| `shared84` | 12 | 4 | 151 | 5.172 | 5.649 | 0 | 0 |
| `shared84` | 18 | 4 | 101 | 7.973 | 11.191 | 0 | 0 |
| `shared84` | 32 | 4 | 51 | 23.233 | 22.473 | 3 | 0 |
| `heads91` | 2 | 6 | 401 | 0.634 | 2.064 | 0 | 6 |
| `heads91` | 12 | 6 | 151 | 5.001 | 5.340 | 1 | 2 |
| `heads91` | 18 | 6 | 101 | 7.478 | 10.468 | 0 | 0 |
| `heads91` | 32 | 6 | 51 | 22.671 | 22.672 | 3 | 1 |

All 56 pairs passed the file check. Five `matched80` pairs, nine `shared84` pairs, and eleven `heads91` pairs also passed the clock check. **Four comparisons passed both checks in every pair.** At 18 steps every reading for both workers was 1,590 MHz throughout all three runs. At two updates in `heads91` the JAX readings ranged from 585 to 630 MHz and Burn from 1,245 to 1,590 MHz. With `shared84` at 12 steps the largest spread was 2.91%.

The table below shows those four comparisons. The first two timing columns pool all fits in each run and use milliseconds. The remaining columns divide each Burn time statistic by its JAX counterpart within a pair, then summarize those ratios.

| Run | Updates | Burn P95 | JAX P95 | Range of Median Ratios | Median of Median Ratios | Median of P95 Ratios |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `matched80` | 18 | 10.224 | 17.481 | 0.570 to 0.865 | 0.703 | 0.673 |
| `shared84` | 12 | 6.502 | 8.769 | 0.777 to 1.058 | 0.913 | 0.776 |
| `shared84` | 18 | 9.533 | 23.829 | 0.465 to 0.796 | 0.622 | 0.524 |
| `heads91` | 18 | 8.740 | 16.205 | 0.508 to 0.776 | 0.717 | 0.657 |

Burn took less time at the median in every 18-step pair. One 12-step `shared84` pair favored JAX. At 32 steps all four `shared84` pairs favored JAX, but only one had full clock coverage. The `heads91` medians at 32 steps were nearly equal. Three pairs had gaps and one exceeded the spread limit, so these measurements cannot establish equal performance.

The 18-step `heads91` run had 606 fits per worker but only six process pairs. For six independent pairs, the [paired analysis](../../../../../../crates/device/bench/_regression/paired.py) uses the observed extremes as its 95% sign interval for a single metric. For P95 the ratios ranged from 0.436 to 0.835. The analysis returned no finite interval after accounting for both metrics. Four pairs gave no finite interval even for one metric. The builds ran against JAX separately. These samples cannot isolate the effects of individual changes on elapsed fit time.

The separate `matched80` traces illustrate how the measurements differ. At 18 steps JAX spent 6.59 ms per fit in kernels compared with 8.46 ms for Burn. Across the three fits the trace contained 31.20 ms without recorded GPU activity for JAX and 3.25 ms for Burn. Profiling can change these gaps.

## Repeatability and Agreement

The 32-step runs `head61` and `stable61` used the same Rust binary, record, pair order, and seed of 101608. For `stable61` the only command change was adding `--xla_gpu_deterministic_ops=true` to `XLA_FLAGS` for JAX.

Within a process, each worker compared every warmup and timed loss history with its first fit. Across processes, we took the largest range at any update in the last timed histories. Burn reported zero variation by both measures in all runs. The first two numerical columns below show these measures for JAX. The last three show maximum absolute differences **between Burn and JAX** across pairs.

| Run | Updates | JAX within a Process | JAX across Processes | First Weights | Loss History | Final Weights |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `std58` | 12 | 3.338e-06 | 2.384e-07 | 1.475e-06 | 7.153e-07 | 1.46e-06 |
| `std58` | 32 | 0.00247 | 0.001518 | 4.888e-06 | 0.001568 | 0.002748 |
| `head61` | 12 | 3.099e-06 | 4.768e-07 | 4.284e-07 | 4.768e-07 | 4.247e-07 |
| `head61` | 32 | 0.003841 | 0.001804 | 6.195e-06 | 0.002144 | 0.002763 |
| `stable61` | 32 | 0 | 0 | 3.071e-06 | 0.002258 | 0.002566 |
| `packed70` | 2 | 0 | 0 | 1.536e-07 | 4.768e-07 | 1.543e-07 |
| `packed70` | 12 | 3.338e-06 | 4.768e-07 | 7.153e-07 | 4.768e-07 | 7.041e-07 |
| `packed70` | 18 | 4.768e-07 | 2.384e-07 | 3.297e-07 | 7.153e-07 | 4.75e-07 |
| `packed70` | 32 | 0.003181 | 0.002467 | 4.645e-06 | 0.002119 | 0.002939 |
| `ranked73` | 2 | 0 | 0 | 1.536e-07 | 4.768e-07 | 1.543e-07 |
| `ranked73` | 12 | 3.338e-06 | 2.384e-07 | 4.441e-06 | 9.537e-07 | 1.046e-05 |
| `ranked73` | 18 | 4.768e-07 | 2.384e-07 | 3.316e-07 | 4.768e-07 | 4.694e-07 |
| `ranked73` | 32 | 0.002809 | 0.001958 | 3.681e-06 | 0.001486 | 0.00306 |
| `matched80` | 2 | 0 | 0 | 1.788e-07 | 2.384e-07 | 1.788e-07 |
| `matched80` | 12 | 0 | 0 | 6.676e-06 | 7.153e-07 | 2.9e-05 |
| `matched80` | 18 | 0 | 0 | 5.923e-07 | 7.153e-07 | 6.165e-07 |
| `matched80` | 32 | 0 | 0 | 6.862e-06 | 0.002177 | 0.001833 |
| `shared84` | 2 | 0 | 0 | 1.788e-07 | 2.384e-07 | 1.788e-07 |
| `shared84` | 12 | 0 | 0 | 6.676e-06 | 7.153e-07 | 2.9e-05 |
| `shared84` | 18 | 0 | 0 | 5.923e-07 | 7.153e-07 | 6.165e-07 |
| `shared84` | 32 | 0 | 0 | 6.862e-06 | 0.002177 | 0.001833 |
| `heads91` | 2 | 0 | 0 | 1.788e-07 | 2.384e-07 | 1.788e-07 |
| `heads91` | 12 | 0 | 0 | 3.725e-06 | 4.768e-07 | 1.758e-06 |
| `heads91` | 18 | 0 | 0 | 5.923e-07 | 7.153e-07 | 6.165e-07 |
| `heads91` | 32 | 0 | 0 | 4.925e-06 | 0.0009456 | 0.001819 |

With deterministic operations, the JAX loss histories repeated exactly in this sample. In `stable61` the two workers still differed by 0.002258 in loss before update 27 in all four pairs. In both `matched80` and `shared84` the largest difference over 32 updates was 0.002177 before update 31. The first weight check compares independent runs of one update. The final check compares weights after the full fit.

The exporter checks the saved loss histories directly. For weights it uses the runner's error summaries because the compact reports omit the arrays. For each worker the new reports include SHA-256 digests of the last timed loss history and final weights as little-endian 32-bit floats. The exporter verifies the loss digest and lists distinct hashes for each setting in `pairs.csv`. Across all four schedules, each worker produced identical hashes in `matched80` and `shared84`.

JAX kept those hashes in `heads91` on all four schedules. Burn kept them on the two schedules that share policy roots. On the separate value batches, the first and final weights differed less from JAX than in `shared84`. The largest 32-step loss difference moved to update 28. The relative L2 difference in final weights was 0.001790. The [trajectory audit](audit.md) compares each worker with its timed fit, then tests how the same loss responds to different ReLU derivatives.

## Check the Tables

See [the reproduction commands](reproduce.md) for the input generator, GPU builds, and measurement settings. Run the offline checks from the repository root. Point the `ns` variables at directories of Nsight summaries from [the trace reader](../../../../../../crates/bench/compare/training/control_profile_trace.py). Keep each SQLite export beside its summary. Set the `pa` variables to the directories of combined JSON reports from [the paired runner](../../../../../../crates/bench/compare/python/othello_fit/compare_student.py). Add `--write` to regenerate the tables.

```bash
report=docs/performance/burn/updates/continuous/residual
python3 -BS "$report/test_export.py"
python3 -BS "$report/export.py" --profiles std58 "$ns58" --profiles tune59 "$ns59" \
  --profiles head61 "$ns61" --profiles dnn68 "$ns68" --profiles stable61 "$ns69" \
  --profiles packed70 "$ns70" --profiles ranked73 "$ns73" \
  --profiles matched80 "$ns82" --profiles shared84 "$ns84" --profiles heads91 "$ns91" \
  --pairs std58 "$pa58" --pairs head61 "$pa61/pa61std12.json" \
  --pairs head61 "$pa61/pa61std32.json" --pairs stable61 "$pa61/pa61fix32.json" \
  --pairs packed70 "$pa70" --pairs ranked73 "$pa73" \
  --pairs matched80 "$pa83" --pairs shared84 "$pa84" --pairs heads91 "$pa91" --verify-sqlite
```
