# Supervised CUDA Activity on NVIDIA A16

A [later comparison](guard/README.md) used packed inputs and checked each gradient inside Adam. The six captures isolate the removal of one graph kernel per update. They keep the number of host submissions unchanged.

Three workloads used the same Burn executable for ordinary updates, gradient replay, and replay of eight complete updates at a time. Across 32 updates, gradient replay used 32 graph launches and 160 direct kernel launches. The eight-update sequence used four graph launches and 16 direct launches. It also ran fewer kernels than gradient replay on all three workloads.

These are single Nsight Systems captures. Profiling can change host delays and GPU scheduling. Use the [separate paired measurements](../archive/gpu/README.md) for latency and throughput. The sequence timing run shared the fixture hashes with these captures but used a different executable.

## Capture Boundary

The [controller](../capture.py) ran four fresh worker processes in order for each case. The [Burn worker](../../../../../burn/bench/supervised.rs) used `fit_prepared` for eager, `CudaUpdate::fit` for gradient, and [`Sequence::finish`](../../../../../burn/src/_capture/groups/sequence.rs) for sequence. The [JAX worker](../jax_peer.py) used one compiled scan on the eager worker's export. The controller checked the same fixture hash across modes.

Each worker completed two requests of three warmup fits each. A seventh fit started from the original weights and fresh Adam state. The worker completed a prefix update, started the CUDA profiler, ran updates 2 through 33, read all 32 losses, and waited for the final state. It stopped profiling before exporting parameters and scoring 512 held-out examples. The [profiler settings](../../control_profiling.py) requested individual CUDA graph nodes and memory events. The controller checked for negative starts and reversed intervals in the kernel, copy, and fill records before saving summaries.

The three [fixtures](../README.md#run) cover hard classification with batch 17, regression with batch 128, and soft classification with batch 1. They use seed 41, a learning rate of 0.004, and 16 cyclic batches. The controller used logical CPUs 0 and 1. The A16 driver was 580.178.04, JAX was 0.12.2, and Nsight Systems was 2026.5.2.448-265239295993v0.

## Launches and Device Activity

Direct and Graphs count kernel and graph launch API calls. Graph Kernels counts executions carrying a graph node identifier. All Kernels includes these executions. The JAX scan issued 33 graph launches in each range. A scan call can submit multiple graphs. D2D gives the number and total bytes of device-to-device copies.

Busy measures the union of kernel and transfer intervals in milliseconds. Gaps gives the uncovered milliseconds between the first and last device activities. The [trace reader](../../control_profile_trace.py) counts overlapping activity once in this union. The summaries cannot attribute a gap to a specific host operation. The profiler collected no clock samples.

| Case | Mode | Direct | Graphs | Graph Kernels | All Kernels | D2D Copies / Bytes | Busy | Gaps | Device MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | eager | 641 | 0 | 0 | 641 | 0 / 0 | 1.216 | 7.458 | 16.126 |
| ce-odd | gradient | 160 | 32 | 544 | 704 | 0 / 0 | 1.277 | 5.150 | 30.126 |
| ce-odd | sequence | 16 | 4 | 548 | 564 | 0 / 0 | 1.108 | 0.457 | 44.126 |
| ce-odd | JAX | 1 | 33 | 545 | 546 | 45 / 10088 | 0.778 | 0.528 | 138.126 |
| mse-wide | eager | 641 | 0 | 0 | 641 | 0 / 0 | 1.565 | 7.214 | 16.126 |
| mse-wide | gradient | 160 | 32 | 544 | 704 | 0 / 0 | 1.621 | 5.139 | 30.126 |
| mse-wide | sequence | 16 | 4 | 548 | 564 | 0 / 0 | 1.457 | 0.409 | 44.126 |
| mse-wide | JAX | 1 | 33 | 481 | 482 | 13 / 63076 | 1.049 | 0.440 | 138.126 |
| soft-tiny | eager | 513 | 0 | 0 | 513 | 0 / 0 | 0.698 | 6.197 | 16.126 |
| soft-tiny | gradient | 160 | 32 | 416 | 576 | 0 / 0 | 0.769 | 5.351 | 30.126 |
| soft-tiny | sequence | 16 | 4 | 420 | 436 | 0 / 0 | 0.606 | 0.687 | 44.126 |
| soft-tiny | JAX | 1 | 33 | 449 | 450 | 77 / 12264 | 0.656 | 0.565 | 66.000 |

Device MiB reports the peak balance for the `device` category in the driver's memory events. Every range had zero allocation or free calls in the CUDA API group, yet the memory events showed positive balances. The event history can reflect allocations that already existed at capture start. It excludes internal pool reuse and cannot establish the process footprint or the amount of new storage needed by a fit.

## Synchronization and Transfers

These counts held for every workload. Each Burn range had one context synchronization and two event synchronizations. Each JAX range had one context synchronization and three stream waits on events. A stream wait orders device work and can return to the host before that work completes. The API counts and the separate CUPTI synchronization records describe overlapping work. The [replay width timelines](windows/README.md) place the context synchronization after the profiler stop call in all 12 of those exports. Aggregate counts alone cannot locate this call within a training step.

| Mode | Sync APIs | Host Functions | D2H Copies | Refresh Kernels | Step Kernels |
| --- | ---: | ---: | ---: | ---: | ---: |
| eager | 3 | 0 | 1 | 0 | 128 |
| gradient | 3 | 0 | 32 | 32 | 128 |
| sequence | 3 | 0 | 4 | 16 | 32 |
| JAX | 4 | 3 | 1 | 0 | 0 |

Every range transferred 128 bytes from device to host (D2H), consistent with 32 f32 losses. A single completion point allowed several physical copies. The traces showed no host-to-device copies. Host Functions counts `cuLaunchHostFunc` calls. Refresh and Step count symbols starting with [`refresh_kernel_`](../../../../../burn/src/_cube/refresh.rs) and [`step_kernel_`](../../../../../burn/src/_adam/cube.rs). The sequence used the grouped Adam kernel. JAX uses different names, so a zero here says nothing about its optimizer work.

No range contained a module load, unload, or link API in the reader's module group. Setup, initial compilation, and graph recording can occur before this boundary. The capture gives no compiler timing.

## Matrix Products and Reductions

Each cell gives kernel executions / summed milliseconds for a symbol prefix. In column order the prefixes are `ampere_sgemm`, `gemm_fusion`, `reduce_kernel`, and `refresh_kernel`. The reduction column excludes separately named kernels such as `splitKreduce_kernel`. The single-row case used different matrix and fusion names.

| Case | Sequence SGEMM | JAX GEMM Fusion | Sequence Reduction | Sequence Refresh |
| --- | ---: | ---: | ---: | ---: |
| ce-odd | 160 / 0.531 | 160 / 0.204 | 96 / 0.156 | 16 / 0.027 |
| mse-wide | 160 / 0.695 | 160 / 0.479 | 128 / 0.354 | 16 / 0.033 |

The two larger batches had equal counts for the two matrix prefixes. On both workloads, the sequence spent more recorded kernel time in matrix products and reductions than in refreshes. A useful follow-up would vary the matrix implementation while holding replay width and completion fixed. Fused computations may include different work, so the differences in these sums cannot predict the result.

## Numerical Checks

All nine Burn comparisons passed the [short check](../_review.py). The three Burn modes produced identical saved comparison summaries within each case. The table gives maximum absolute differences from JAX for 33 losses including the prefix, final parameters, and final held-out scores. The comparison uses `5e-6 + 5e-5 × abs(reference)` per value. Both classification cases agreed on every predicted label.

| Case | Loss Gap | Parameter Gap | Score Gap | Changed Labels |
| --- | ---: | ---: | ---: | ---: |
| ce-odd | 1.01328e-06 | 4.76837e-07 | 5.72205e-06 | 0 |
| mse-wide | 6.10948e-07 | 3.72529e-07 | 4.17233e-06 | - |
| soft-tiny | 2.6226e-06 | 3.57628e-07 | 3.45707e-06 | 0 |

The archive contains the loss vectors and the recorded first-loss verdict. It retains gap summaries for parameters and scores. The underlying tensors, first-batch inputs, and individual profiler events are absent. The offline check can recompute loss differences and verify consistency of the recorded summaries. It cannot rerun dense comparisons, reconstruct event order, or test 129 updates. The [separate wide classification check](../archive/gpu/README.md#failed-checks-at-129-updates) illustrates that longer trajectories can diverge.

## Verify Offline

Run the [reader](review.py) with the Python standard library from the repository root.

```sh
folder=crates/bench/compare/training/supervised
python3 -BS "$folder/profiling/review.py"
```

The first line of the [compressed JSON Lines file](../../../../measurements/index.md#supervised-profiling) stores the profiler version, worker file names, and SHA-256 digests. The other three lines preserve the original `profile.json` bytes in table order. The SHA-256 digest of the decompressed file is `6462cc06c279c092ffaca0342ec1cbe4b4005dfc0c5f85aff6fcbecd3c157e33`. The reader checks this digest, each report hash, execution settings, API and kernel totals, loss comparisons, and all four tables. It checks the two worker identities in the reports against the manifest. The archive omits executables and source files.

With the original directory, append `--raw "$directory"` to compare the three reports, `workers`, and `nsys.txt`. Add `--create` to rebuild a missing archive with the gzip timestamp set to zero. The stored copy used Python 3.12.12 and `zlib` 1.3.1. Other compressors can produce different bytes for the same content. The original manifest includes local paths. The archive retains its digest and strips directories from each entry.

## Collect Another Set

On an A16 host with Nsight Systems and the [comparison environment](../README.md#run), set `worker` to the release supervised executable built with `--no-default-features --features profile-rolling,cube-blas`. The profiled executable `ml4` had SHA-256 `cda2dc7f2d6dcc09f39515bdae3f8c5cbf7edff04ea8fc7926eadcbb07460e4c`. Use a new output directory for each case. The reader above verifies the archived run.

```sh
folder=crates/bench/compare/training/supervised
py=crates/bench/compare/.venv/bin/python3
"$py" -B "$folder/capture.py" "$worker" ce odd ce-odd --width 8 --seed 41
"$py" -B "$folder/capture.py" "$worker" mse wide mse-wide --width 8 --seed 41
"$py" -B "$folder/capture.py" "$worker" soft tiny soft-tiny --width 8 --seed 41
```
