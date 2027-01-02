# Vendor Epilogues for Dense Layers

The optional `cube-lt` feature reduced median training time by **5.3% to 6.9%** against `cube-blas` on three [HW5](../../../../crates/bench/measurements/hardware.md) tasks. JAX still trained faster on all three. A separate investigation traced most of the extra host memory to two copies of one shared library.

## What Runs on the Device

The [projection](../../../../crates/burn/src/_cube/blas/affine.rs) requests bias or bias and ReLU from `cuBLASLt` when the eager CUDA backend supplies compatible F32 matrices. It uses pedantic compute, the actual pitch and alignment of each view, and zero workspace. The [service](../../../../crates/burn/src/_cube/blas.rs) keeps the input streams pinned through submission. Each request uses the current stream and fresh pointers. The same operation can serve feature extraction, prediction, and training.

The original path handles unsupported layouts or a missing algorithm before launch. After a launch attempt the service reports errors through the destination. Repeating an operation with a possibly incomplete write could hide a failure. The [strict test](../../../../crates/bench/compare/cubecl/README.md#use-the-public-cuda-service-with-unmodified-dependencies) requires both epilogues. It passed separately on HW5 after 238 regular tests passed and nine were skipped.

## Compare Fixed Fits

The [paired experiment](../../../../crates/bench/measurements/samples.md) (`../ab.csv`) used program `b4a31c595c28` against `b637e3b40391` in `lt-wide-base`. A second run, `ltv-jax-wide` in the [JAX comparison](../../../../crates/bench/measurements/samples.md) (`../control.csv`), used `334eaf0fd98c` with the stream guard held through submission. Each trial used two logical CPUs, 10 fresh process pairs per task, 29 fits, and 67 inference calls per process. The [fit protocol](scaling.md#compare-the-same-programs) kept replay resident and checked the complete loss vector. All pairs passed the 5% clock check.

Each fit ran 128 Double DQN updates with 63 rows, 95 hidden units and a target refresh every eight updates. The table reports paired time ratios. The numerator is always Burn with `cuBLASLt`. The final column gives training transitions per second in the JAX comparison.

| Task | Median (BLAS) | P95 (BLAS) | Median (JAX) | P95 (JAX) | Burn / JAX Throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lake | 0.931 | 0.932 | 1.143 | 1.121 | 779,522 / 891,866 |
| Cliff | 0.947 | 0.948 | 1.182 | 1.114 | 724,404 / 857,046 |
| Inventory | 0.933 | 0.934 | 1.098 | 0.998 | 768,601 / 843,649 |

All three training medians regressed against JAX 0.12.2 after Holm correction (p = 0.01172 each). No training P95 passed that regression test. The test detects slowdowns. Lower ratios alone do not establish a speedup. Inference median ratios ranged from 0.940 to 1.111 against cuBLAS and from 0.086 to 0.093 against JAX. These results cover the graph and dense JAX scan in this protocol. The scan can evaluate padded successor rows that the recorded graph omits.

The two Burn builds agreed on weights, losses, and actions. Q values differed by at most 0.000000060. Against JAX the largest absolute differences were below 0.0000573 for Q values, 0.0000043 for weights and 0.0000058 for losses. Actions agreed. Each timing trial uses seed 41. Repeated fits on one replay do not test learning stability across seeds.

## Check Accuracy on New Replays

[Thirty fits](../../../../crates/bench/measurements/index.md#burn-precision) used the same schedule with seeds 76200 through 76209 on each task. The two runs `ltv-quality` and `ltp-quality` differ in library search order and how JAX computes the Adam powers. They use one pair per fit to compare outputs. Use the [independent power comparison](../replay.md#check-the-policy-after-128-steps) to isolate the effect of arithmetic.

| JAX Powers | Maximum Q Gap | Maximum Loss Gap | Maximum Weight Gap | Changed Actions |
| --- | ---: | ---: | ---: | ---: |
| Native | 0.009993 | 0.000493 | 0.035201 | 0 |
| Integer | 0.000003815 | 0.000004769 | 0.000000626 | 0 |

These are upper bounds rounded up. Both runs agreed on all greedy decisions, initial state returns, and mean returns. The native run still has material numerical drift, concentrated on inventory seed 76203. Use `--policy-gate --blocks 1 --repeat 2 --infer-repeat 2` with the listed seeds, no timing gate, and no reference binary. Add `--jax-powi` for the integer comparison.

## Count Work Separately

The [warm traces](../../../../crates/bench/measurements/samples.md) (`../traces.csv`) used node tracing and sampled 1,590 MHz at both ends. Each fit copied four bytes per loss to the host, with no uploads, allocation calls or module loads in the measured region. Counts below divide by the actual number of fits in each capture.

| Task | Updates × Rows × Hidden | Before | Kernels per Fit | After | Kernels per Fit |
| --- | --- | --- | ---: | --- | ---: |
| Lake | 128 × 63 × 95 | `wide-rust` | 3,653 | `ltv-wide` | 3,284 |
| Lake | 35 × 17 × 31 | `small-rust` | 1,000 | `ltv-small` | 833 |
| Inventory | 35 × 1 × 7 | `slim-one` | 930 | `ltv-one` | 728 |

A single library call can still launch several kernels. For instance, `ltv-wide` includes 1,107 `globalKernel` launches over three fits. In a separate prototype, one thread per column applied the ReLU mask while reducing the bias gradient. It saved one launch per update, but the wide case took about 12.3 µs per update for that operation against 6.2 µs for the two original kernels. The `cols-*` traces record that experiment. The library retains the original backward pass.

The two whole-process captures `lt-setup-prune` and `lt-setup-lt` each show 45 synchronizations, eight allocations, and 933 copies. Both uploaded 1,173,092 bytes and downloaded 32,672 bytes. The interval from first to last GPU activity increased from 1.295 to 2.124 seconds. Gaps longer than 500 µs between CUDA API calls totalled 488 and 1,129 ms. These single captures include preparation and recording. They cannot determine which host operation caused a particular gap.

## Explain the Host Memory Increase

The [loader probes](../../../../crates/bench/measurements/index.md#burn-cuda-updates) used the same executables in both search orders. Each row reports a fresh worker. The controller read Linux `smaps` after setup, after one fit, and after 12 more fits. `ready_wall_ns` includes process startup. `lt-rss` grouped files by name, so its file count is blank. Disabling the [heuristics cache](https://docs.nvidia.com/cuda/cublas/index.html#heuristics-cache) or limiting it to 64 entries changed RSS by less than 2 MiB on average.

The follow-up probes counted distinct mapped files. With the Python package directories first, the dependency on the versioned `cuBLASLt` library and the request for the unversioned library resolved to different files. A byte comparison found identical contents. Putting the matching toolkit first for just these processes resolved both to the same file. BLAS and LT denote the `cube-blas` and `cube-lt` workers. Each value below averages two workers at setup.

| Search Order | Updates | BLAS RSS (MiB) | LT RSS (MiB) | LT Files in the LT Process |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 128 | 376.23 | 534.93 | 2 |
| Shared | 128 | 376.52 | 379.19 | 1 |
| Mixed | 12 | 345.37 | 506.06 | 2 |
| Shared | 12 | 345.46 | 350.81 | 1 |

At 128 steps the single-copy run reduced resident `cuBLASLt` mappings by about 63 MiB and anonymous memory by 97 MiB. These are host measurements. The separate wide JAX trial reported 160 MiB of GPU memory for Burn and 376--380 MiB for JAX. The library leaves the loader configuration to the caller. [Check the loader paths](../../../../crates/bench/compare/cubecl/README.md#check-cuda-library-mappings-on-linux) for both processes. Check the `cuda_libs` diagnostics from the benchmark before attributing a memory change to an algorithm. A mapping snapshot cannot prove which function executed.

## Check Both Workers with a Single Copy

Putting the toolkit first solved the duplication for Burn but produced two mappings of both `cublasLt` and `cudart` for JAX. The [loader check](../../../../crates/bench/compare/cubecl/README.md#check-cuda-library-mappings-on-linux) verified byte equality for the three libraries, then made their unversioned names resolve to the files from the same Python package directory. All [66 pairs](../../../../crates/bench/measurements/index.md#burn-cuda-updates) reported a single copy of each library present. The last four timing columns are paired Burn/JAX ratios. All clock spreads were zero at the sampled training endpoints.

The [summary](../../../../crates/bench/measurements/samples.md) (`../control.csv`) uses `ltp-clean-one` and `ltp-clean-wide`. The small trial used 35 updates, one row, seven hidden units, and 12 process pairs per task. The wide trial repeated the 128-update schedule with 10 pairs per task. `Ready` adds setup and the first training call **within** each worker before taking the median in milliseconds. This excludes process startup, scoring, and all later warmup. Memory columns show median peak host RSS and sampled GPU residency. Each pair of numbers lists Burn first.

| Schedule | Task | Median Ratio | P95 Ratio | Ready | Host (MiB) | GPU (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| One | Lake | 0.828 | 0.783 | 513 / 1,502 | 350 / 774 | 144 / 376 |
| One | Cliff | 0.827 | 0.786 | 529 / 1,658 | 358 / 775 | 144 / 376 |
| One | Inventory | 1.018 | 0.962 | 534 / 1,471 | 350 / 777 | 144 / 376 |
| Wide | Lake | 1.144 | 1.127 | 1,359 / 2,095 | 380 / 792 | 160 / 376 |
| Wide | Cliff | 1.187 | 1.173 | 1,284 / 2,045 | 376 / 796 | 160 / 380 |
| Wide | Inventory | 1.106 | 1.073 | 1,254 / 2,091 | 380 / 792 | 160 / 376 |

The wide fits sustained 725,001--781,338 training transitions per second in Burn and 850,236--893,396 in JAX. The three median regressions persisted (Holm p = 0.01172), while the adjusted P95 tests each gave p = 0.09668. Removing the duplicate mappings did not close this training gap. Inference median ratios were 0.084--0.090 over the six cases.

For inventory with one row, the earlier `ltv-jax-one` trial gave 1.016 for the training median (adjusted p = 0.0381). The single-copy run gave 1.018 (adjusted p = 0.8760). The size of the observed gap barely changed, but the evidence for a consistent slowdown varied. Keep both trials. Neither establishes equivalence.

## Reproduce the Comparison

Use the [four builds](../../../../crates/bench/compare/cubecl/README.md#use-the-public-cuda-service-with-unmodified-dependencies) in one shell. Check that the CUDA toolkit matches both workers before changing the search order for a test. Remove `--reference` and its argument for the JAX run. Keep the JSON even if the timing gate finds a regression.

```sh
python3 crates/bench/compare/training/control.py "$target/cube-lt" \
    --reference "$target/cube-blas" --cuda --workers 2 \
    --engine graph --inference graph --task lake cliff inventory --method double \
    --steps 128 --batch 63 --hidden 95 --sync 8 --first-operation train \
    --precondition-with-training --warmup 2 --warmup-ms 1400 --blocks 10 \
    --repeat 29 --infer-repeat 67 --max-clock-spread 0.05 --order-seed 76210 \
    --gate --diagnostics --json "$target/epilogues.json"
```

For `ltp-clean-wide`, apply the temporary loader setup to **both** workers and use the JAX comparison. For `ltp-clean-one`, also set `--steps 35 --batch 1 --hidden 7 --warmup-ms 1300 --blocks 12 --repeat 79 --infer-repeat 359`. Run the two schedules separately so each has its own correction for multiple tests.
