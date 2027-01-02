# When the Caller Needs a Loss

The same 37 Double DQN updates gave opposite results at two synchronization boundaries on both AArch64 and x86-64. **JAX ran full fits faster than ordinary Burn on all three tasks. Burn ran faster when the caller needed a loss after each step.** A separate [Rust plan](../../../../crates/burn/bench/q_control/plan/cpu.rs) for fixed fits beat the JAX scan on the same data. This does not give an arbitrary Burn model the speed of the plan.

## Hold the Problem Fixed

The [measurements](../../../../crates/bench/measurements/samples.md) (`../control.csv`) use one learning rate (0.004), discount (0.95), target refresh interval (8), seed (41), batch size (23) and hidden width (53). Each fit starts from the same weights and empty optimizer state. The workers prepare inputs before timing and return all 37 losses. With `fit`, JAX compiles a scan and the caller reads the losses together. With `step`, JAX compiles an update and both workers return each loss before continuing. Both cases include the final synchronization.

Each row uses ten fresh process pairs. The time columns give the median across all calls in microseconds per fit. For each pair, divide the Rust median by the JAX median and the Rust P95 by the JAX P95. The last two columns give the medians of these ratios. They can differ from ratios of pooled times.

## AArch64

| Run | Task | Rust (Microseconds) | JAX (Microseconds) | Median | P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| `held-arm-burn` | Lake | 2,187 | 955 | 2.291 | 2.247 |
| | Cliff | 2,725 | 1,575 | 1.734 | 1.722 |
| | Inventory | 2,239 | 1,028 | 2.185 | 2.152 |
| `held-arm-plan` | Lake | 489 | 954 | 0.513 | 0.512 |
| | Cliff | 1,019 | 1,583 | 0.646 | 0.648 |
| | Inventory | 539 | 1,029 | 0.524 | 0.524 |
| `held-arm-step` | Lake | 2,404 | 5,664 | 0.425 | 0.424 |
| | Cliff | 3,034 | 6,374 | 0.481 | 0.483 |
| | Inventory | 2,545 | 5,721 | 0.442 | 0.442 |

All six full-fit timing regressions for ordinary Burn survived Holm correction (adjusted p = 0.01172). On inventory, the full fit processed 380,129 transitions per second in Burn, 1,579,956 in the Rust plan and about 828,000 in JAX. First use changes that comparison. For ordinary Burn on inventory, setup plus the first call took about 3.7 ms. JAX took 1,081 ms. The workers ran separately on one pinned CPU. The test did not impose a scheduler threshold.

Peak worker RSS ranged from 7.3 to 9.0 MiB in Rust and 279 to 288 MiB in JAX. Median ratios for resident inference ranged from 0.174 to 0.389. Maximum absolute gaps stayed below 0.000013 for Q scores, 0.00000382 for loss and 0.00000072 for weights. No greedy action, mean return or start return changed in these nine comparisons. This is a check on one replay seed.

## Same Inputs on a Second CPU

The x86-64 repeat used logical CPU 2 of [HW7](../../../../crates/bench/measurements/hardware.md). All nine full replay digests matched the AArch64 runs. The workers started in the same order, with each side going first in five pairs per row. Both hosts ran the same JAX worker.

| Run | Task | Rust (Microseconds) | JAX (Microseconds) | Median | P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| `held-x86-burn` | Lake | 1,494 | 569 | 2.751 | 2.594 |
| | Cliff | 1,727 | 914 | 1.961 | 1.866 |
| | Inventory | 1,503 | 611 | 2.588 | 2.308 |
| `held-x86-plan` | Lake | 261 | 557 | 0.473 | 0.462 |
| | Cliff | 526 | 906 | 0.588 | 0.555 |
| | Inventory | 285 | 601 | 0.482 | 0.473 |
| `held-x86-step` | Lake | 1,608 | 2,623 | 0.611 | 0.607 |
| | Cliff | 1,878 | 3,194 | 0.598 | 0.574 |
| | Inventory | 1,616 | 2,650 | 0.614 | 0.604 |

All six training regressions in `held-x86-burn` again survived Holm correction (adjusted p = 0.01172). Each invocation tests for Rust slowdowns across three tasks, two operations, and two metrics. The lower ratios for the plan and for individual steps describe these samples. The one-sided tests do not establish speedups.

On inventory, ordinary Burn processed 566,322 transitions per second in a full fit. The plan processed 2,984,269 and JAX processed 1,393,084 in the Burn comparison. Setup plus the first call took 3.6 ms in ordinary Burn and 864 ms in JAX. Peak worker RSS ranged from 6.64 to 8.03 MiB in Rust and 265 to 274 MiB in JAX.

The largest absolute gaps were about 0.00001264 for Q scores, 0.00000191 for loss and 0.00000075 for weights. Repeated predictions and losses matched exactly within each worker implementation. Greedy actions and both returns agreed across implementations on the same single seed.

Median ratios for resident inference ranged from 0.258 to 0.483. Neither host applied a scheduler cutoff. On x86-64 the largest [runnable wait share](README.md) was 11.0% for a training request and 56.6% for an inference request. This limits what the short prediction calls tell us about latency on an idle host.

## Account for Host Work on AArch64

Separate [heap runs](../../../../crates/bench/measurements/samples.md) (`../host.csv`) used the same lake fit. After seven warmups, four blocks of six calls gave these averages. The counts cover traffic through the host allocator. Framework pools can reuse memory without another allocation. These bytes differ from peak memory and from the size of live tensors.

| Run | Allocations per Fit | Bytes Allocated per Fit |
| --- | ---: | ---: |
| `held-burn-heap` | 15,901.50 | 4,214,546 |
| `held-schedule-heap` | 307.17 | 997,472 |
| `held-jax-heap` | 435.25 | 106,944 |

A separate `gperftools` run sampled the current instruction at 750 Hz. We matched its address against the release binary with `nm -n --print-size --defined-only -C`, allowing for relocation. The table counts symbols that contain each indicated name. Names can overlap in generic code. Unmatched samples include work outside the executable.

| Symbol | Burn, 1,750 Fits | Plan, 7,000 Fits |
| --- | ---: | ---: |
| Total samples | 2,873 | 2,603 |
| `gemm_f32`, `gemm_common` or `matmul_gemm` | 481 | 1,199 |
| `burn_autodiff` | 412 | 0 |
| `burn_flex` | 384 | 0 |
| `__aarch64_ldadd` | 198 | 0 |
| `mcts_burn::_adam` | 163 | 263 |
| Unmatched | 516 | 101 |

The matrix routines account for about 17% of the samples in ordinary Burn and 46% in the faster plan. The plan changes allocation, dispatch, and differentiation together. The count of allocations alone cannot explain the speed difference. A useful next comparison would reuse graph metadata and storage across updates while keeping the same matrix kernels and gradients.

## Repeat the Three Comparisons

Build `q_control` in release mode with `cpu-fast,mlp-plan`. The measured binaries had SHA-256 prefixes `cea466b52a31` on AArch64 and `813c6d77d26a` on x86-64. The peer used JAX 0.12.2. Set `cpu` to an available logical CPU and `bin` to the built executable. Each invocation writes its report, including any timing regression. Run all three before exporting the table. For the second host, replace `held-arm` with `held-x86` in the filenames and use `--phase 'held x86'`.

```sh
compare_fit() {
    taskset -c "$cpu" python3 crates/bench/compare/training/control.py "$bin" \
        --task lake cliff inventory --method double --workers 1 --blocks 10 \
        --isolate-workers --jax-cpu-dispatch inline --no-jax-compact \
        --steps 37 --batch 23 --hidden 53 --sync 8 --first-operation train \
        --repeat 33 --infer-repeat 311 --warmup 3 --warmup-ms 101 \
        --order-seed 8289 --diagnostics --gate "$@"
}
compare_fit --engine burn --json held-arm-burn.json
compare_fit --engine schedule --json held-arm-plan.json
compare_fit --engine burn --boundary step --json held-arm-step.json
python3 crates/bench/compare/training/control_table.py --phase 'held shape' --same-workloads \
    held-arm-burn.json held-arm-plan.json held-arm-step.json > held.csv
```

The exact `replay_sha256` includes execution choices. The optional export check compares the full `workload_sha256` across all trials. It excludes only `engine`, `boundary` and `inference` from the effective specification. It includes every transition, initial weight, and update setting. The original AArch64 reports predate this field. We regenerated the inputs with the measured executable and verified all nine exact digests before comparing the second digest. Its prefixes on both hosts were `59244234d4b9` for lake, `e38ade42b238` for cliff and `f0f9745837ee` for inventory. Matching inputs alone do not imply matching transfer or synchronization costs.

For allocation counts use `control_profile.py` with `--cpu --workers 1 --task lake --method double --steps 37 --batch 23 --hidden 53 --sync 8 --warmup 7 --operation train --seed 41 --heap --memory-blocks 4 --repeat 6`. Select `--engine burn`, `--engine schedule`, or `--engine burn --jax --jax-cpu-dispatch inline --no-jax-compact`. For the Rust sample counts replace the heap options with `--cpu-samples --frequency 750` and the repeat count above.
