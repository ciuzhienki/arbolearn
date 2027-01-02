# Timing the Spill Policy

The candidate keeps the original 8 MiB metadata page and adds 2 MiB pages after a guard blocks growth. The Rust peer uses ordinary 8 MiB pages. Both score the trained model directly. Neither carries the diagnostic probe or the later CUBIN change. The [snapshot report](README.md) describes the CPU counterexample and identifies the binaries.

## Against the Original Page Policy

**Spill saved 12 MiB of sampled process GPU memory in every Rust pair.** There were 90 pairs and no Holm rejection among 36 latency tests. Losses, legal Q values, online weights, and target weights matched exactly. All greedy actions agreed. Across both workers, 100 final allocator readings overlapped a snapshot workload. Every one matched the independent live and reserved totals for that build.

Ratios below one favor spill. Each timing cell gives the median paired ratio for **median / P95 latency**. The memory column shows the two process samples in **spill / original** order. The Rust workers recorded 1755 MHz at every measured clock endpoint.

| Panel | Task | Fit Ratios | Prediction Ratios | GPU MiB |
|---|---|---:|---:|---:|
| Standard | Lake | 1.0001 / 0.9999 | 0.9937 / 0.9944 | 90 / 102 |
| Standard | Inventory | 0.9997 / 0.9995 | 0.9979 / 1.0022 | 90 / 102 |
| Standard | Cliff | 1.0002 / 1.0013 | 0.9851 / 0.9525 | 90 / 102 |
| Single | Lake | 0.9997 / 0.9948 | 0.9805 / 1.0366 | 84 / 96 |
| Single | Inventory | 0.9873 / 1.0338 | 1.0074 / 1.0015 | 84 / 96 |
| Single | Cliff | 1.0026 / 1.0399 | 1.0140 / 1.0854 | 84 / 96 |
| Irregular | Lake | 1.0005 / 1.0000 | 0.9971 / 0.9973 | 92 / 104 |
| Irregular | Inventory | 0.9994 / 0.9992 | 0.9972 / 1.0045 | 92 / 104 |
| Irregular | Cliff | 1.0004 / 1.0014 | 0.9996 / 0.9798 | 92 / 104 |

Standard and Irregular fit medians differed by less than 0.07% in the paired estimates. All simultaneous Rust latency intervals included one. The single-update results have much wider uncertainty. The largest RSS increases also occurred in individual processes. Only three pairs had an absolute host peak difference above 1 MiB. All three launched spill first in pair one and showed 15 to 20 MiB more peak RSS on that side.

### Single-Update Tails

Cliff's spill worker in pair four contributed 15 of the 25 training calls above its pooled P95 and 91 of the 150 predictions above its pooled P95. Both sides recorded zero runnable wait in that training request. All 360 Rust measurement blocks had identical live bytes, padding, reserved bytes, and allocation counts at the start and end of their own block. The endpoint readings cannot reveal transient changes inside the request.

Across the ten Cliff pairs, the simultaneous intervals for P95 ratios were 0.8975 to 1.4800 in training and 0.9238 to 1.3581 in prediction. Lake's second spill process alone contributed 117 of 150 predictions above its pooled P95. The timing data leave the cause and equivalence unresolved. All pairs remain in the estimates.

## Against JAX

**Spill used 90 MiB of sampled GPU memory against 86 MiB for JAX 0.12.2 in all 30 standard pairs.** Fit and prediction were faster with spill in every pair for both metrics. All 12 simultaneous intervals fell below one. Both sides recorded 1755 MHz at every clock endpoint. Peak host RSS gives the largest reading across each task's ten workers per side. Ready time is the median of setup plus the first fit, excluding process launch and replay generation.

| Task | Fit Ratios | Prediction Ratios | Ready Seconds, Spill / JAX | Peak RSS MiB, Spill / JAX |
|---|---:|---:|---:|---:|
| Lake | 0.7150 / 0.6749 | 0.1250 / 0.1410 | 0.66 / 10.15 | 445.5 / 1231.3 |
| Inventory | 0.7454 / 0.7293 | 0.1268 / 0.1378 | 0.60 / 11.66 | 444.5 / 1207.2 |
| Cliff | 0.7818 / 0.7517 | 0.1135 / 0.1166 | 0.63 / 9.61 | 429.1 / 1177.9 |

Pooled median fit throughput ranged from 405 to 436 thousand transitions per second with spill and from 301 to 316 thousand with JAX. The spill comparison uses the same three standard workload hashes as the [earlier Lt study](../a16-workspace/paired.md). The two studies ran separate builds with different scoring paths. No measurement combines the two changes.

All greedy actions agreed. The largest absolute differences were 2.38e-7 for legal Q values, 9.54e-7 for losses, and 8.94e-8 for both sets of weights. Both implementations reduced Q RMSE on all three tasks. Their mean policy returns still fell from 0.119 to 0.116 on Lake, −1.64 to −6.12 on Inventory, and −71.63 to −85.88 on Cliff. The repeated processes measure execution variability on the same replay. They provide no independent training seeds to assess learning stability.

## Protocol

Each task uses ten independent pairs of fresh processes. Within each pair, workers run sequentially with affinity to two logical CPUs. Training is first. Each operation has three initial calls and at least 500 ms of additional warmup. Each worker times 51 fits and 301 predictions. Both sides start from the same weights and replay the same transitions. Fits return losses to the host. Inference uses the original model and resident inputs and returns the dense output. Training timers exclude post-fit policy scoring.

Standard uses 35 Double DQN updates at batch 17 and hidden width 31. Single uses one DQN update at 1 by 33. Irregular uses 32 Double DQN updates at 128 by 127. Each runs on Lake, Inventory, and Cliff. The additional standard panel compares the spill build with a single compiled JAX fit using compact successors and integer-power Adam corrections.

Each report controls 12 one-sided latency tests with Holm correction. At ten pairs the first Holm step needs all ten ratios above one. Even a metric with a 90% probability of being slower in each independent pair meets that first threshold only 35% of the time. Intervals are simultaneous 95% sign intervals with a Bonferroni correction within that report. Each task and configuration still has one replay seed. The [run manifest](../../../../../crates/bench/measurements/samples.md) (`runs.csv`) gives commands and worker order seeds. [Timings](../../../../../crates/bench/measurements/samples.md) (`timing.csv`) give pooled latency, throughput, slower-pair counts, and uncertainty. [Individual pairs](../../../../../crates/bench/measurements/index.md#burn-a16-pool) retain per-process quantiles, clock endpoints, runnable wait in milliseconds, counts above each side's pooled P95, and allocator counters. Runnable wait adds all worker threads and can overlap in time. [Quality](../../../../../crates/bench/measurements/samples.md) (`quality.csv`) gives readiness, memory maxima, policy values, and numerical differences.

## Reproduction

After the [pool build and snapshots](README.md), use `--plan` to print the commands. Run them separately on an idle GPU in the same environment. Retain complete reports even when a detected regression returns status 1. Missing clock endpoints or incomplete evidence prevent a valid export.

```sh
study=crates/bench/compare/cubecl/pool
unset CUDA_LAUNCH_BLOCKING JAX_DISABLE_JIT CUBECL_TRACE_GUARDS
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
python3 -BS "$study/timing.py" --plan
```

Run `python3 -BS "$study/timing.py"` without an input directory to check the published pair statistics, the shared standard workloads, and the Rust executable identities against the memory export. Pass `pool` as the argument to audit the raw reports. If the manifests are separate, specify `--snapshots PATH`. For a new run, use `--write --dest PATH` with the same destination that holds its `memory.csv`. The exporter checks program hashes, order, timing boundaries, clocks, warmups, workload identity, and retained numerical traces.
