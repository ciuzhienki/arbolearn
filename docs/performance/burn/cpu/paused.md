# Pausing a CPU Training Plan

**The fixed Rust plan beat JAX at every loss read schedule we tested. Ordinary Burn still fell behind JAX for groups of 7 and 35.** The [plan](../../../../crates/burn/bench/q_control/plan/cpu.rs) needs a two-layer network and prepared replay. It keeps one workspace, Adam state, and the target clock across groups. The [timer](../../../../crates/burn/bench/q_control.rs) includes packing the model, checking each group of losses on the host, and exporting both networks. Each fit starts fresh.

We repeated the [three tasks](combined.md) on AArch64 and x86-64. Both workers used resident inputs. JAX 0.12.2 used dense successors. Its grouped scans used [private initial buffers and state donation](../updates/continuous/README.md#jax-buffer-donation). We kept the earlier worker's results separate.

## Paired Training Times

The first five modes use the plan. The last three use ordinary Burn. JAX compiles initialization with the scan for `schedule` and compiles an individual update for `pause` and `step`. The numbered modes run a separately compiled scan of that many updates per call.

Each range spans six task and host combinations. Times are pooled medians per fit in microseconds. Each fresh process ran 41 timed fits in isolation. Latency ratios are medians of ten Rust/JAX process-pair ratios for the block median and nearest-rank P95. Throughput uses 595 transitions per pooled median fit.

| Mode | Rust | JAX | Median Ratio | P95 Ratio | Throughput Ratio |
| --- | ---: | ---: | --- | --- | --- |
| `schedule` | 147--478 | 392--1153 | 0.342--0.420 | 0.347--0.418 | 1.609--2.928 |
| `pause` | 152--479 | 2251--5269 | 0.055--0.104 | 0.057--0.101 | 9.212--18.300 |
| `s1` | 162--477 | 2022--5273 | 0.054--0.131 | 0.057--0.118 | 6.048--18.599 |
| `s7` | 159--477 | 643--1712 | 0.191--0.324 | 0.196--0.326 | 3.023--5.205 |
| `s35` | 140--481 | 434--1226 | 0.310--0.392 | 0.263--0.398 | 2.548--3.217 |
| `step` | 1441--2288 | 2241--5329 | 0.413--0.647 | 0.412--0.658 | 1.538--2.428 |
| `g7` | 1348--2069 | 616--1714 | 1.206--2.184 | 1.199--2.106 | 0.438--0.829 |
| `g35` | 1256--2068 | 433--1226 | 1.672--3.051 | 1.652--2.822 | 0.344--0.593 |

The [96 rows](../../../../crates/bench/measurements/index.md#burn-cpu-schedules) retain every pair. Each host and mode has 12 slowdown tests across training and prediction with Holm correction at 5%. All 24 training comparisons for `g7` and `g35` triggered the gate. The `family_low` and `family_high` suffixes give [simultaneous 95% sign intervals](../../regression/pairs.md) for each family of 12. With ten pairs the bounds are the smallest and largest ratios.

Exploratory [one-sided sign tests](../../../../crates/device/bench/_regression/paired.py) use Holm correction over 48 metrics per host, operation, and direction. Ties stay in the denominator. The plan won ten pairs on each of 60 training metrics (adjusted p = 0.046875). The x86-64 `step` medians on cliff and inventory won nine pairs each (adjusted p = 0.1504). Their 95% intervals in the original families span 0.403--1.005 and 0.416--1.010. Ten pairs cannot give finite simultaneous two-sided intervals for 48 metrics.

## Limits of the Comparison

We detected no slowdown from the first ten to the last ten timed fits within workers after Holm correction over 48 cases per implementation. CPU frequencies were unavailable. Runnable wait reached 33.9% on x86-64. Separate runs of the same JAX training code differed by up to 10.6% in pooled P95. Differences between modes cannot isolate the cost of a pause.

Across plan runs, peak RSS for the entire worker ranged from 6.76 to 7.74 MiB in Rust and 255.07 to 282.34 MiB in JAX. On each CPU the retained losses and predictions matched exactly across plan boundaries. Both implementations chose identical greedy policies. **Mean return still fell on every task** after 35 updates, including a drop from -71.63 to -85.88 on cliff. We tested one training seed.

## Repeat the Eight Modes

Use a release build of `q_control` with `cpu-fast,mlp-plan`. Set `bin` to the executable and `reports` to a fresh directory per host. SHA-256 prefixes were `6548f67f2a7a` on AArch64, `611f59cf87c5` on x86-64, and `02a97703030f` for JAX. Status 1 can indicate a measured regression. Check all eight reports together.

```bash
set -e
compare_cpu_groups() {
    local mode=$1
    shift
    taskset -c 2 python3 crates/bench/compare/training/control.py "$bin" \
        --task lake cliff inventory --method double --seed 41 --workers 1 \
        --steps 35 --batch 17 --hidden 31 --sync 8 --first-operation train \
        --isolate-workers --jax-cpu-dispatch inline --no-jax-compact \
        --blocks 10 --warmup 13 --warmup-ms 0 --repeat 41 --infer-repeat 4601 \
        --order-seed 976417 --diagnostics --gate --json "$reports/$mode.json" "$@" ||
        [[ $? == 1 && -s "$reports/$mode.json" ]]
}
compare_cpu_groups s7 --engine schedule --group-steps 7
compare_cpu_groups pause --engine schedule --boundary step
compare_cpu_groups s35 --engine schedule --group-steps 35
compare_cpu_groups schedule --engine schedule
compare_cpu_groups g7 --engine burn --group-steps 7
compare_cpu_groups g35 --engine burn --group-steps 35
compare_cpu_groups s1 --engine schedule --group-steps 1
compare_cpu_groups step --engine burn --boundary step
python3 -BS crates/bench/compare/training/control_table.py --same-workloads \
    --phase paused "$reports"/*.json > "$reports/checked.csv"
```
