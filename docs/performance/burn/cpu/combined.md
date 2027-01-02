# CPU Fits with Different Loss Read Schedules

**JAX finished a full fit faster than ordinary Burn on both CPUs. Ordinary Burn led when each update had to return its loss.** The [Rust MLP plan](../../../../crates/burn/bench/q_control/plan/cpu.rs) beat the JAX scan for a complete fit. It supports a fixed two-layer network and prepared replay. The ordinary path supports custom networks.

## Match the Work

The [60 measurements](../../../../crates/bench/measurements/index.md#burn-cpu-schedules) cover training and prediction on lake, cliff, and inventory. All runs used Double DQN with seed 41, 35 updates of 17 rows, hidden width 31, discount 0.95, learning rate 0.004, and target refresh every eight updates. The full workload hashes matched across modes and hosts. They include the replay data and initial weights. The replay hashes also include execution choices.

Both workers started from resident inputs and reset the learner once per timed fit. They read all losses on the host and synchronized the final state. The [Rust worker](../../../../crates/burn/bench/q_control.rs) used the [same learner](../../../../crates/burn/src/dqn/_prepared.rs) across groups. The [JAX worker](../../../../crates/bench/compare/training/control_jax.py) used inline CPU dispatch and dense successors. Burn packs live successor rows. The comparison matches training examples and read boundaries, while the implementations can differ in arithmetic work. The JAX full fit compiles initialization and the scan together. Its grouped calls compile initialization separately, even for one group of 35. The step path compiles one update. Compilation costs appear in first use.

Each worker ran alone on CPU 2. Each of ten fresh process pairs per task and mode used 13 warmup calls followed by 41 timed fits and a separate 4,601-call prediction block after its own warmup. Each side ran first in five pairs. Only the final call in each request returned its full output for comparison.

The table shows ranges across three tasks. Ratios divide Rust by JAX. Latency columns use the median of ten process-pair ratios for the block medians and nearest-rank P95s. Throughput uses 595 transitions divided by the pooled median time on each side.

| Host | Mode | Reads | Median Ratio | P95 Ratio | Throughput Ratio |
| --- | --- | ---: | --- | --- | --- |
| AArch64 | Burn | 1 | 1.760--2.383 | 1.718--2.329 | 0.419--0.567 |
| | Group of 35 | 1 | 1.637--2.096 | 1.605--2.051 | 0.477--0.612 |
| | Groups of 7 | 5 | 1.052--1.168 | 1.052--1.166 | 0.856--0.950 |
| | Step | 35 | 0.419--0.426 | 0.419--0.424 | 2.352--2.387 |
| | Plan | 1 | 0.345--0.418 | 0.349--0.418 | 2.395--2.910 |
| x86-64 | Burn | 1 | 2.355--3.411 | 2.225--4.171 | 0.199--0.431 |
| | Group of 35 | 1 | 2.107--2.870 | 2.061--2.643 | 0.350--0.467 |
| | Groups of 7 | 5 | 1.533--2.225 | 1.360--2.023 | 0.534--0.660 |
| | Step | 35 | 0.638--0.646 | 0.624--0.652 | 1.179--1.565 |
| | Plan | 1 | 0.391--0.403 | 0.320--0.422 | 2.059--2.625 |

Each timing gate checks for Rust slowdowns across 12 tests per host and mode. All 24 training metrics for Burn full fits and groups of 35 showed slowdowns, as did 10 of 12 for groups of 7. The two exceptions were the x86-64 cliff median and P95 (eight slower pairs each, adjusted p = 0.438). No step, plan, or prediction metric triggered the gate.

The exploratory tests correct separately across 30 metrics per host, operation, and direction. All plan training metrics and ten of 12 step metrics showed gains after correction. The x86-64 cliff and inventory step medians each won nine pairs (adjusted p = 0.215). We used [one-sided sign tests with Holm correction](../../../../crates/device/bench/_regression/paired.py) at 5%, keeping ties in the denominator. Splitting pairs by run order preserved the direction of every median and P95 comparison.

## Locate the Remaining Gap

Changing from one group of 35 to five groups of 7 added 18--63 microseconds to the AArch64 pooled Burn median and 721--748 microseconds to JAX. These are differences between separate runs. They include dispatch, grouping, and synchronization. Burn starts a new transaction in each group. Both widths preserve the chance to [reuse frozen scores](../../../../crates/burn/src/dqn/_batch.rs) immediately after updates 8, 16, 24, and 32. The step path loses that opportunity.

Reading losses once still leaves a large gap. The plan reuses scratch storage and computes only the selected training outputs. The comparison changes several mechanisms together. To separate the costs, profile ordinary Burn with fixed returns, DQN, and Double DQN on the same transitions. This can estimate the cost of the target and online successor passes. The labels and gradients may also change. A [follow-up experiment](paused.md) paused the fixed plan at group boundaries while retaining the same Adam moments and target clock.

The [late/early test](fork.md#revisit-the-earlier-timing-evidence) divided the median of the last ten calls by that of the first ten. Across 30 training cases, median ratios ranged from 0.927 to 1.027 in Rust and 0.947 to 1.008 in JAX. Neither side showed a significant slowdown after Holm correction over its 30 cases. CPU clocks were unavailable. Runnable wait reached 15.74% on x86-64 and 14.54% on AArch64. We kept all pairs. The x86-64 lake full-fit ratio was 3.398 by pairs versus 5.023 from pooled medians.

## Check Memory, Startup, and Policy Quality

Peak worker RSS ranged from 6.75 to 8.72 MiB in Rust and 255.59 to 282.06 MiB in JAX. This covers the whole process, including the runtime, training, and inference. Setup plus the first fit took 1.16--4.60 ms in Rust and 827--1,148 ms in JAX, using the median of within-process sums. This excludes process startup and scoring.

Resident prediction used the initial weights in every mode and returned the complete dense output on the host. Its paired median ratios ranged from 0.144 to 0.283 on AArch64 and 0.227 to 0.352 on x86-64. P95 ratios ranged from 0.123 to 0.232 and 0.221 to 0.353, respectively. The training plan uses the same Burn inference path.

Maximum absolute differences stayed below 0.00000632 for Q values, 0.00000191 for loss, and 0.000000597 for online and target weights. Repeated outputs matched within each worker. The workers chose the same greedy actions and obtained identical returns in each comparison.

**The 35 updates reduced Q error but lowered mean policy return in every task.** The [scorer](../../../../crates/burn/bench/q_control/problem.rs) averages returns over live states after 256 policy evaluation sweeps. Only one replay seed was tested. Repeating timings does not provide independent training seeds.

| Task | Q RMSE Before and After | Mean Return Before and After | States with a New Greedy Action |
| --- | --- | --- | ---: |
| Lake | 0.381 to 0.139 | 0.119 to 0.116 | 6 of 11 |
| Cliff | 30.653 to 30.251 | -71.63 to -85.88 | 7 of 37 |
| Inventory | 10.473 to 10.364 | -1.64 to -6.12 | 12 of 13 |

The [crossed initialization study](stability/README.md) follows these decisions through 512 updates and varies the seeds for replay data and initial weights independently.

## Repeat the Comparison

These measurements precede the [grouped JAX buffer changes](../updates/continuous/README.md). They use the original grouped scan (A). Today's worker uses private initial buffers and donates that state to each grouped scan (D). Rerunning these commands on the current tree tests the same workload with the revised worker. The ordinary fit and single-step protocols are unchanged.

Use a release build of `q_control` with `cpu-fast,mlp-plan` and JAX 0.12.2. SHA-256 prefixes were `fb10ee4d2478` on AArch64, `d490af268aef` on x86-64, and `d5aa8927ad72` for the JAX worker. Set `bin` to the executable and `reports` to an empty directory for each host. A timing regression returns status 1 after writing the report. Run every mode and validate all reports together.

```bash
compare_cpu_groups() {
    local mode=$1
    shift
    taskset -c 2 python3 crates/bench/compare/training/control.py "$bin" \
        --task lake cliff inventory --method double --seed 41 --workers 1 \
        --steps 35 --batch 17 --hidden 31 --sync 8 --first-operation train \
        --isolate-workers --jax-cpu-dispatch inline --no-jax-compact \
        --blocks 10 --warmup 13 --warmup-ms 0 --repeat 41 --infer-repeat 4601 \
        --order-seed 976415 --diagnostics --gate --json "$reports/$mode.json" "$@" ||
        [[ $? == 1 && -s "$reports/$mode.json" ]]
}
compare_cpu_groups burn --engine burn
compare_cpu_groups g35 --engine burn --group-steps 35
compare_cpu_groups g7 --engine burn --group-steps 7
compare_cpu_groups step --engine burn --boundary step
compare_cpu_groups schedule --engine schedule
python3 -BS crates/bench/compare/training/control_table.py --same-workloads \
    --phase combined "$reports"/*.json > "$reports/checked.csv"
```

In the [CSV](../../../../crates/bench/measurements/index.md#burn-cpu-schedules), `first` uses R for Rust and J for JAX. The timing pairs hold Rust/JAX nanoseconds and the drift pairs hold late/early nanoseconds. The `gate_p` fields use the original families. The `gain_p` and `slow_p` fields use the exploratory families. Training rows carry the worker memory and setup results once. The peak ratio uses the median across paired workers. The `greedy_slots` field lists zero-based positions in each live state's legal action list. Compare prediction and training rows for the same task to count policy changes.
