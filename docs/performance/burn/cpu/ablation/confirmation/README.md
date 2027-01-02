# Why the CPU Throughput Ratio Changed

**The apparent x86-64 loss at batch 63 did not repeat.** On inventory, moving the Adam inputs gave 0.708 times the reference throughput in the first run and 1.029 times in the second. Each build kept its own executable across both runs. We reused each task's replay. The second run changed the warmup, order, and pair count together. It cannot isolate the effect of a longer warmup.

## Compare Both Runs

We used ordinary Burn with Double DQN, hidden width 95, and 35 updates of 63 transitions. Each of the three tasks used seed 41 on both hosts. The [paired results](../../../../../../crates/bench/measurements/index.md#burn-cpu-ablation) list 12 fresh process pairs per case in the first run and 24 in the second. The second run adds 144 pairs. Each worker returned the last result in each request. Losses, legal Q values, greedy actions, policy scores, and verification weights matched across builds in all 144 pairs.

Each cell shows the first run followed by the second. For latency, we divided the candidate block median and nearest-rank P95 by their reference counterparts and took the median of the paired ratios. Throughput divides 2,205 transitions by the pooled median fit duration on each side. Latency ratios below one and throughput ratios above one favor moving the inputs.

| Host | Task | Median Ratio | P95 Ratio | Throughput Ratio |
| --- | --- | --- | --- | --- |
| AArch64 | Lake | 0.997 to 0.997 | 1.005 to 0.992 | 1.001 to 1.006 |
| | Cliff | 0.999 to 0.998 | 1.000 to 0.995 | 1.001 to 1.003 |
| | Inventory | 1.003 to 0.998 | 0.999 to 0.997 | 0.996 to 1.001 |
| x86-64 | Lake | 1.002 to 1.002 | 0.977 to 0.999 | 0.821 to 1.000 |
| | Cliff | 1.006 to 0.965 | 0.990 to 0.961 | 1.036 to 1.044 |
| | Inventory | 1.032 to 0.979 | 1.031 to 0.979 | 0.708 to 1.029 |

One-sided sign tests used Holm correction across 12 comparisons per host and run. These cover three tasks, two operations, and two metrics. No slowdown passed at 5%. A separate exploratory test for gains identified only the second x86-64 cliff training median (adjusted p = 0.0093). Serial changes in CPU speed can weaken the independence assumption.

We retained every pair. In the second run, runnable wait reached 0.52% and 1.53% during training on AArch64 and x86-64 respectively. During prediction it reached 38.44% and 40.10%. Each CSV timing pair lists candidate A and reference B in nanoseconds. The `first` field gives the order. The `holm` fields test slowdowns and the `gain` fields test improvements.

## Check When the Speed Changed

For each host, task, and operation, sort the 24 log block medians in the first run. Split them into two groups of at least five workers to minimize the total squared distance to each group mean. Use `exp((mean_a + mean_b) / 2)` for `cut_ns`. This forces two groups even on a uniform host. Use it as a descriptive threshold only.

We kept those thresholds fixed for the second run. On x86-64, training exceeded the threshold in 10, 9, and 12 of the first 24 workers for lake, cliff, and inventory respectively. None of the last 24 workers per task exceeded it. The candidate accounted for 16 of the 31 slower workers and the reference for 15. Prediction crossed its own threshold in 28 early workers and three late workers. A pooled median can move sharply when the proportions change.

## Test a Separate CPU Workload

On the same x86-64 CPU, we kept two copies of the candidate alive for 85 seconds on inventory. Only one ran at a time. We reversed their order after each pair of blocks. A block contained five fits and 1,001 predictions. The controller timed `sum(range(200000))` on the same CPU before and after each block using thread CPU time. This independent computation excludes time spent waiting to run.

The [summary](../../../../../../crates/bench/measurements/samples.md) (`scalar.csv`) covers 4,178 blocks. Training crossed the threshold in 420 of them. One worker accounted for 208 and the other for 212. Their median fit duration was 3.422 ms versus 2.199 ms for the faster group. The preceding integer sum also rose from 1.939 to 3.627 ms. Median runnable wait went from 0.77% to 0.88%. Pearson correlation was 0.848 between fit duration and the preceding sum and 0.897 between prediction duration and the following sum. The CSV also reports each worker and each half of the run separately.

**The shared timing changes point to host CPU throughput.** A fixed code path or process address layout alone cannot explain both workers switching speed alongside an unrelated calculation. The observations cannot distinguish frequency changes, contention on the same physical core, and virtualization effects. They also cannot exclude smaller effects from allocation or cache behavior.

## Repeat the Measurements

Set `candidate` and `reference` to the two release builds of `q_control` with `cpu-fast,mlp-plan`. Set `reports` to a fresh directory and `experiment` to the directory containing [the controller](resident.py). Run the paired commands on each host from the repository root. The scalar comparison used only the x86-64 candidate. Keep it separate from every other benchmark.

```bash
compare_ownership() {
    taskset -c 2 python3 crates/bench/compare/training/control.py "$candidate" \
        --reference "$reference" --task lake cliff inventory --method double --seed 41 \
        --engine burn --batch 63 --hidden 95 --steps 35 --sync 8 --workers 1 \
        --first-operation train --isolate-workers --repeat 39 --infer-repeat 501 \
        --blocks "$1" --warmup 15 --warmup-ms "$2" --order-seed "$3" \
        --diagnostics --gate --check-trace --json "$reports/pairs-$1.json"
}
compare_ownership 12 0 876905
compare_ownership 24 275 172613
taskset -c 2 python3 -BS "$experiment/resident.py" "$candidate" "$reports/steady.csv"
```

Each operation starts with 15 warmup calls. The second run adds at least 275 ms of work before each timed block. For the scalar analysis, classify each block by comparing its `train_ns` and `infer_ns` with the corresponding first-run inventory thresholds. The `scalar_before_ns` and `scalar_after_ns` fields hold thread CPU times. The worker CPU and wait counters span both requests.
