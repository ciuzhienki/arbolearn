# Host Waiting Between Recorded Updates

On [HW5](../../../../../../crates/bench/measurements/hardware.md) the blocking wait cut host CPU time per 35-step fit by 40% to 55%. The fits took about 4% longer. Blocking also made a single inference substantially slower. Keep the default event mode. Combining submissions had little effect on a full fit. The three interventions remain experimental patches.

## Interventions

* [Submit together](../../../../../../crates/bench/compare/burn/batch-submit.patch) passes the refresh, graph launch and report read to one service submission. The control uses separate submissions.
* [Block](../../../../../../crates/bench/compare/cubecl/wait/blocking.patch) changes only the CUDA event creation flag in CubeCL 0.11.4. A host waiting for the event can sleep until completion. Timing stays enabled. See the [CUDA event API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html).
* [Poll first](../../../../../../crates/bench/compare/cubecl/wait/poll.patch) tries up to 64 queries before blocking. Both event experiments use the unmodified CubeCL build as their control.

Each [trace](../../../../../../crates/bench/measurements/samples.md) (`traces.csv`) covers three warm lake fits. All five binaries issued 12 host launches including three graph launches, executed 2,322 kernels, transferred only 420 loss bytes to the host, and made no driver allocations or module calls in this window. Each used three event synchronizations and one context synchronization. The poll trace added 192 queries. Even the last query in each fit found an unfinished event. The clocks differed between traces. Use the traces to count work and the separate pairs below to measure latency.

## Paired Measurements

Use the [rolling protocol](../rolling.md) with fresh processes for each pair, resident batches of 17, 31 hidden units, Double DQN, target updates every eight steps, and seed 41. Each of ten pairs includes 71 training calls and 149 inference calls per worker. All reported losses, Q values, online and target weights, and greedy policies matched the corresponding control.

The [train](../../../../../../crates/bench/measurements/index.md#burn-continuous) and [inference](../../../../../../crates/bench/measurements/index.md#burn-continuous) files retain every pair. Divide each median and P95 by its paired control statistic before taking the median across pairs. Report ratios only where all ten pairs met the 5% endpoint clock limit. The CPU column gives median training CPU microseconds per call for the variant and control. The table describes each set of pairs without testing for equivalence.

| Trial | Change | Task | CPUs | Steps / Group | Fit Median | Fit P95 | CPU Time | Inference Median | Inference P95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cliff39 | Submit together | Cliff | 2 | 35 / 35 | 0.996 | 0.995 | 3,076 / 3,137 | 1.016 | 1.039 |
| short39 | Submit together | Inventory | 2 | 35 / 7 | 0.959 | 0.966 | 4,850 / 5,138 | 0.970 | 0.893 |
| tiny39 | Submit together | Lake | 2 | 11 / 1 | N/A | N/A | N/A | N/A | N/A |
| clk36 | Block | Cliff | 2 | 35 / 35 | 1.042 | 1.046 | 1,415 / 3,144 | 1.662 | 2.444 |
| cold36 | Block | Inventory | 1 | 35 / 35 | 1.045 | 1.010 | 1,461 / 2,419 | 1.768 | 9.634 |
| narrow36 | Block | Lake | 2 | 11 / 1 | N/A | N/A | N/A | N/A | N/A |
| clk40 | Poll first | Cliff | 2 | 35 / 35 | 1.040 | 1.038 | 1,397 / 3,099 | 1.712 | 1.723 |
| cold40 | Poll first | Inventory | 1 | 35 / 35 | 1.043 | 0.914 | 1,444 / 2,409 | 1.915 | 10.958 |
| short40 | Poll first | Lake | 2 | 35 / 7 | 1.096 | 1.115 | 4,399 / 5,167 | 1.783 | 1.614 |

CPU times sum across live threads around the worker request. They include request handling and can exceed elapsed time. On Cliff, service threads with names beginning with `DSD-` used 1,141 / 1,130 µs in the blocking comparison. The drop in total CPU time came mainly from other threads. The inference runs use the same unmodified inference graph in the submission comparison. Their spread illustrates the noise in short calls. CPU allowance and task changed together across rows.

The single-update Lake groups passed the clock check in seven training pairs for `tiny39` and zero for `narrow36`. No inference pair in those trials passed. Do not extrapolate from the longer groups.

## Reproduce

Use the environment in [Replay the Profiles](../rolling.md#replay-the-profiles). Prepare a disposable checkout for each change. Copy the registry source of `cubecl-cuda-0.11.4` to `burn/cubecl-cuda` for the wait tests and point `[patch.crates-io]` in `crates/burn/Cargo.toml` at that directory. Apply `blocking.patch` with `patch -p3` inside that copy, then `poll.patch` for the polling build only. Apply `batch-submit.patch` with `patch -p1` from the root of a separate checkout. Use the same feature list throughout. Keep the original unmodified binary for each control. In the commands below `submit`, `base`, `block`, `poll` and `stock` name the five executables.

```bash
measure() {
    local id=$1 task=$2 workers=$3 steps=$4 group=$5 order=$6
    python3 -B "$bench/control.py" "$7" --reference "$8" --json "$out/$id.json" \
        --cuda --workers "$workers" --engine rolling --inference graph --boundary fit \
        --first-operation train --precondition-with-training --warmup 5 --warmup-ms 2600 \
        --blocks 10 --isolate-workers --order-seed "$order" --repeat 71 --infer-repeat 149 \
        --diagnostics --check-trace --max-clock-spread 0.05 --method double --sync 8 \
        --task "$task" --seed 41 --steps "$steps" --batch 17 --hidden 31 --group-steps "$group"
}
measure cliff39 cliff 2 35 35 230359 "$submit" "$base"
measure short39 inventory 2 35 7 230349 "$submit" "$base"
measure tiny39 lake 2 11 1 230343 "$submit" "$base"
measure clk36 cliff 2 35 35 230307 "$block" "$stock"
measure cold36 inventory 1 35 35 230317 "$block" "$stock"
measure narrow36 lake 2 11 1 230311 "$block" "$stock"
measure clk40 cliff 2 35 35 230457 "$poll" "$stock"
measure cold40 inventory 1 35 35 230459 "$poll" "$stock"
measure short40 lake 2 35 7 230461 "$poll" "$stock"

f=("$out"/{cliff39,short39,tiny39,clk36,narrow36,cold36,clk40,cold40,short40}.json)
for op in train infer; do
    python3 -BS crates/bench/compare/cubecl/conditions.py --operation "$op" --thread-costs \
        "${f[@]}" > "$out/$op.csv"
done
bins=("$base" "$submit" "$stock" "$block" "$poll")
names=(rbase43-35 rb35-35 rstock43-35 rb36-35 rb40-35)
for i in "${!bins[@]}"; do
    bin=${bins[i]}
    profile_control "${names[i]}" --engine rolling --group-steps 35 --sample-clocks --warmup 24
done
python3 -BS "$bench/control_gaps.py" --compare-programs --gemm-symbol sgemm \
    "$out"/prof-{rbase43-35,rb35-35,rstock43-35,rb36-35,rb40-35}.json > "$out/traces.csv"
```
