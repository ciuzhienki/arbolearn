# Timing the Recorded Learner

On [HW5](../../../../../crates/bench/measurements/hardware.md), grouping all 35 updates in one recorded Burn fit brought the median within 4% of a single JAX compilation on each of three tasks. The [paired intervals](../../../../../crates/bench/measurements/samples.md) (`rolling-evidence.csv`) leave four of twelve comparisons open at a 5% margin. They cover the cliff training median and all three training P95s. These results concern an experimental [recorded learner](rolling.md) for resident batches.

[Changing the CUDA event wait](wait/README.md) reduced host CPU time and increased latency on this device. The timing results below use the default waiter.

## One Call per Fit

Both learners start each timed fit from the same weights, reset moments, update the target every eight steps and return all 35 losses. The JAX worker now combines initialization and the scan under one `jit` when the observation boundary covers the fit. For shorter groups it carries the full optimizer state between calls. The [new trace](../../../../../crates/bench/measurements/samples.md) (`joined-traces.csv`) recorded one compilation for the first fit, 108 host launch calls and 10 synchronization calls across three warm fits. The [earlier trace](../../../../../crates/bench/measurements/samples.md) (`rolling-traces.csv`) had two compilations, 114 launches, and 13 synchronizations. Both returned 420 bytes and uploaded zero bytes during warm fits.

The [timing table](../../../../../crates/bench/measurements/samples.md) (`rolling.csv`) includes both versions. The figures below use the combined JAX call (`p32joined`). Each cell gives **Rust / JAX**. Latencies pool 12 fresh process pairs per task. Each pair included 79 timed fits and 151 inference calls per worker. Each fit processed 595 transitions. Fit times use milliseconds and inference times use microseconds. Inference used resident inputs and returned Q values to the host. The inference times include framework dispatch.

| Task | Fit Median | Fit P95 | Transitions per Second | Inference Median | Inference P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lake | 2.401 / 2.439 | 2.485 / 2.545 | 247,771 / 243,985 | 37.8 / 438.4 | 59.3 / 547.9 |
| Cliff | 2.571 / 2.537 | 3.029 / 3.338 | 231,427 / 234,486 | 38.5 / 452.9 | 61.8 / 561.6 |
| Inventory | 2.437 / 2.539 | 2.522 / 2.673 | 244,201 / 234,363 | 38.1 / 445.3 | 57.4 / 530.7 |

The [memory readings](../../../../../crates/bench/measurements/samples.md) (`rolling-memory.csv`) include the worker and its runtime. Peak host RSS reached 354 to 359 MiB for Rust and 777 to 784 MiB for JAX. Observed GPU residency was 144 to 146 MiB and 376 MiB respectively. These snapshots can miss temporary allocations.

## What Remains Uncertain

The evidence check pairs workers by run. It requires the upper bound for the median ratio across pairs, the pooled ratio and every pooled ratio after leaving one pair out to stay at or below 1.05. The interval accounts for the family of comparisons in each invocation. With the combined JAX call the paired median latency ratios were 0.986, 1.019 and 0.962. Each worker passed the [endpoint clock check](../../../../../crates/bench/measurements/samples.md) (`rolling-clocks.csv`). Clocks can still vary inside a block.

* The earlier JAX call (`p29test35`) left only the cliff P95 open. A [second cliff run](../../../../../crates/bench/measurements/index.md#burn-continuous) used 20 fresh pairs (`p31cliff`). Its paired P95 ratio was 0.926 with a family interval of 0.910 to 1.162. The pooled ratio was 1.035. In all seven pairs where the Rust P95 was higher, Rust threads spent 44 to 48% of their CPU demand waiting while runnable. The other 13 were below 3.5%. This observation came after the experiment. It cannot establish a cause. All pairs remain in the analysis.
* Two additional cases passed all four comparisons with the earlier worker. Inventory used 128 rows, 127 hidden units and groups of eight (`p30wide`). Lake used five rows, 61 hidden units and groups of 32 over 128 DQN steps (`p30long`). Median fits took 3.263 / 4.758 ms and 6.184 / 8.007 ms respectively.
* Only two of ten training pairs met the clock limit for single-row, single-update groups (`p30one`). None met it for fixed returns (`p30labels`). The clock table retains these trials. Both require another measurement.

The [quality sample](../../../../../crates/bench/measurements/index.md#burn-continuous) used eight different seeds on each task. All 24 greedy policies agreed with JAX after 35 updates, including their average and starting returns. Maximum absolute differences were 2.39 × 10⁻⁷ for Q, 1.91 × 10⁻⁶ for loss and 1.27 × 10⁻⁷ for weights, rounded up. The single pair with three repetitions per seed only checks accuracy. Longer training can reveal drift.

## Reproduce the Comparisons

Start with the [profile setup](rolling.md#replay-the-profiles) in Bash, including the copy of the earlier worker. Keep the same executable in both comparisons. Save reports even when a gate fails. The commands use the build flags and controls from the measurements. Binary and worker digests identify each run.

```bash
current=crates/bench/compare/training
earlier="$old/bench/compare/training"
base=(--cuda --workers 2 --engine rolling --boundary fit --inference graph \
      --first-operation train --jax-powi --jax-controls)
primary=(--method double --steps 35 --sync 8 --batch 17 --hidden 31 --group-steps 35)
measure_control() {
  local worker=$1 key=$2 blocks=$3 repeats=$4 inference=$5 order=$6
  shift 6
  python3 -B "$worker/control.py" "$bin" "${base[@]}" --precondition-with-training \
    --warmup-ms 2200 --warmup 5 --repeat "$repeats" --infer-repeat "$inference" \
    --blocks "$blocks" --order-seed "$order" --max-clock-spread 0.05 \
    --diagnostics --gate --isolate-workers --json "$out/$key.json" "$@" \
    || { test -s "$out/$key.json" && echo "Review $key" ; }
}
measure_control "$earlier" p29test35 12 79 151 230013 "${primary[@]}" --seed 41 --task lake cliff inventory
measure_control "$earlier" p31cliff 20 79 151 230091 "${primary[@]}" --seed 41 --task cliff
measure_control "$current" p32joined 12 79 151 230117 "${primary[@]}" --seed 41 --task lake cliff inventory
extra_case() {
  measure_control "$earlier" "$1" 10 53 97 230017 --task "$2" --method "$3" --seed "$4" \
    --steps "$5" --batch "$6" --hidden "$7" --sync "$8" --group-steps "$9"
}
extra_case p30wide inventory double 281 32 128 127 7 8
extra_case p30long lake dqn 199 128 5 61 13 32
extra_case p30one lake double 173 11 1 19 4 1
extra_case p30labels cliff returns 953 35 17 31 3 7

python3 -B "$current/control.py" "$bin" "${base[@]}" "${primary[@]}" \
  --warmup 2 --repeat 3 --infer-repeat 3 --blocks 1 --policy-gate --check-trace \
  --task lake cliff inventory --seed 619 647 733 947 1009 1031 1153 1277 --json "$out/p32seeds.json"
bench=$current
joined=(--jax --engine rolling --group-steps 35 --warmup 24 --jax-powi --jax-controls)
profile_control jx32-35 "${joined[@]}" --sample-clocks
profile_control compile32-35 "${joined[@]}" --compilations
python3 -BS "$current/control_gaps.py" --gemm-symbol sgemm \
  "$out"/prof-{jx32-35,compile32-35}.json > "$out/joined-traces.csv"
reports=("$out"/{p29test35,p30wide,p30long,p31cliff,p32joined}.json)
python3 -BS "$current/control_table.py" --phase group "${reports[@]}" > "$out/rolling.csv"
python3 -BS "$current/control_table.py" --phase group --memory "${reports[@]}" > "$out/rolling-memory.csv"
python3 -BS "$current/control_table.py" --phase quality "$out/p32seeds.json" > "$out/rolling-quality.csv"
python3 -BS "$current/control_evidence.py" --margin 0.05 "${reports[@]}" > "$out/rolling-evidence.csv"
conditions=crates/bench/compare/cubecl/conditions.py
python3 -BS "$conditions" --clocks-only "${reports[@]}" "$out"/{p30one,p30labels}.json > "$out/rolling-clocks.csv"
python3 -BS "$conditions" "$out/p31cliff.json" > "$out/cliff-pairs.csv"
```
