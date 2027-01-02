# ReLU on the A16

The patched Burn backend had lower warm median and P95 fit times in all [12 pairs](../../../../measurements/index.md#cubecl-activation) on two fixed [Othello records](../../../../measurements/samples.md) (`../../../../../docs/performance/burn/updates/continuous/residual/records.csv`). Each worker ran first in three of the six pairs per record. Each process kept the record on the GPU, reset the optimizer for each fit and read the loss sequence once at the end. The timed window excluded setup, graph capture, the first fit, warmup and the separate one-step check.

For each row, divide candidate time by base time within each pair and take the median of the six ratios. The range covers the six median ratios. Setup plus first fit varied more than warm replay and favored different workers across pairs.

| Updates | Group | Median Ratio | Range | P95 Ratio | Setup + First Ratio | Optimal Moves |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 3 | 0.9679 | 0.9648--0.9723 | 0.9656 | 0.9735 | 34/64 |
| 32 | 8 | 0.9549 | 0.9543--0.9553 | 0.9558 | 0.9813 | 34/64 |

All pairs passed clock coverage, clock drift, and CUDA library checks. The first loss, first update, full loss sequence, and final weights matched bit for bit in float32. Holdout actions and scores agreed throughout. GPU memory samples were identical within each pair at 102 MiB and 120 MiB respectively. The CSV also lists peak host RSS in MiB.

These timings are exploratory. Six pairs give a minimum one-sided sign probability of 0.015625, above the first Holm threshold of 0.0125 for two warm metrics on two records. Repeated fits within a process share its setup and do not increase the pair count.

## Reproduction

Follow the [worker build](../README.md#reproduce-the-comparison) with the shared [dispatch](../dispatch.patch) and runtime patches. In both workers also override `cubecl-server` and `cubecl-cuda` 0.11.4 with the runtime changes in [owner.patch](../../stream/owner.patch). Apply it with `-p1` in a directory containing the two crate copies named `server` and `cuda`. The base worker `control` uses published `burn-cubecl` 0.22.1. For `precise` apply [relu.patch](../relu.patch) followed by [rows.patch](../rows.patch) to that crate. This comparison measures the two activation patches together.

Run the [paired driver](../pair_native.py) and [analyzer](../analyze_native.py) from the project root with the binaries and records in `$out`.

```bash
study="$PWD/crates/bench/compare/cubecl/activation"
for row in "12 3 151 21413" "32 8 51 21418"; do
  read -r n group repeats seed <<< "$row"
  python3 -B "$study/pair_native.py" "$out/control" "$out/precise" "$out/stu$n.json" \
    --group "$group" --blocks 6 --seed "$seed" --repeats "$repeats" --warmup-ms 2200 \
    > "$out/native-$n-6.json"
done
python3 -BS "$study/analyze_native.py" "$out/native-12-6.json" "$out/native-32-6.json"
```
