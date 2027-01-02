# Grouped Training with Donated JAX Buffers

On [HW5](../../../../../crates/bench/measurements/hardware.md), **JAX trained faster and Burn finished the first fit sooner** on lake, cliff, and inventory. Each fit started from resident weights and ran 35 Double DQN updates on prepared batches. Burn recorded the gradient and ran Adam outside that graph. JAX 0.12.2 compiled initialization separately and reused one scan with donated state. Even a single group of 35 used this split. The [default JAX comparison](../../../../../crates/bench/compare/training/control_jax.py) compiles both together.

## Steady Training

Each [timing pair](../../../../../crates/bench/measurements/index.md#burn-continuous) used fresh processes sharing two logical CPUs. Each worker warmed up five times and timed 35 fits. JAX supplied at least 1.8 seconds of extra training before each block. Burn ran first in pairs 1 and 4. The table includes all pairs. Times in milliseconds pool 140 fits per backend and task at each width. For both the median and P95, we computed the Burn/JAX ratio within each pair and took the median of the four ratios.

| Task | Width | Clock Matches | Burn Median | JAX Median | Median Ratio | P95 Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lake | 7 | 4 | 20.11 | 5.40 | 3.71 | 3.48 |
| Cliff | 7 | 1 | 21.56 | 5.33 | 3.98 | 5.18 |
| Inventory | 7 | 3 | 22.34 | 5.39 | 4.18 | 4.62 |
| Lake | 35 | 4 | 20.96 | 2.92 | 7.08 | 7.64 |
| Cliff | 35 | 4 | 20.77 | 2.97 | 6.88 | 8.97 |
| Inventory | 35 | 4 | 21.76 | 3.05 | 7.15 | 7.52 |

At width 7, four pairs exceeded the 5% SM clock limit. At width 35, every endpoint read 1590 MHz, yet runnable wait reached 34.8% of Burn thread demand on cliff. Sampling endpoints misses changes within a block. The widths ran in order, with shared warmup and four pairs per task. This measures sensitivity to those conditions. It cannot isolate the effect of width or establish a performance gate.

## Startup and Accuracy

The [outcomes](../../../../../crates/bench/measurements/samples.md) (`outcomes.csv`) report pooled P95, transitions per second, peak process RSS, and GPU residency after training and inference. The highest GPU readings were 138 MiB for Burn and 376 MiB for JAX. Setup plus first fit took 1.18 to 1.71 seconds for Burn and 2.12 to 2.28 seconds for JAX across the six cases. These are medians of sums within workers. They exclude process startup and scoring.

Both workers chose the same greedy actions in all 24 pairs and matched the mean and start returns. Absolute differences stayed below `1.91e-6` for losses, `6.32e-6` for Q values, and `5.97e-7` for final online and target weights. Each task used only seed 41.

The [separate lake traces](../../../../../crates/bench/measurements/samples.md) (`traces.csv`) at width 7 each returned 420 bytes in three fits with no uploads. Burn issued 105 copies to the host and JAX issued 15. JAX repeated the [donation result](README.md#jax-buffer-donation) of 15,792 bytes between device buffers. The trace field `transfers.dtod.bytes` records that total. Clock samples read 630 MHz for Burn and 930 MHz for JAX, so the trace durations cannot establish a speed ratio.

Separate lake compiler logs at both widths recorded one JAX compilation in setup, one in inference, two in the first fit, and none in four further warmups or three repeats. CUDA module calls alone cannot establish whether Burn recompiled.

## Reproduce the Checks

Use the [pilot build](README.md#repeat-the-measurements) and a new output directory. SHA-256 prefixes were `5b474c57fc3e` for the executable, `33ff54a9fac5` for the JAX worker, and `105a0cc30a96` for the profiler. Run in Bash from the repository root.

```bash
out=$(mktemp -d)
bench=crates/bench/compare/training
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
common=(--workers 2 --method double --seed 41 --steps 35 --batch 17 --hidden 31
        --sync 8 --engine gradient --boundary fit --inference graph --jax-unroll 1)
for worker in burn jax; do
  extra=()
  if [ "$worker" = jax ]; then extra=(--jax); fi
  name="$out/g18b$worker"
  python3 "$bench/control_profile.py" --program "$bin" --output "$name" "${common[@]}" \
    --task lake --group-steps 7 --warmup 56 --repeat 3 --sample-clocks "${extra[@]}" > "$name.json"
done
for width in 7 35; do
  python3 "$bench/control.py" "$bin" "${common[@]}" --cuda --task lake cliff inventory \
    --first-operation train --precondition-with-training --warmup-ms 1800 --warmup 5 \
    --repeat 35 --infer-repeat 101 --blocks 4 --order-seed 76210 --max-clock-spread 0.05 \
    --diagnostics --check-trace --no-isolate-workers --warmup-source peer \
    --group-steps "$width" --json "$out/g18btrain$width.json"
done
for width in 7 35; do
  name="$out/log18w$width"
  python3 "$bench/control_profile.py" --program "$bin" --output "$name" "${common[@]}" \
    --task lake --group-steps "$width" --warmup 4 --repeat 3 --compilations --jax > "$name.json"
done
```

Width 7 returned status 2 for clock mismatches. Width 35 returned 0. Check each status before exporting diagnostics. Set `out` to the report directory to rebuild the tables offline.

```bash
reports=("$out"/g18btrain{7,35}.json)
python3 crates/bench/compare/cubecl/conditions.py "${reports[@]}" > training.csv
python3 crates/bench/compare/training/control_gaps.py --gemm-symbol 'volta_sgemm_,gemmSN_' \
  "$out"/g18b{burn,jax}.json "$out"/log18w{7,35}.json > traces.csv
python3 -BS - "${reports[@]}" > outcomes.csv <<'PY'
import csv, json, sys
from pathlib import Path
out = csv.writer(sys.stdout, lineterminator="\n")
sides = ("rust", "jax")
fields = ("median_us", "p95_us", "per_second", "ready_ms", "peak_mib", "gpu_mib", "mean", "start")
out.writerow(["trial", "case", "loss_gap", "q_gap", "online_gap", "target_gap", "disagreements",
              *(f"{side}_{field}" for side in sides for field in fields)])
for path in map(Path, sys.argv[1:]):
    for case, t in json.loads(path.read_text())["results"].items():
        train, w = t["train"], t["weight_gap"]
        row = [path.stem, case, train["gap"]["max_abs_loss"], train["gap"]["max_abs_q"],
               w["online"], w["target"], len(train["policy_disagreement_pairs"])]
        for side in sides:
            a, m = train[side], t["memory"][side]
            row.extend([a["median_us"], a["p95_us"], round(a["per_second"]), t["ready_ns"][side] / 1e6,
                        m["peak_mib"], m["gpu_resident_mib"], a["quality"]["mean"], a["quality"]["start"]])
        out.writerow(row)
PY
```
