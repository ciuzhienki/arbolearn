# Burn Graph Allocation Experiments

**On AArch64 the median training time for `record` was about 4.5% lower on lake.** This was the only case where the simultaneous intervals for both training metrics excluded one. Neither change showed a reliable training advantage on the x86-64 host. A [residual network](#transfer-to-a-residual-network) showed no consistent benefit on either host. Keep both changes experimental.

## What Changed

Both workers use release builds of `q_control` with ordinary Burn for training and prediction. The reference always uses the original `burn-autodiff 0.22.1`. Both patches leave the matrix routines, gradients, optimizer, and synchronization boundaries unchanged. The last two columns give SHA-256 prefixes of the measured binaries.

| Candidate | Expected Effect | `x86_64` | AArch64 |
| --- | --- | --- | --- |
| `stock` | Measure variation when both sides use the same binary | `db01e05e1edd` | `b6dc81baace1` |
| [`leaf`](../../../../crates/bench/compare/burn/autodiff-leaf.patch) | Defer the tables for an isolated leaf until the graph needs them | `4978ba899f94` | `a68b0e92f079` |
| [`record`](../../../../crates/bench/compare/burn/autodiff-record.patch) | Store a step and its checkpoint actions under one key | `1c2c900da655` | `9e9065d815e4` |

The x86-64 [timing table](../../../../crates/bench/measurements/samples.md) (`autodiff.csv`) covers six invocations. Each invocation used one candidate, one workload, and three tasks. Each task used ten fresh process pairs on logical CPU 2 of [HW7](../../../../crates/bench/measurements/hardware.md). Both workers ran separately. Each side went first in five pairs. After warmup each worker supplied 33 training calls and 311 resident inference calls.

* F used the [same Double DQN replays](boundary.md) as the JAX comparison, with batch size 23 and hidden width 53. Each fit returned all 37 losses together.
* S used DQN with 29 updates, batch size 7, and hidden width 37. Each update returned its loss before the next one started.

F and S vary several settings at once, so they cannot isolate the cost of synchronization. All runs used replay seed 41, discount 0.95, learning rate 0.004, and a target update every eight steps. The full replay and workload digests matched across the three candidates for each task and workload.

The checks found zero difference in Q values, every loss, online and target weights, actions, and returns. Repeated predictions and losses also matched exactly. This test covers one replay seed.

## First Host

Rates count thousands of transitions per second at the pooled median time. The last two columns summarize [paired times](../../../../crates/bench/measurements/index.md#burn-cpu-autodiff). Divide the candidate median by the reference median within each pair, then take the median of the ten ratios. Repeat for P95. Values above one mean the candidate took longer. Pooling calls and pairing processes can give different rankings.

| Workload | Candidate | Task | Candidate Rate | Stock Rate | Median Ratio | P95 Ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| F | `stock` | Lake | 577.9 | 570.4 | 0.998 | 1.005 |
| F | `stock` | Cliff | 330.7 | 326.5 | 0.979 | 0.989 |
| F | `stock` | Inventory | 373.4 | 380.3 | 1.032 | 1.009 |
| F | `leaf` | Lake | 380.4 | 459.8 | 1.045 | 1.026 |
| F | `leaf` | Cliff | 495.9 | 328.0 | 0.810 | 0.939 |
| F | `leaf` | Inventory | 550.4 | 549.4 | 0.978 | 1.047 |
| F | `record` | Lake | 567.0 | 582.6 | 1.018 | 1.009 |
| F | `record` | Cliff | 478.6 | 500.6 | 1.232 | 1.470 |
| F | `record` | Inventory | 382.9 | 374.9 | 0.950 | 1.009 |
| S | `stock` | Lake | 197.5 | 195.4 | 0.999 | 0.966 |
| S | `stock` | Cliff | 168.8 | 172.3 | 0.994 | 1.026 |
| S | `stock` | Inventory | 124.5 | 126.4 | 1.009 | 1.022 |
| S | `leaf` | Lake | 206.4 | 130.1 | 0.609 | 0.914 |
| S | `leaf` | Cliff | 129.8 | 138.2 | 1.038 | 1.001 |
| S | `leaf` | Inventory | 135.4 | 131.3 | 0.957 | 0.951 |
| S | `record` | Lake | 128.7 | 132.4 | 1.063 | 1.060 |
| S | `record` | Cliff | 130.2 | 121.5 | 0.985 | 0.919 |
| S | `record` | Inventory | 132.3 | 127.6 | 0.964 | 0.986 |

The smallest adjusted p for a slowdown was 0.65625. Each invocation used Holm correction across 12 one-sided sign tests covering both latency metrics, both operations, and all three tasks. Every [simultaneous 95% interval](../../../../crates/device/bench/_regression/paired.py) included one. With ten pairs and 12 comparisons, these intervals extend to both observed extremes. The experiment leaves room for gains and losses.

* The largest apparent improvement was `leaf` on S for lake. Its median ratio of 0.609 masks three slower pairs, one with a ratio of 1.52. Its P95 ratio was 0.914.
* The largest apparent slowdown was `record` on F for cliff. Its P95 ratio reached 1.470. Three of the ten pairs still favored the candidate on P95.
* The closest result to a consistent improvement was `leaf` on F for cliff. Nine of ten pairs favored it on P95. The ordinary interval was 0.651 to 0.991. The simultaneous interval was 0.569 to 1.559.

Peak RSS ranged from 7.11 to 8.00 MiB across workers. This statistic cannot show how many allocations a patch saved.

### Check the Control

The `stock` comparison on F for cliff shows why a single timing can mislead. Pair 3 gave median times of 1.70 and 2.62 ms. Pair 9 gave 2.78 and 1.76 ms. Both processes in both pairs spent under 1.1% of runnable demand waiting. The Linux counters alone cannot explain this spread.

The original protocol had no scheduler cutoff. Using the [15% threshold](README.md) as a diagnostic, neither side exceeded it in any of the 90 F training pairs. At least one side exceeded it in six of 90 S training pairs and 149 of 180 inference pairs. All observations remain in both files. The prediction timings offer a noisy control for code that only changes differentiation.

## Repeat on AArch64

The [second host](../../../../crates/bench/measurements/samples.md) (`autodiff-arm.csv`) used logical CPU 2 and 16 fresh process pairs per task. The order seed changed to 8291. Both sides went first in eight pairs. For [F](../../../../crates/bench/measurements/index.md#burn-cpu-autodiff) and [S](../../../../crates/bench/measurements/index.md#burn-cpu-autodiff), the full workload and replay digests matched the x86-64 runs. The numerical checks found zero differences within each comparison. Both the training rates in thousands of transitions per second and the latency ratios use the same definitions as above.

| Workload | Candidate | Task | Candidate Rate | Stock Rate | Median Ratio | P95 Ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| F | `stock` | Lake | 394.6 | 392.6 | 0.994 | 0.997 |
| F | `stock` | Cliff | 313.9 | 314.0 | 1.000 | 1.008 |
| F | `stock` | Inventory | 379.5 | 377.6 | 1.003 | 1.006 |
| F | `leaf` | Lake | 394.2 | 392.3 | 1.002 | 1.001 |
| F | `leaf` | Cliff | 316.4 | 311.2 | 0.990 | 0.989 |
| F | `leaf` | Inventory | 381.0 | 380.7 | 1.001 | 1.002 |
| F | `record` | Lake | 407.3 | 390.5 | 0.955 | 0.962 |
| F | `record` | Cliff | 322.0 | 312.6 | 0.975 | 0.982 |
| F | `record` | Inventory | 391.2 | 375.8 | 0.963 | 0.953 |
| S | `stock` | Lake | 138.2 | 137.3 | 0.990 | 0.988 |
| S | `stock` | Cliff | 125.2 | 124.7 | 0.997 | 0.992 |
| S | `stock` | Inventory | 135.9 | 134.8 | 0.991 | 1.003 |
| S | `leaf` | Lake | 142.0 | 138.8 | 0.982 | 0.985 |
| S | `leaf` | Cliff | 125.4 | 125.2 | 0.989 | 0.993 |
| S | `leaf` | Inventory | 137.9 | 134.9 | 0.981 | 0.986 |
| S | `record` | Lake | 142.7 | 137.7 | 0.968 | 0.978 |
| S | `record` | Cliff | 128.5 | 124.1 | 0.969 | 0.960 |
| S | `record` | Inventory | 140.4 | 136.1 | 0.963 | 0.967 |

All 12 training ratios for `record` fell below one. Its paired medians ranged from 0.955 to 0.975, compared with 0.990 to 1.003 for `stock` against itself. Only F on lake cleared the simultaneous interval check. For that case, 15 of 16 pairs favored `record` on each metric. The median ratio was 0.958 when `record` ran first and 0.951 when it ran second.

The simultaneous 95% intervals for F on lake were 0.912 to 0.990 for the median and 0.901 to 0.994 for P95. With 16 pairs the sign intervals for 12 comparisons span the second through fifteenth ordered ratios. Those same bounds still cover a family of 72 comparisons on this host. Every other interval included one. The CSV stores ordinary intervals and Holm probabilities for slowdowns. All those adjusted probabilities were one.

The largest runnable wait share was 2.82% for training. In 200 of 288 inference pairs at least one side exceeded 15%. On F for lake, even resident inference gave a median ratio of 0.973 for `record`, and 15 of the 16 prediction pairs exceeded the wait threshold. Changes in code layout or host load remain possible explanations for part of the observed timing difference.

## Host Allocations on AArch64

The [heap samples](../../../../crates/bench/measurements/index.md#burn-cpu-autodiff) used separate workers on F for lake. Subtract the counts at call seven from the counts at call 31 and divide by 24. These are host allocator totals over four blocks of six calls. Peak RSS in the timing runs ranged from 7.38 to 8.82 MiB.

| Build | Objects per Fit | Bytes per Fit | Objects per Prediction | Bytes per Prediction |
| --- | ---: | ---: | ---: | ---: |
| `stock` | 15,901.5 | 4,214,546 | 29.17 | 11,130 |
| `leaf` | 15,437.5 | 4,154,914 | 29.17 | 11,130 |
| `record` | 15,712.5 | 4,197,602 | 29.17 | 11,130 |

`leaf` avoided 464 allocations and 59,632 bytes per fit. `record` avoided 189 allocations and 16,944 bytes. Both differences held over calls 14 through 31 as well. All six processes had the same live object count at call 31 as at call 13. The patch with larger allocation savings gave less consistent timing gains. The counts alone cannot explain the speed difference.

## Transfer to a Residual Network

The [Othello comparison](../../../../crates/bench/compare/burn/othello.py) used ordinary Burn with one residual block, width eight, and 35,088 parameters. Each [timed fit](../../../../crates/burn/examples/othello/training/fit.rs) formed four batches of 32 solved positions and ran four updates between device synchronizations. Each fit restored the initial weights for that seed and reset Adam. Initialization, parameter export, and scoring fell outside the timer.

Each host ran four pairs of the original binary (AA) and both orders of original A and candidate B (`record`) on six other seeds. For AB and BA divide the candidate worker's warm median by the original worker's. For AA divide the second worker's median by the first. The table gives median ratios by order. For each seed, combine AB and BA with their geometric mean because they share initial weights and shuffle order.

| Host | AA | AB | BA | Median across Seeds | Range across Seeds | Seeds Favoring B |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `x86_64` | 1.232 | 1.006 | 1.003 | 0.981 | 0.909 to 1.278 | 3 of 6 |
| AArch64 | 0.999 | 0.990 | 1.002 | 0.995 | 0.961 to 1.019 | 4 of 6 |

The AB and BA runs gave 12 first fits and 144 warm fits per build and host. Times are in milliseconds. The pooled warm P95 describes repeated calls within workers. We count one comparison per seed. The rate divides total training positions by total warm time. RSS gives the median of whole process peaks in MiB.

| Host | Build | Binary SHA-256 Prefix | First Median | Warm Median | Warm P95 | Positions per Second | RSS |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `x86_64` | A | `3efedaa57c72` | 9.457 | 7.370 | 11.074 | 16,256 | 11.74 |
| `x86_64` | B | `569fe70565d8` | 9.670 | 7.413 | 12.008 | 15,911 | 11.70 |
| AArch64 | A | `86ae2fe0582b` | 14.972 | 13.649 | 14.224 | 9,315 | 13.45 |
| AArch64 | B | `2c3417277f4b` | 14.957 | 13.597 | 13.997 | 9,374 | 13.00 |

On x86-64 the original binary varied substantially against itself. On AArch64 the small latency difference changed direction with execution order. Linux peak RSS includes evaluation and can reflect the Python launcher. In 18 of 24 x86-64 workers comparing builds, the peak exceeded the launcher reading by at most 1 MiB. No AArch64 worker met that condition.

Both hosts had the same input digests in all 16 pairs. Within each pair the separate first update's weights, the last warm fit's four losses, and its final weights matched bit for bit. On 32 held positions both builds averaged 18 optimal actions and 0.75521 mean regret across the six seeds. This checks a short training run.

Use the same dependency path and release features as below with `--example othello`. Set `stock` and `candidate` to the two executables, `panel` to a new data directory, and `cpu` to an available logical CPU. Both hosts used CPU 2. The runner checks the first 128 and last 32 positions against the measured subset digest.

```sh
cargo run --release --manifest-path crates/bench/compare/Cargo.toml -- positions "$panel" 1000 2026
python3 -B -S crates/bench/compare/burn/othello.py "$stock" "$candidate" \
    "$panel/endgames-14.json" --cpu "$cpu" > residual.json
```

## Reproduce the Comparison

In a temporary copy of the project, select a local copy of `burn-autodiff 0.22.1` through `[patch.crates-io]` in `crates/burn/Cargo.toml`. Build the original first. Apply each patch separately to the original source at that same path. Check the dependency path and recompilation in the Cargo output each time. The measured AArch64 build used `crates/burn/bench/q_control.rs` with SHA-256 prefix `f543f77066f1`. Updated learner preparation may change the absolute counts. Save each executable as `q-stock`, `q-leaf`, or `q-record` under `bin`.

```sh
cargo build --release --manifest-path crates/burn/Cargo.toml --features cpu-fast,mlp-plan --example q_control
```

The measured patch SHA-256 prefixes were `620487bf4e25` for `leaf` and `978d821d383d` for `record`. The stored patches have prefixes `eec1d0c1388c` and `532a45ec3735`. Removing a space on eight empty context lines per patch left the resulting Rust sources identical.

Set `repo`, `bin`, and `reports` to absolute paths. Use an empty report directory on each host and select an available logical CPU with `cpu`. Run the six comparisons in order. Keep reports even when a gate fires.

```bash
case "$(uname -m)" in
    x86_64)
        pairs=10 order=8290 prefix=ab phase=x86
        full=(stock record leaf)
        step=(leaf stock record)
        ;;
    aarch64)
        pairs=16 order=8291 prefix=arm-ab phase=arm
        full=(stock leaf record)
        step=(record stock leaf)
        ;;
esac
compare_graph() {
    series=$1
    candidate=$2
    shift 2
    taskset -c "$cpu" python3 "$repo/crates/bench/compare/training/control.py" "$bin/q-$candidate" \
        --reference "$bin/q-stock" --task lake cliff inventory --engine burn \
        --workers 1 --blocks "$pairs" --isolate-workers --sync 8 --first-operation train \
        --repeat 33 --infer-repeat 311 --warmup 3 --warmup-ms 101 \
        --order-seed "$order" --diagnostics --gate "$@" \
        --json "$reports/$prefix-$series-$candidate.json"
}
for build in "${full[@]}"
do
    compare_graph F-DOUBLE "$build" --method double --steps 37 --batch 23 --hidden 53
done
for build in "${step[@]}"
do
    compare_graph S-DQN "$build" --method dqn --boundary step --steps 29 --batch 7 --hidden 37
done
```

In the same Bash session, use a separate output directory to validate each workload group before extracting the individual pairs. Pair numbers start at one. The `rust` columns hold the candidate.

```bash
(
set -eo pipefail
table=autodiff.csv
if [[ "$phase" == arm ]]; then table=autodiff-arm.csv; fi
summary() {
    python3 -B -S "$repo/crates/bench/compare/training/control_table.py" \
        --phase "autodiff $phase" --same-workloads "$@"
}
summary "$reports"/"$prefix"-F-DOUBLE-*.json > "$table"
summary "$reports"/"$prefix"-S-DQN-*.json | tail -n +2 >> "$table"
export_pairs() {
    PYTHONPATH="$repo/crates/device/bench" python3 -B -S - "$@" <<'PAIRS'
import csv, json, pathlib, statistics, sys
from _timing import p95

out = csv.writer(sys.stdout, lineterminator="\n")
fields = ("median_ns", "p95_ns", "runnable_share")
sides = ("rust", "reference")
out.writerow(["trial", "task", "op", "pair", "first"] +
             [f"{side}_{k}" for side in sides for k in fields])
for path in map(pathlib.Path, sys.argv[1:]):
    for trial in json.loads(path.read_text())["results"].values():
        for op in ("train", "infer"):
            case = trial[op]
            for i, start in enumerate(trial["starts"]):
                row = [path.stem, trial["spec"]["task"], op, i + 1, start["first"]]
                for side in sides:
                    times = case[side]["blocks_ns"][i]
                    row.extend([statistics.median(times), p95(times),
                                case["scheduler"][side]["share"][i]])
                out.writerow(row)
PAIRS
}
if [[ "$phase" == arm ]]; then
    export_pairs "$reports"/arm-ab-F-DOUBLE-*.json > autodiff-arm-f.csv
    export_pairs "$reports"/arm-ab-S-DQN-*.json > autodiff-arm-s.csv
else
    export_pairs "$reports"/ab-*.json > autodiff-pairs.csv
fi
)
```

For each AArch64 binary, set `build` to its label and `op` to `train` or `infer`. Use a separate process with `gperftools` on Linux. Each capture needs a fresh output prefix. Run all six before exporting the counters.

```sh
name="$reports/heap-arm-$build-$op"
taskset -c "$cpu" python3 "$repo/crates/bench/compare/training/control_profile.py" \
    --program "$bin/q-$build" --output "$name" --cpu --workers 1 \
    --task lake --method double --engine burn --steps 37 --batch 23 --hidden 53 \
    --sync 8 --warmup 7 --seed 41 --operation "$op" --heap --memory-blocks 4 \
    --repeat 6 > "$name.json"
```

```sh
python3 -B -S - "$reports"/heap-arm-*.json > autodiff-heap.csv <<'HEAP'
import csv, json, pathlib, sys

out = csv.writer(sys.stdout, lineterminator="\n")
counts = ("allocated_objects", "allocated_bytes", "live_objects", "live_bytes")
out.writerow(["trial", "binary", "replay", "calls", *counts])
for path in map(pathlib.Path, sys.argv[1:]):
    item = json.loads(path.read_text())
    for sample in item["samples"]:
        out.writerow([path.stem, item["program_sha256"][:12], item["replay_sha256"][:12],
                      sample["calls"], *(sample["host"][k] for k in counts)])
HEAP
```
