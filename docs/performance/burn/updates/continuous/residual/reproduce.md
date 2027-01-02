# Reproduce the Othello Student Runs

Run these Bash commands from the repository root. Generate the inputs once and reuse the same files for both workers and every build. The [results](README.md) distinguish profiled kernel durations from elapsed fit times.

## Prepare the Four Training Records

The original CPU run used the Winograd trainer on AArch64 with two Rayon threads. The [panel generator](../../../../../../crates/bench/compare/src/main.rs) solves positions with 14 empty squares. Start with the first 64, 256, or 576 positions from the same 1,000-position panel. The final positions in each subset form the holdout.

```bash
set -e
mkdir -p archives/lab
out=$(mktemp -d archives/lab/residual.XXXXXXXX)
report=docs/performance/burn/updates/continuous/residual
export CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 RAYON_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
panel=archives/lab/othello/positions/endgames-14.json
if [[ ! -f "$panel" ]]; then
  cargo run --release --locked --manifest-path crates/bench/compare/Cargo.toml -- \
    positions "$out" 1000 2026
  panel="$out/endgames-14.json"
fi
digest=b15951fb220c2913a7c87775b6eb2ac4dc3b103d5f0a6f190f9059c0442a2c5d
printf '%s  %s\n' "$digest" "$panel" | sha256sum --check -
python3 -BS - "$panel" "$out" <<'PY'
import json, sys
from pathlib import Path
panel, out = map(Path, sys.argv[1:])
rows = json.loads(panel.read_bytes())
assert len(rows) == 1000 and all(r.keys() == {"moves", "values"} for r in rows)
for n in (64, 256, 576):
    data = json.dumps(rows[:n], separators=(",", ":"))
    (out / f"positions{n}.json").write_bytes(data.encode())
PY

cargo build --release --locked --manifest-path crates/burn/Cargo.toml --features cpu-fast \
  --example othello --target-dir "$out/cpu"
cpu="$out/cpu/release/examples/othello"
"$cpu" --benchmark-packed "$out/positions64.json" 32 8 1 2 roots 1 > "$out/stu2.json"
"$cpu" --benchmark-packed "$out/positions256.json" 64 16 1 2 children 1 \
  --init-seed 31 --shuffle-seed 52 > "$out/stu12.json"
"$cpu" --benchmark-packed "$out/positions256.json" 64 13 2 3 roots 1 \
  --d4-balanced --init-seed 199 --shuffle-seed 210 > "$out/stu18.json"
"$cpu" --benchmark-packed "$out/positions576.json" 64 32 2 2 tree 1 \
  --d4 --init-seed 82 --shuffle-seed 114 > "$out/stu32.json"
```

After the file name, the arguments give the holdout count, width, residual block count, epochs, value source, and warm repetitions. The smallest case uses the default seed of 2026 and the shared shuffle stream. All four cases use batches of 32, Adam with a learning rate of 0.001, and epsilon of 0.00001.

## Verify the Input Bytes

The [fingerprints](../../../../../../crates/bench/measurements/samples.md) (`records.csv`) use SHA-256. The [checker](fingerprints.py) works on the compact [Rust export](../../../../../../crates/burn/examples/othello/training/export.rs). It removes each selected top-level field with its preceding comma. It preserves every other byte, including field order and number formatting.

- `record_sha256` covers the original file, including measured times. The paired runner uses this digest to track its private input copy.
- `untimed_sha256` drops `ms` and `preparation_ms`.
- `replay_sha256` also drops CPU results in `first`, `final`, `losses`, and `repeat_weights_max_spread`. It retains the initial weights, features, labels, positions, batches, and training settings.

New CPU timings change the first hash. CPU arithmetic can also affect the second. Compare the last hash before interpreting a new run as a replay of these inputs.

```bash
python3 -BS "$report/fingerprints.py" "$out" > "$out/records.csv"
diff -u <(cut -d, -f1,4 "$report/records.csv") <(cut -d, -f1,4 "$out/records.csv")
```

## Build the GPU Worker

The measurements used [HW5](../../../../../../crates/bench/measurements/hardware.md) on x86-64 Linux, driver 580.82.07, CUDA 13, and Nsight Systems 2025.3.1.0. The Python 3.13.18 environment included NumPy 2.4.6, JAX 0.12.2 with CUDA support, `jaxlib` 0.12.2, and Pgx 2.6.0. Make the CUDA toolkit, NVML, cuBLAS, `cuBLASLt`, and cuDNN available to the build and the dynamic loader.

Use the same cuDNN 9.24 files for both workers in `matched80`, `shared84` and `heads91`. Confirm that `libcudnn.so` and `libcudnn.so.9` resolve to the same file. The earlier 9.14.0 version applies to the Rust worker alone. In `ranked73`, JAX loaded `libcudnn.so.9`, which resolved to 9.24 on the host. The earlier reports lacked a check of shared file identities.

By default, `heads91` runs the code in your checkout with six process pairs per case. To check a recorded revision or restore `matched80` or `shared84`, follow the [optional source replay](source-replay.md) first. Keep `label` in the same shell. Earlier labels document their original configurations and need their own sources. For example, `ranked73` queries cuDNN rankings while `packed70` uses fixed algorithms. They share the same build flags.

Use a fresh output directory per build. On a separate GPU host, copy the four unchanged records into that directory and set `out` to its absolute path. Keep the CPU and GPU target directories separate.

```bash
report=docs/performance/burn/updates/continuous/residual
bench="$PWD/crates/bench/compare"
export CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 RAYON_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false ARBOLEARN_TEST_CUDA=1
export PYTHONPATH="$bench/training:$bench/python:$PWD/device/bench${PYTHONPATH:+:$PYTHONPATH}"
unset JAX_DISABLE_JIT XLA_FLAGS
label=${label:-heads91}
features=profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt,mlp-plan,profile-rolling,search
case "$label" in
  std58|head61) ;;
  tune59) features+=,autotune ;;
  stable61) export XLA_FLAGS=--xla_gpu_deterministic_ops=true ;;
  dnn68|packed70|ranked73) features+=,cube-dnn ;;
  matched80|shared84|heads91)
    features+=,cube-dnn
    export XLA_FLAGS=--xla_gpu_deterministic_ops=true ;;
  *) exit 1 ;;
esac
cargo build --manifest-path crates/burn/Cargo.toml --release --locked --no-default-features \
  --features "$features" --example othello --target-dir "$out/gpu"
bin="$out/gpu/release/examples/othello"
sha256sum "$bin" "$out"/stu*.json
```

The [paired reports](../../../../../../crates/bench/measurements/samples.md) (`pairs.csv`) identify the exact executable and record by SHA-256. A rebuild can change the executable hash. Each build below used the same executable for its profiles and paired runs.

| Build | Executable SHA-256 |
| --- | --- |
| `ranked73` | `9858d38d10c6caa1cd5ce51f800909596921d18bb281e5be56d30585347d408c` |
| `matched80` | `0e89726494735966cafae5849d2c0feece26ed42adb8c839859a43bcf5cd2659` |
| `shared84` | `588044e0785c3df456b8d8bd8d25379ded2de5af483b444fc11caa0ef394f4b2` |
| `heads91` | `b65b4d1363238a228a54aa29c132e440302f7d88224ace416bea6605432eff22` |

## Collect the CUDA Traces

Use separate worker invocations for profiling. For `heads91`, profile Rust first in the order 12, 32, 18, 2. Run its one JAX profile after the paired fits. The capture range contains three complete fits after the first fit and 450 ms of warmup. The [trace reader](../../../../../../crates/bench/compare/training/control_profile_trace.py) reads each SQLite file and emits a JSON summary. The graph mode captures the graph intervals. Use node mode to measure individual kernels and the union of device activities.

```bash
ns="$out/ns-$label"
mkdir "$ns"
profile_residual_student() {
  local arm=$1 n=$2 group=$3 mode=${4:-node}
  local prefix="$ns/$arm-$label-$n-$group-$mode"
  local worker=("$bin" --student-training)
  if [[ $arm == jax ]]; then worker=(python3 -B -m othello_fit.worker); fi
  nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
    --cuda-graph-trace="$mode" --cuda-memory-usage=true --capture-range=cudaProfilerApi \
    --capture-range-end=stop --export=sqlite -o "$prefix" "${worker[@]}" \
    "$out/stu$n.json" "$group" 3 --warmup-ms 450 --profile > "$prefix.log"
  python3 -BS - "$prefix.sqlite" "$mode" > "$prefix.json" <<'PY'
import json, sys
from pathlib import Path
from control_profile_trace import summarize_trace
report = summarize_trace(Path(sys.argv[1]), whole_graph=sys.argv[2] == "graph")
print(json.dumps(report, allow_nan=False))
PY
}
if [[ $label != stable61 ]]; then
  profile_residual_student rust 12 3
  profile_residual_student rust 32 8
fi
if [[ $label == ranked73 || $label == matched80 || $label == shared84 || $label == heads91 ]]; then
  profile_residual_student rust 18 3
  profile_residual_student rust 2 1
fi
if [[ $label == std58 || $label == stable61 || $label == matched80 ]]; then
  profile_residual_student jax 12 3
  profile_residual_student jax 32 8
fi
if [[ $label == matched80 ]]; then
  profile_residual_student jax 18 3
  profile_residual_student jax 2 1
fi
if [[ $label == std58 ]]; then profile_residual_student rust 12 3 graph; fi
```

## Measure Complete Fits

The [paired runner](../../../../../../crates/bench/compare/python/othello_fit/compare_student.py) launches a fresh process for each worker in each pair. Both use the same record. For example, the Rust command for 12 updates is `"$bin" --student-training "$out/stu12.json" 3 151 --warmup-ms 2200`. The corresponding JAX command starts with `python3 -B -m othello_fit.worker` followed by the same arguments from the record onward.

The helper below takes updates, group size, pair count, repetitions per worker, and the seed for shuffling worker order. Start each measurement with a new result path. These seeds control order only. The training records already contain the weights and batches.

```bash
pair_args=()
measure_residual_student() {
  local n=$1 group=$2 blocks=$3 repeats=$4 seed=$5
  local dest="$out/pairs-$label-$n"
  python3 -B "$bench/python/othello_fit/compare_student.py" "$bin" "$out/stu$n.json" "$dest" \
    --group "$group" --blocks "$blocks" --repeats "$repeats" --warmup-ms 2200 --seed "$seed"
  pair_args+=(--pairs "$label" "$dest")
}
case "$label" in
  std58)
    measure_residual_student 12 3 4 51 101503
    measure_residual_student 32 8 2 25 101504 ;;
  head61|stable61)
    if [[ $label == head61 ]]; then measure_residual_student 12 3 4 151 101603; fi
    measure_residual_student 32 8 4 31 101608 ;;
  packed70|ranked73|matched80|shared84|heads91)
    pairs=4
    if [[ $label == heads91 ]]; then pairs=6; fi
    measure_residual_student 12 3 "$pairs" 151 103003
    measure_residual_student 32 8 "$pairs" 51 103008
    measure_residual_student 18 3 "$pairs" 101 103013
    measure_residual_student 2 1 "$pairs" 401 103018 ;;
esac
```

The fit includes resetting the weights and Adam state, running all groups on resident inputs, and returning the loss history with the final device state ready. Leave `--trace` off for these measurements. Both workers read all losses at the end of each fit. The first fit, warmup, parameter export, and policy check fall outside the pooled median and P95. Process memory comes from a sample after the final timed fit.

In `heads91` the JAX worker drops its references to the original input arrays once the groups are ready. It also drops the previous fit's parameters before each new dispatch. Both changes occur outside the individual fit timer. They can change which arrays stay live, so take care when comparing device memory with earlier runs.

Check both `clock_matched` and `files_matched` in `summary.json`. The clock check needs full coverage on both sides of every pair and at most 5% spread. The file check compares the CUDA libraries that both workers mapped. A missing verdict leaves the files unverified. Keep failed comparisons for diagnosis.

## Export the Tables

The extra 32-update JAX profile for `heads91` checks one workload. The other three workloads have only Rust traces in this run.

```bash
if [[ $label == heads91 ]]; then profile_residual_student jax 32 8; fi
mkdir "$out/tables"
python3 -BS "$report/export.py" --profiles "$label" "$ns" "${pair_args[@]}" \
  --verify-sqlite --out "$out/tables" --write
```

Run the final export with the current [exporter](export.py) and [checks](../../../../../../crates/bench/compare/python/othello_fit/check_student.py), including when the measurements used an earlier source patch. The exporter accepts complete runner output directories or combined reports containing `run`, `pairs`, and `summary`. When a run records `deterministic_ops_requested`, every pair must agree on this setting and the executable digest. Repeat the last command without `--write` to verify a fresh export. Use the [archived checks](README.md#check-the-tables) for the original inputs.

For the `shared84` [ReLU audit](audit.md#reproduce-the-check), [restore the probe interface](source-replay.md#before-the-relu-audit) after timing and profiling if you applied the historical patches.
