# Reproduce the DQN Projection Study

The [A16 results](../../../../../../../docs/performance/burn/profiling/a16-live-groups/layouts/README.md) separate two workloads. One continues a trained learner. The other restarts a fit with resident replay. Keep them separate when comparing to JAX.

## Stage the Continuing Learners

Use the Linux CUDA and Python setup in [the parent experiment](../README.md). Work from the repository root. The script restores the earlier source tree, checks Burn 0.22.1, and applies the optimizer experiment and then the named [layout](variants.py) in a fresh directory. Let the compiler reuse dependency builds. Preserve each test binary before building the next one.

```sh
set -eu
study=$PWD/crates/bench/compare/cubecl/optimizer-state/live
base=$(mktemp -d)
mkdir "$base/bin" "$base/anchors"
crate=$(find "${CARGO_HOME:-$HOME/.cargo}/registry/cache" -name burn-optim-0.22.1.crate -print -quit)
export CARGO_TARGET_DIR="$base/target" CARGO_INCREMENTAL=0 MCTS_TEST_CUDA=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=false XLA_PYTHON_CLIENT_PREALLOCATE=false
for name in separate joined rows mapped alias fp32 ws; do
  python3 -BS "$study/stage.py" "$base/$name" "$crate" --layout "$name" --build
  cp "$base/$name/worker" "$base/bin/$name-tests"
done
```

Record the complete baseline losses and parameters first. Hold the device exclusively during measurements. The [runner](run.py) starts one process per arm in every block. Two repeats of all six permutations give 12 blocks for three arms. The two-arm precision experiment uses six repeats.

```sh
(
  cd "$base/separate"
  export PYTHONPATH="$PWD/device/bench:$PWD/crates/bench/compare/training"
  for task in lake cliff; do
    MCTS_LIVE_VALUES_PATH="$base/anchors/separate-$task.json" ./worker \
      --ignored --test-threads=1 --nocapture --exact "dqn::rolling::timing::live_timing_$task"
  done
  panel() {
    label=$1
    shift
    python3 -B "$study/layouts/run.py" "$base/raw-$label" \
      "$base/anchors/separate-lake.json" "$base/bin" "$@"
  }
  panel baseline separate joined jax4
  panel rows rows joined separate
  panel precision joined fp32 --repeats 6
  panel mapped mapped joined separate
  panel alias alias mapped joined
  panel resident separate alias jax4
)
```

For Nsight Systems use the [parent profiling procedure](../README.md#match-gpu-events-to-groups) with one export per arm at both detail levels. Name each SQLite file after its arm. Substitute the arm's test binary for the Rust worker and use the same Lake anchor throughout. Profile JAX with unroll four and default XLA settings. Extract the graph totals and kernel classes with the same checker.

```sh
python3 -BS "$study/activity.py" "$base/graph" "$base/node" \
  --arms separate joined jax4 rows mapped alias > "$base/activity.json"
```

## Score the Trajectories

Score on a CPU after the GPU measurement. Build the CPU `q_control` executable as in [the parent study](../README.md) and set `cpu` to its absolute path. [The exporter](report.py) validates each worker and the order, checks each Rust trajectory against the anchor, and evaluates both policies for each JAX process. The JAX oracle uses f64 for scoring. Training uses f32.

```sh
export JAX_PLATFORMS=cpu
save() {
  label=$1
  shift
  python3 -B "$study/layouts/report.py" save "$base/raw-$label" \
    "$base/anchors/separate-lake.json" "$base/$label.json" "$@" --program "$cpu"
}
save baseline separate joined jax4
save rows rows joined separate
save precision joined fp32 --repeats 6
save mapped mapped joined separate
save alias alias mapped joined
save resident separate alias jax4
```

The saved panels retain process order, timings, peak host RSS, and trajectory checks. For an offline timing review the Python standard library suffices.

```sh
d=docs/performance/burn/profiling/a16-live-groups/layouts
for label in baseline rows precision mapped alias resident; do
  python3 -BS "$study/layouts/report.py" summary "$d/$label.json"
done
python3 -BS "$study/layouts/test_panel.py"
```

## Diagnose the Rejected Workspace

The workspace arm first failed the exact Rust trajectory check. Run its own paired trajectory test separately to retain the differing states. These are diagnostic commands. Inspect failures before comparing the files. On the A16 both first commands failed, and the paired test failed for Cliff after writing the snapshots. The final check must pass with each worker's own data.

```sh
mkdir "$base/rejected"
for task in lake cliff; do
  candidate="$base/rejected/$task.json"
  test_case="dqn::rolling::timing"
  worker="$base/bin/ws-tests"
  log="$base/rejected/difference-$task.log"
  MCTS_LIVE_VALUES_PATH="$base/anchors/separate-$task.json" "$worker" \
    --ignored --test-threads=1 --nocapture --exact "${test_case}::live_solo_$task" \
    > "$log" 2>&1 || cat "$log"
  MCTS_LIVE_VALUES_PATH="$candidate" "$worker" --ignored --test-threads=1 \
    --nocapture --exact "${test_case}::live_timing_$task" || test -s "$candidate"
  MCTS_LIVE_VALUES_PATH="$candidate" "$worker" --ignored --test-threads=1 \
    --nocapture --exact "${test_case}::live_solo_$task"
done
JAX_PLATFORMS=cpu python3 -B "$study/layouts/drift.py" \
  "$base/rejected" "$base/anchors" "$cpu" > "$base/drift.json"
```

## Reproduce the Short Fits

Start from the repository root with the same `study`, `base`, and environment as [above](#stage-the-continuing-learners). Set `JAX_PLATFORMS=cuda` after CPU scoring. For the [broad JAX comparison](../../../../../../../docs/performance/burn/profiling/a16-live-groups/layouts/controls/README.md#jax-comparisons) alone, create `$base/bin` and skip the continuing learner builds. The following steps create three independent copies with the published optimizer. The [worker patch](worker.patch) restores the comment wrapping that identifies the archived JAX worker. The [earlier build](current.patch) used separate inputs for the backward pass.

```sh
python3 -BS - "$base" <<'PY'
from pathlib import Path
import shutil
import sys
sys.path.insert(0, "crates/bench/compare/cubecl/workspace")
import prepare
root = Path(sys.argv[1])
panel = Path("crates/bench/compare/cubecl/optimizer-state/live/layouts").resolve()
stock = root / "stock"
stock.mkdir()
prepare.copy_source(stock)
for name in ("crates/bench/compare/training", "crates/device/bench"):
    for path in Path(name).rglob("*.py"):
        (stock / path).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, stock / path)
prepare.apply(stock, str(panel / "worker"))
for name in ("current", "prefix"):
    tree = root / name
    shutil.copytree(stock, tree)
    for folder in ("crates/burn/src", "crates/burn/bench"):
        shutil.copytree(folder, tree / folder, dirs_exist_ok=True)
    if name == "current":
        prepare.apply(tree, str(panel / name))
PY

features=profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt,mlp-plan,profile-rolling,search,cube-dnn
build_control() (
  name=$1
  shift
  cd "$base/$name"
  cargo build --locked --release --manifest-path crates/burn/Cargo.toml \
    --no-default-features --features "$features" --example q_control "$@"
  cp "$CARGO_TARGET_DIR/release/examples/q_control" "$base/bin/$name"
)
for name in stock current prefix; do
  build_control "$name"
done
```

Only the earlier experiments with the optimizer candidate require the other executables. Use the individual source trees from [the continuing study](#stage-the-continuing-learners).

```sh
for name in separate joined rows mapped alias ws; do
  build_control "$name" --config "patch.crates-io.burn-optim.path='$base/$name/state/candidate'"
done
```

The [command generator](fits.py) joins [three settings missing from the timing export](../../../../../measurements/samples.md) (`fits.csv`) to each trial by name. Omit the names to print all 36 commands. Inspect the output before running on an exclusive GPU. Each command measures both training and inference. Keep the individual JSON reports even when the timing gate reports a slowdown.

```sh
panel=$study/layouts
export JAX_PLATFORMS=cuda
out=$base/broad
mkdir "$out"
python3 -BS "$panel/fits.py" --bin "$base/bin" --out "$out" \
  broad-lake-148 broad-inventory-148 broad-cliff-148 > "$base/commands.sh"
cat "$base/commands.sh"
(cd "$base/stock" && bash "$base/commands.sh")
```

The exporter uses one directory per comparison. Run it after collecting all three reports. Use another label pair with `--panel` for other trials. The [profile instructions](../../../../../../../docs/performance/burn/profiling/a16-live-groups/layouts/profile/README.md) use the same three published optimizer binaries.

```sh
training=crates/bench/compare/training
python3 -BS "$training/control_table.py" --phase a16-148 "$out"/*.json > "$out/timings.csv"
python3 -BS "$training/control_table.py" --phase a16-148 --memory "$out"/*.json > "$out/memory.csv"
python3 -BS "$training/control_evidence.py" --margin 0.05 "$out"/*.json > "$out/evidence.csv"
python3 -BS "$panel/controls.py" save "$base/export" --raw --panel "$out" prefix/jax
```

To review the archived results offline without a GPU or JAX, run the following from the repository root.

```sh
panel=crates/bench/compare/cubecl/optimizer-state/live/layouts
saved=docs/performance/burn/profiling/a16-live-groups/layouts/controls
python3 -BS "$panel/controls.py" summary "$saved"
python3 -BS "$panel/test_controls.py"
```

## Additional Fresh Fit Shapes

[Trials ending in 232](../../../../../../../docs/performance/burn/profiling/a16-live-groups/layouts/shapes/README.md) use the published optimizer on the Rust side. Follow [the short fit build](#reproduce-the-short-fits) for `prefix` with the same features. The [JAX worker patch](worker.patch) restores the measured comment wrapping. The [checker](shapes.py) uses only the Python standard library. Run from the repository root.

```sh
panel=crates/bench/compare/cubecl/optimizer-state/live/layouts
python3 -BS "$panel/shapes.py"
python3 -BS "$panel/test_shapes.py"
```

To compare with the original reports, set `source_dir` to a directory containing `shapes/{irregular,single,tiny}-232.json`, `prefix.sha256` and `versions.txt`. The first command recomputes the tables from every measured call, compares the results to the archive and checks the report hashes. The second writes a separate copy to a new directory. Neither starts a GPU worker.

```sh
python3 -BS "$panel/shapes.py" --source "$source_dir"
python3 -BS "$panel/shapes.py" --source "$source_dir" --save --archive "$base/export-232"
```

To print the three measurement commands, supply absolute paths for the directory holding the `prefix` executable and for a new report directory. Run the commands from the staged source tree on an exclusive GPU with the same environment as the [earlier controls](#reproduce-the-short-fits). Preserve all reports, including failures. Repeated measurements will have different hashes. The archive checks the specific settings, clock endpoints, and policy agreement observed here. For another run, use the general timing, memory, and evidence exporters above.

```sh
python3 -BS "$panel/shapes.py" --commands "$base/bin" "$base/shapes"
```
