# Continuing a Resident DQN Fit

[Results and limitations](../../../../../../docs/performance/burn/profiling/a16-live-groups/README.md) cover two training tasks and two separate performance comparisons. This directory stages the [typed optimizer experiment](../README.md) on a disposable source tree. It changes no published dependency or learner.

The [projection study](layouts/README.md) reuses the same continuing learners to test changes to Double DQN evaluation and compare them with repeated fits.

## Build the Workers

Use a CUDA worker with the prerequisites from the [workspace study](../../../../../../docs/performance/burn/profiling/a16-workspace/README.md). Run the commands from the repository root. The A16 used JAX 0.12.2 and NumPy 2.5.5. Give each build a fresh source directory. Reuse a Cargo cache. Keep each runnable executable as `worker` in its own tree. The build command also runs the CUDA group tests, including rollback, independent clocks, and reuse after an invalid update.

```sh
set -eu
study=crates/bench/compare/cubecl/optimizer-state/live
base=$(mktemp -d)
crate=$(find "${CARGO_HOME:-$HOME/.cargo}/registry/cache" -name burn-optim-0.22.1.crate -print -quit)
export CARGO_TARGET_DIR="$base/target" CARGO_INCREMENTAL=0
for mode in paired values solo; do
  python3 -BS "$study/stage.py" "$base/$mode" "$crate" --mode "$mode" --build
done
```

Omit `--build` to check every patch without compiling. The parent script checks the package digest before extraction. The [library patch](live.patch) wires [state import](state.rs), [one grouped update](live.rs), and [the DQN adapter](continuation.rs) into this private build. The optional `trace` mode adds the Rust trace test to `values`. The `solo` tree already contains that test.

### Check the Source Revision

Both this worker and the [published optimizer](../published/README.md) use [the same staging code](stage.py). The archived group source selects the original [layout](../../workspace/prepare.py) and [prediction](../../prediction-prefix/restore.sh) checks and the unchanged `live.patch`. For the later source with optional inputs, staging verifies the patches and source digests before and after restoration. It substitutes [one file](groups.patch) in the patch stream. A fixed sequence may reuse bound inputs. A live group must supply a nonempty input for every slot on every call. Missing or mismatched inputs fail before launch.

For sources with a [shared column implementation](../../../../../burn/src/_capture/groups/column.rs), staging verifies that file separately and restores the earlier DQN file in the private tree. The restored tree must pass the original source checks before the layout patches run.

The [profiler patch](profiles.patch) reverses the extraction of `nsys_command` in the temporary copy. All five Python control files must match the archived digests. Use `python3 -BS "$study/test_stage.py"` from the repository root to check the current source and rejection cases without CUDA or Cargo. Rebuilding from newer sources cannot establish the identity of a historical binary.

## Record Fresh Processes

Keep the GPU exclusive. Use a fixed CPU affinity and the same device for all workers. Prepare the anchors before timing. The [monitor](measure.py) uses a new child for every RSS observation and alternates Rust first with JAX first. Each command creates a new directory. Keep the raw logs even for failures.

```sh
a="$base/anchors"
python3 -B "$study/measure.py" anchor "$base/values" "$a"
python3 -B "$study/measure.py" run 61 "$base/values" "$base/p61" "$a"
python3 -B "$study/measure.py" run 65 "$base/solo" "$base/p65" "$a"
python3 -B "$study/measure.py" run 70 "$base/solo" "$base/p70" "$a"
```

Panel 61 uses both Rust learners and a deterministic JAX scan. Panel 65 isolates the Rust candidate and uses the faster default XLA settings found in the pilot. Panel 70 checks reproducibility across four fresh processes with two trajectories each. The monitor finishes the panel and exits with a failure if a numerical comparison fails. Distinguish a complete failing panel from a missing report or crashed worker.

The Rust comparison in [gradient.jsonl](../../../../measurements/index.md#burn-a16-live-groups) predates detailed exports. To repeat it, use the `paired` tree. For each of 12 rounds invoke a fresh process per task, first Lake then Cliff on odd rounds and the reverse on even rounds. Run a separate pilot round. The [paired patch](paired.patch) removes diagnostic exports. Save the single `MCTS_LIVE_GROUP` record from each successful process as the `report` field alongside its one-based `round` and `exit`.

```sh
"$base/paired/worker" --ignored --nocapture --test-threads=1 \
  --exact dqn::rolling::timing::live_timing_lake
```

## Audit the Raw Files

The [auditor](pairs.py) verifies both Rust and JAX logs, input hashes, the control schedule, every saved comparison, and process affinity. A separate CPU `q_control` worker scores greedy policies with the original legal order. It expects the same features and action masks. This step uses CPU JAX for a common f64 projection. The standard library suffices to review [the compact archive](../../../../measurements/index.md#burn-a16-live-groups).

```sh
cargo build --release --locked --manifest-path crates/burn/Cargo.toml \
  --features cpu-fast,mlp-plan --example q_control
cpu="$CARGO_TARGET_DIR/release/examples/q_control"
python3 -B "$study/pairs.py" "$cpu" "$a" "$base/pairs.jsonl" \
  "$base/p61" "$base/p65" "$base/p70"
python3 -BS "$study/summary.py" --pairs "$base/pairs.jsonl"
python3 -BS "$study/summary.py"
python3 -BS "$study/checks.py"
```

## Inspect the First Divergence

These commands run outside timing. On the A16 the first command saved a complete failure with status 1. Inspect the saved checks for mismatches before continuing. A failed trace check prevents attribution. The Rust trace can use either the `trace` or `solo` tree.

```sh
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=false XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
export MCTS_LIVE_VALUES_PATH="$a/cliff-59.json" MCTS_LIVE_TRACE_PATH="$a/cliff.f32"
python3 -B "$base/values/live_jax.py" cliff "$a/cliff-jax59.json" \
  --values "$MCTS_LIVE_VALUES_PATH" --repeat 2
```

```sh
"$base/solo/worker" --ignored --nocapture --test-threads=1 \
  --exact dqn::rolling::timing::trace_gradient_cliff
python3 -B "$base/solo/trace.py" "$MCTS_LIVE_VALUES_PATH" "$a/cliff-jax59.json" \
  "$MCTS_LIVE_TRACE_PATH" "$a/trace62.json"
python3 -B "$base/solo/intervene.py" "$a" "$MCTS_LIVE_TRACE_PATH" "$a/results.json"
```

To test whether an ordinary XLA run is reproducible, substitute a panel 70 report as the second argument to `trace.py` and supply a new output name. The trace checker uses the saved mode. The [derivative patch](derivative.patch) only applies to `gate_control.py`, a private copy used by [the intervention](intervene.py). Never use that implementation to time training.

## Match GPU Events to Groups

Profile both Lake workers in separate fresh processes for each detail level. The [checker](activity.py) verifies 64 measured groups in each of four exports. It rejects missing loss transfers, graph launches associated with the wrong group, and mixed trace granularities. The original Nsight Systems export version was 2026.5.2.448.

```sh
export MCTS_LIVE_VALUES_PATH="$a/lake-59.json"
for detail in graph node; do
  out="$base/$detail"
  mkdir "$out"
  profile() {
    name=$1
    shift
    nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
      --cuda-graph-trace="$detail" --export=sqlite -o "$out/$name" "$@"
  }
  profile rust "$base/solo/worker" --ignored --nocapture --test-threads=1 \
    --exact dqn::rolling::timing::live_solo_lake
  profile jax python3 -B "$base/solo/solo_jax.py" lake "$out/report.json" \
    --values "$MCTS_LIVE_VALUES_PATH" --unroll 4 --default-xla
done
python3 -BS "$study/activity.py" "$base/graph" "$base/node"
```
