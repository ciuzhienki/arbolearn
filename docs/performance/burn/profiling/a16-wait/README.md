# How the CubeCL Wait Policy Affects a GPU Fit

On one logical CPU a change to the CubeCL device queue reduced the warm fit median from **104.04 to 14.44 ms**. With two logical CPUs both builds took about 13.73 ms. This is a direct test of one mechanism behind the [original HW5 slowdown](../../../burn.md). That slowdown depended on host placement, the build, and the comparison boundary. The A16 experiment cannot apportion the original factor of 125 exactly.

## One Change in the Runtime

The [patch for cubecl-common 0.11.4](../../../../../crates/bench/compare/cubecl/device-single-cpu-0.11.patch) checks `available_parallelism()` once when creating the service. If it reports one logical CPU, the producer yields when the buffer fills and the idle consumer skips straight to its yield phase. In the released queue each can occupy the only CPU while waiting for work that requires the other thread. Reservation, buffer exchange, wake-up, and shutdown protocols stay the same. On other hosts the spin budgets remain unchanged. A process can change affinity after startup, and a quota can differ from physical placement. The hint can therefore be stale or misleading.

Both workers used the Burn adapter with eager training and identical device kernels, including accelerated linear operations, loss, root selection, and Adam. The experiment measures the adapter's `burn` mode with those features enabled. The pinned project dependency has no local patch.

## Training with a Resident Replay

The [process pairs](../../../../../crates/bench/measurements/samples.md) (`pairs.csv`) used the same 35 Double DQN updates on Lake with replay seed 41, batch 17, hidden width 31, and target refresh every eight updates. A fit resets the state and returns all 35 losses in one download. Each side ran first in three of six fresh process pairs per placement. The table pools 23 timed calls per process. The last column takes the median of six within-pair candidate to reference ratios.

| CPUs | Queue | Median in Milliseconds | P95 in Milliseconds | Transitions per Second | Peak RSS MiB | GPU Sample MiB | Median Ratio |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Released | 104.041 | 105.032 | 5,719 | 442.7 | 82 | |
| 1 | Yield early | 14.443 | 15.750 | 41,198 | 442.7 | 82 | 0.1382 |
| 2 | Released | 13.735 | 14.397 | 43,321 | 442.9 | 82 | |
| 2 | Yield early | 13.720 | 14.473 | 43,368 | 442.9 | 82 | 1.0005 |

Losses, final online and target weights, legal Q values and policies agreed across the two builds. The six single-CPU median ratios ranged from 0.137 to 0.147. Two-CPU ratios ranged from 0.982 to 1.045. Clock readings at request endpoints agreed. They do not cover the interior. Six pairs and one replay support a placement diagnosis. More hosts and seeds are needed to estimate a general speedup.

## Where Time Was Spent

Nsight Systems 2026.5.2 captured **two** consecutive training fits after four warmups. [Trace totals](../../../../../crates/bench/measurements/samples.md) (`traces.csv`) and unprofiled latencies have different boundaries. API times can overlap device work. A host gap is time outside the captured CUDA API intervals and may include other work or descheduling.

| CPUs | Queue | GPU Span in Milliseconds | GPU Busy in Milliseconds | Launch API in Milliseconds | Sync API in Milliseconds | Host Gaps over 500 Microseconds | Time in Those Gaps in Milliseconds |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Released | 188.379 | 3.269 | 7.816 | 0.026 | 70 | 149.642 |
| 1 | Yield early | 38.394 | 3.268 | 7.542 | 0.025 | 0 | 0 |
| 2 | Released | 41.584 | 3.270 | 6.577 | 0.043 | 0 | 0 |
| 2 | Yield early | 36.490 | 3.270 | 6.514 | 0.040 | 0 | 0 |

Each capture recorded 1,666 kernel launches, five synchronization API calls, two downloads totaling 280 bytes, and no uploads. No allocation or module API calls appeared in the warm intervals. These counters leave pool reuse, host allocation, setup, and compilation outside the window unmeasured. The timing reports and run logs identify the A16 and profiler. These earlier capture summaries lack their own device and tool metadata, so `device_checked` is false. New captures record the visible device models, driver, and profiler version. The reader compares these fields and the call counts for each visible kernel family, ignoring generated hexadecimal suffixes. Truncated names and matching counts cannot prove that instructions are identical.

The change removed long gaps with stable device work. The remaining launch and host costs explain why it still helps to replay a complete fit on the GPU.

## Remaining Gap to JAX

[Short diagnostic runs](../../../../../crates/bench/measurements/samples.md) (`plans.csv`) used four blocks in the same workers, seven fits per block, and two CPUs. Each cell below gives Rust and JAX medians in ms. The reference used a compiled fit with `--jax-powi`. Both sides kept the data resident and read all losses once. The rolling path runs five groups of seven updates with changing batches, defers loss reads, and provides matching controls to JAX. A full graph fixes the complete sequence. A fixed replay cannot replace a stream of new batches in an online learner.

| Task | Eager / JAX | Rolling / JAX | Full Graph / JAX |
|---|---:|---:|---:|
| Lake | 13.639 / 1.979 | 1.815 / 2.158 | 1.364 / 1.965 |
| Inventory | 13.900 / 2.094 | 1.828 / 2.222 | 1.469 / 2.087 |
| Cliff | 14.157 / 2.057 | 1.855 / 2.180 | 1.470 / 2.013 |

The replay identifier in the CSV includes the engine and grouping plan. [Removing just the execution fields](../../../../../crates/bench/compare/training/control_config.py) gives identical workload digests across all three modes on each task. The prefixes are `019d55db` for Lake, `7cc3c190` for Inventory and `60ea04cf` for Cliff. The rolling driver submits five groups. Its deferred download preserves one host read while the compiled unit and the number of submissions differ from a full graph.

The single-CPU Lake control took 103.995 / 1.968 ms. Even after accounting for placement, eager submission remained about seven times slower than the compiled fit. Use the [separate full-graph experiment](../a16-static/README.md) for fresh process pairs with an explicit static JAX program, the policy caveat, and memory tradeoff. The [CPU service reproduction](../../../../../crates/bench/compare/cubecl/README.md) removes GPU arithmetic completely.

## Reproduce

Use a private checkout with the [same CUDA and JAX environment](../a16-static/README.md#reproduction). Run from the project root with Bash. Build each source copy in its **own target directory**. A shared Cargo cache for same-name packages in different source trees produced a stale library during this study. A missing activation launch count exposed the mismatch. We discarded that run, rebuilt the library and verified 70 activation launches across both fits per trace. Binary identity alone does not establish which dependency code was linked.

```bash
set -euo pipefail
export CUDARC_CUDA_VERSION=13000
export XLA_FLAGS=--xla_gpu_deterministic_ops=true JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false CARGO_INCREMENTAL=0
unset CUDA_LAUNCH_BLOCKING JAX_DISABLE_JIT
work=$(mktemp -d)
candidate=$(mktemp -d "$PWD/queue-XXXXXXXX")
cp -R burn/{Cargo.toml,Cargo.lock,src,bench,examples,tests} "$candidate/"
features=profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt,mlp-plan,profile-rolling,search,cube-dnn
build_q() {
  local source=$1 name=$2
  local opts=(--manifest-path "$source/Cargo.toml" --no-default-features --features "$features")
  export CARGO_TARGET_DIR="$work/target-$name"
  # Resolve the new path dependency in the copy before the locked build.
  cargo tree "${opts[@]}" --depth 0 -i cubecl-common
  cargo build "${opts[@]}" --release --locked --example q_control
  cp "$CARGO_TARGET_DIR/release/examples/q_control" "$work/$name"
}
build_q burn stock
src=$(find "${CARGO_HOME:-$HOME/.cargo}/registry/src" -type d -name cubecl-common-0.11.4 -print -quit)
test -n "$src"
cp -R "$src" "$work/common"
patch -d "$work/common" -p1 -F0 < crates/bench/compare/cubecl/device-single-cpu-0.11.patch
printf '\n[patch.crates-io]\ncubecl-common = { path = "%s/common" }\n' "$work" >> "$candidate/Cargo.toml"
build_q "$candidate" early
sha256sum "$work/stock" "$work/early"
```

The private source copy in `$candidate` preserves the relative paths to the sibling crates. Keep it and `$work` only for the duration of the study. Use an idle GPU for the following commands. Run timing workers and captures sequentially. The [trace reader](../../../../../crates/bench/compare/cubecl/queue_traces.py) matches program, placement, replay, input, kernel counts and download size to the paired run.

```bash
bench=crates/bench/compare/training
opts=(--method double --seed 41 --steps 35 --batch 17 --hidden 31 --sync 8 --boundary fit --inference graph)
audit=()
for n in 1 2; do
  flags=("${opts[@]}" --task lake --engine burn --workers "$n")
  python3 -B "$bench/control.py" "$work/early" --reference "$work/stock" --cuda \
    "${flags[@]}" --first-operation train --warmup 3 --warmup-ms 380 --repeat 23 \
    --blocks 6 --order-seed 21815 --infer-repeat 183 --diagnostics --check-trace \
    --json "$work/pair-$n.json"
  for name in stock early; do
    python3 -B "$bench/control_profile.py" --program "$work/$name" "${flags[@]}" \
      --operation train --repeat 2 --warmup 4 --output "$work/nsys-$name-$n" \
      > "$work/trace-$name-$n.json"
  done
  audit+=(--pair "$work/pair-$n.json" "$work/trace-stock-$n.json" "$work/trace-early-$n.json")
done
python3 -BS crates/bench/compare/cubecl/queue_traces.py "${audit[@]}" > "$work/traces.csv"
python3 -BS "$bench/control_table.py" --phase queue --same-workloads \
  "$work"/pair-{1,2}.json > "$work/pairs.csv"
```

Run the shorter comparison in the same shell.

```bash
reports=()
for task in lake inventory cliff; do
  for engine in burn graph rolling; do
    extra=()
    if [[ $engine == rolling ]]; then extra=(--group-steps 7 --defer-losses --jax-controls); fi
    report="$work/$task-$engine-2.json"
    python3 -B "$bench/control.py" "$work/stock" --cuda "${opts[@]}" --workers 2 \
      --task "$task" --engine "$engine" --first-operation train --warmup 3 \
      --warmup-ms 180 --repeat 7 --blocks 4 --infer-repeat 73 --jax-powi \
      --diagnostics --check-trace "${extra[@]}" --json "$report"
    reports+=("$report")
  done
done
python3 -B "$bench/control.py" "$work/stock" --cuda "${opts[@]}" --workers 1 \
  --task lake --engine burn --first-operation train --warmup 3 --warmup-ms 180 \
  --repeat 7 --blocks 4 --infer-repeat 73 --jax-powi --diagnostics --check-trace \
  --json "$work/lake-burn-1.json"
python3 -BS "$bench/control_table.py" --phase plans "${reports[@]}" \
  "$work/lake-burn-1.json" > "$work/plans.csv"
```
