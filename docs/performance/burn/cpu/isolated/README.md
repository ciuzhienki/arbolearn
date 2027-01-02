# Paired CPU Training on One x86 Core

The Rust schedule completed the three short DQN workloads faster than JAX with the default scan on this host. The largest fit offered the least headroom. **One training P95 result remained inconclusive** under a 5% slowdown margin. The [original evidence](../../../../../crates/bench/measurements/samples.md) (`evidence.csv`) and [follow-up](../../../../../crates/bench/measurements/samples.md) (`repeat-evidence.csv`) keep that case separate.

## What the Timing Covers

One Linux x86-64 core ran one active worker at a time. Each pair used two fresh processes, with the starting order shuffled and balanced. The [native execution plan](../../../../../crates/burn/bench/q_control.rs) used the CPU schedule for training and resident inference. The JAX CPU worker used inline dispatch and a compiled fit. Both sides trained from the same initial model on the same replay, with the same synchronization schedule. Each fit returned every loss. The [timing table](../../../../../crates/bench/measurements/samples.md) (`timings.csv`) separates setup and first calls from the warmed measurements.

The first run used ten pairs for each combination of task (Lake, Cliff, or Inventory) and method (DQN or Double DQN). A pair contributed 41 fits and 1,601 predictions **per worker**. Each row below spans six task and method combinations. Ratios divide Rust time by JAX time within a pair and take the median over pairs. Throughput uses the pooled median.

| Batch × Hidden | Steps | Median Ratio | P95 Ratio | Rust Transitions per Second | JAX Transitions per Second |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 47 | 8 | 0.121--0.313 | 0.123--0.320 | 125k--343k | 38.9k--47.1k |
| 19 × 61 | 29 | 0.311--0.484 | 0.311--0.484 | 740k--1.73M | 358k--614k |
| 96 × 128 | 16 | 0.563--0.910 | 0.564--0.905 | 608k--1.56M | 553k--1.06M |

Prediction ratios across all three workloads ranged from 0.135 to 0.403 for the median and 0.128 to 0.381 for P95. The [per-process memory measurements](../../../../../crates/bench/measurements/samples.md) (`memory.csv`) include the runtime, libraries, and workspaces. Peak RSS across the 18 cases ranged from 6.83 to 8.86 MiB for Rust and 552 to 562 MiB for JAX. A worker that lacks access to another process's memory counters reads its own counters outside the timed calls. The resident sample covers both operations.

## Why Repeat Cliff

Of 72 latency metrics, 71 met the [margin check](../../../regression/pairs.md). On the largest Cliff DQN fit the paired P95 ratio was 0.861, the simultaneous interval ended at 0.993 and the pooled P95 ratio was 0.997. Removing one pair moved the pooled ratio to 1.053. The comparison therefore depends on one pair. The interval estimates a different statistic from the pooled tail.

The [repeat](../../../../../crates/bench/measurements/samples.md) (`repeat-timings.csv`) changed only the order seed and pair count for both methods on Cliff. All eight metrics met the margin in 32 fresh pairs. For DQN the paired P95 ratio was 0.864, the pooled ratio was 0.874 and the largest ratio after removing one pair was 0.953. The [repeat memory table](../../../../../crates/bench/measurements/samples.md) (`repeat-memory.csv`) includes the new high-water marks. This repeat tests process variation on the same data.

Across both runs the largest absolute differences were 5.73e-6 in Q values, 3.82e-6 in losses and 5.07e-7 in weights, rounded up. Repeating the fit within either worker gave the same Q values. The mean and start-state returns agreed. These short fits cover a specific MLP and one replay seed per shape. They cannot establish long-run training stability or speed for other architectures.

## Compilation Boundaries

The [second panel](../../../../../crates/bench/measurements/samples.md) (`xla-timings.csv`) repeated the 96 × 128 cases with three compilation settings. The [memory report](../../../../../crates/bench/measurements/samples.md) (`xla-memory.csv`) includes every pair, even when the [timing evidence](../../../../../crates/bench/measurements/samples.md) (`xla-evidence.csv`) remained inconclusive.

| JAX Fit | Median Ratio | P95 Ratio | Peak JAX RSS (MiB) | Unresolved Metrics |
| --- | ---: | ---: | ---: | ---: |
| Scan with unroll 4 | 0.531--0.868 | 0.537--0.878 | 633--642 | 0 |
| Fully unrolled scan | 0.488--0.772 | 0.485--0.764 | 775--798 | 4 |
| Static fit | 0.488--0.764 | 0.515--0.741 | 640--701 | 3 |

All seven open cases involved training. On Cliff DQN against the fully unrolled scan, the paired P95 ratio was 0.681 but the pooled ratio was **1.198**. Two of ten Rust processes took about 3.48 ms per fit throughout their blocks. The other eight took 1.87--1.92 ms, and the ten JAX processes took 2.72--2.83 ms. Both starting orders appear among the slow Rust workers. This comparison alone cannot attribute the change to the compiler, hardware, or scheduler.

The [CPU placement follow-up](conditions/README.md) measures the effect of a competing trainer and checks how individual process pairs affect pooled P95.

## Reproduction

Use the optional comparison environment with JAX and `jaxlib` 0.12.1. Select an otherwise free logical CPU. A run that triggers the existing timing test can still write a complete report. Retain the report and record the nonzero exit. Run the commands from the repository root in Bash.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu RAYON_NUM_THREADS=1
unset JAX_ENABLE_X64
bench=crates/bench/compare/training
out=$(mktemp -d)
cargo build --release --manifest-path crates/burn/Cargo.toml --locked --target-dir "$out/build" \
    --features cpu-fast,mlp-plan --example q_control
bin=$out/build/release/examples/q_control
host_panel() {
    local name=$1 steps=$2 batch=$3 hidden=$4 sync=$5 seed=$6 order=$7 n=$8
    shift 8
    local tasks=(lake cliff inventory) rc=0
    if [[ $name == repeat ]]; then tasks=(cliff); fi
    taskset -c 2 python3 -B "$bench/control.py" "$bin" --engine schedule \
        --task "${tasks[@]}" --method double dqn --seed "$seed" --workers 1 \
        --steps "$steps" --batch "$batch" --hidden "$hidden" --sync "$sync" \
        --first-operation train --isolate-workers --jax-cpu-dispatch inline \
        --blocks "$n" --warmup 11 --warmup-ms 75 --repeat 41 --infer-repeat 1601 \
        --order-seed "$order" --diagnostics --gate --check-trace --json "$out/$name.json" \
        "$@" || rc=$?
    printf '%s %s\n' "$name" "$rc"
    test "$rc" -le 1 && test -s "$out/$name.json"
}
host_panel narrow   8  1  47 3 27551 726217 10
host_panel uneven  29 19  61 7 27553 726217 10
host_panel broad   16 96 128 8 27557 726217 10
host_panel repeat  16 96 128 8 27557 812966 32
host_panel four    16 96 128 8 27557 344039 10 --jax-unroll 4
host_panel full    16 96 128 8 27557 344039 10 --jax-unroll 0
host_panel static  16 96 128 8 27557 344039 10 --jax-static
```

Export the first three reports together, the repeat separately, and the last three together. Use `--same-workloads` on the last set. The example exports the last set. The optional `--check` on the last command returns 3 if the seven open results recur with no other failures.

```bash
reports=("$out"/{four,full,static}.json)
export_table() {
    python3 -BS "$bench/control_table.py" --same-workloads \
        --phase host-xla "$@" "${reports[@]}"
}
export_table > "$out/xla-timings.csv"
export_table --memory > "$out/xla-memory.csv"
python3 -BS "$bench/control_evidence.py" --margin 0.05 --check \
    "${reports[@]}" > "$out/xla-evidence.csv"
```
