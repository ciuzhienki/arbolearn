# Double DQN on an NVIDIA A16

The Rust CUDA Graph fit took **21 to 28% less time** than the explicit JAX fit at the paired median on these three replays. Rust used less host memory and 16 MiB more sampled GPU memory. The implementations agreed on greedy actions. On this seed the mean return **fell on all three tasks** after training.

See the [workspace experiments](../a16-workspace/README.md) for a breakdown of the memory gap and separate comparisons with small batches, irregular widths, and rolling graphs.

## Matched Work

The [comparison driver](../../../../../crates/bench/compare/training/control.py) gave both workers the same initial weights, legal actions, and ordered replay. Each fit starts from the initial model and fresh Adam state. It runs 35 updates of 17 transitions at hidden width 31, discount 0.95 and learning rate 0.004. The target refreshes every eight updates.

* [Rust](../../../../../crates/burn/bench/q_control/graph.rs) records the entire fit in one graph. [JAX](../../../../../crates/bench/compare/training/control_jax.py) compiles one explicit fit with `--jax-static`. Both specialize on the live successor counts and target refresh schedule. Model and batch inputs stay on the device. The timer includes returning all 35 losses to the host and waiting for completion. Weight export, prediction for scoring and policy evaluation follow outside the timer.
* Inference uses the initial model and resident inputs. Both workers materialize the complete dense output on the host before stopping the timer. The outputs cover 11 × 4 entries for lake, 13 × 5 for inventory and 37 × 4 for cliff. Legal action selection follows the read.

## Latency and Memory

The [summary](../../../../../crates/bench/measurements/samples.md) (`summary.csv`) pools warm calls for each latency in microseconds. Rates divide 595 training transitions or the inference state count by the pooled median time. Values show **Rust / JAX**. Ratios take the median of the four [within-pair](../../../../../crates/bench/measurements/index.md#burn-a16-control) Rust-to-JAX ratios separately for each metric.

| Task | Call | Median in Microseconds | P95 in Microseconds | Transitions or States per Second | Median and P95 Ratios |
|---|---|---:|---:|---:|---:|
| lake | train | 1364.33 / 1906.46 | 1374.58 / 1970.21 | 436,111 / 312,097 | 0.7174, 0.7005 |
| inventory | train | 1466.53 / 2017.82 | 1474.04 / 2176.92 | 405,721 / 294,872 | 0.7241, 0.6886 |
| cliff | train | 1468.00 / 1859.71 | 1475.12 / 1937.61 | 405,314 / 319,943 | 0.7909, 0.7610 |
| lake | infer | 30.36 / 270.77 | 37.10 / 348.88 | 362,349 / 40,624 | 0.1087, 0.1149 |
| inventory | infer | 31.03 / 254.28 | 38.12 / 296.20 | 418,976 / 51,125 | 0.1215, 0.1248 |
| cliff | infer | 30.17 / 258.95 | 37.55 / 326.63 | 1,226,567 / 142,882 | 0.1176, 0.1196 |

Setup prepares both workloads. For each fresh process we added setup and first training call before taking the median. This covers graph recording and JAX compilation. Startup, imports, and replay generation are outside this window. Disk and driver caches may persist. Memory columns give the largest worker high-water RSS and largest live GPU sample after both operations. The latter cannot reveal transient peaks.

| Task | Setup in Milliseconds | Setup + First Fit in Milliseconds | Peak RSS MiB | GPU Sample MiB |
|---|---:|---:|---:|---:|
| lake | 656.4 / 435.5 | 657.8 / 10500.3 | 445.5 / 1233.5 | 102 / 86 |
| inventory | 595.1 / 429.6 | 596.6 / 11723.9 | 444.7 / 1207.3 | 102 / 86 |
| cliff | 623.8 / 427.2 | 625.3 / 9592.5 | 429.2 / 1176.6 | 102 / 86 |

Each task used four isolated process pairs in Rust-first, JAX-first, JAX-first, Rust-first order. After three warmup calls and at least 500 ms of extra warmup per operation, each worker measured 51 fits and 301 inference calls. Four pairs give no finite 95% sign interval. The repeats within each block share the same worker. The timing and policy gates were disabled.

Clock readings were 1755 MHz at both ends of every worker request. These samples miss changes inside a block. The recorded driver, cuBLAS, and cuBLASLt names matched across workers. The reports retain library names only. The two-CPU affinity also matters. JAX inference threads spent up to 14% of recorded CPU demand waiting to run, compared with under 0.2% for Rust. Elapsed times include host dispatch and synchronization.

## Numerical Agreement and Policy Quality

Across all three tasks the largest absolute differences were 2.38e-7 for legal Q values, 9.54e-7 for losses and 8.94e-8 for online and target weights. Repeated observations of Q values and losses showed zero variation within each implementation. No greedy actions differed across implementations in any pair.

The shared [evaluator](../../../../../crates/burn/bench/q_control/problem.rs) computes discounted returns for the greedy policy and compares predictions with optimal legal-action values. Each cell shows **initial / trained**. The return columns agree across implementations. Q RMSE uses Rust values and differed by at most 1.27e-8. A smaller Q error coincided with lower mean return here. These fixed fits cover one replay seed per task.

| Task | Mean Live-State Return | Start Return | Q RMSE |
|---|---:|---:|---:|
| lake | 0.11880 / 0.11578 | 0.00760 / 0.00000 | 0.38063 / 0.13902 |
| inventory | -1.64343 / -6.11693 | -0.08551 / -5.43498 | 10.47331 / 10.36359 |
| cliff | -71.63258 / -85.87657 | -19.99996 / -19.99996 | 30.65291 / 30.25135 |

The [CPU replay study](../../cpu/stability/replay/README.md) reproduced these declines at seed 41, then compared six training interventions on new seeds. Its analysis separates action selection under the original network from complete one-step expansion using observed transitions.

## Reproduction

Use Bash from the project root with the original `crates/burn/Cargo.toml`, CUDA 13, JAX 0.12.2, NumPy, and a working NVIDIA driver. **Use a separate `CARGO_TARGET_DIR` for each source copy.** The build below creates a fresh directory and uses the published dependencies. Run on an otherwise idle GPU.

```bash
set -euo pipefail
out=$(mktemp -d)
bench="$PWD/crates/bench/compare/training"
report=docs/performance/burn/profiling/a16-static
export CARGO_TARGET_DIR="$out/build" CARGO_INCREMENTAL=0 CUDARC_CUDA_VERSION=13000
export RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
unset JAX_DISABLE_JIT
features=profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt,mlp-plan,profile-rolling,search,cube-dnn
cargo build --manifest-path crates/burn/Cargo.toml --release --locked --no-default-features \
  --features "$features" --example q_control
bin="$CARGO_TARGET_DIR/release/examples/q_control"
for task in lake inventory cliff; do
  python3 -B "$bench/control.py" "$bin" --cuda --method double --seed 41 \
    --steps 35 --batch 17 --hidden 31 --sync 8 --boundary fit --workers 2 \
    --task "$task" --engine graph --inference graph --first-operation train \
    --warmup 3 --warmup-ms 500 --repeat 51 --blocks 4 --order-seed 84039 \
    --infer-repeat 301 --jax-static --jax-powi --diagnostics --check-trace \
    --json "$out/explicit-$task.json"
done
python3 -BS "$report/export.py" "$out" --out "$out" --write
python3 -BS "$report/export.py" "$out" --out "$out"
```

The [exporter](export.py) reuses [the control checks](../../../../../crates/bench/compare/training/control_table.py), verifies process order, and recomputes startup totals. Its default output directory holds these archived CSVs. For the original three JSON reports, omit both `--write` and `--out` to compare the regenerated bytes. In the summary `peer` denotes JAX, `ready_ms` always includes the first training call, and blank intervals indicate insufficient pairs.
