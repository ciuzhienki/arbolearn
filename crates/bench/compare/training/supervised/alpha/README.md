# CPU Supervised Alpha Check

## Fixed Protocol

Use the current Rust training worker and the independent [JAX peer](../jax_peer.py). Test all four objectives (`ce`, `soft`, `mse`, `joint`) on [all three shapes](../README.md#run). Keep the existing learning rate, fixtures, numerical tolerances, and updates per timing. Use the additional initialization seeds 1743101, 1743102, and 1743103. Do not replace a seed after observing its outcome.

Build once with `cpu-fast,mlp-plan`. The default path in that executable uses the Burn learner with optimized CPU kernels. The second path runs the experimental fixed MLP plan. Use the native JAX optimizer settings and the same CPU affinity on both sides. Do not precompute JAX bias corrections. Run each pair in fresh worker processes, twice per seed in opposite orders. Pin the controller and both workers to one logical CPU. Do not overlap other project builds, tests, or performance measurements on that machine.

Use both [completion modes](../README.md#choose-the-completion-boundary). The step comparison includes repeated host dispatch. For the grouped comparison the peer compiles a scan. The inputs remain resident during both warm timings. Time 31 calls after warmup per worker and report 32 completed updates per call. Keep setup and first use out of those measurements.

A **case** combines one execution path, completion mode, objective, shape, and seed. Preserve all 144 cases and both process pairs in each. A case qualifies for speed comparisons only if both pairs meet the numerical checks through 33 and at 129 updates. Include failures in the quality assessment. Paired wins compare each worker's own median or nearest-rank P95. Pool times only within an objective, shape, path, and mode. Use all measured rows divided by total measured seconds for throughput. Report process memory separately. The two pairs repeat one fixture. Three seeds per workload do not establish population-level superiority.

## Reproduction

Use a clean output directory. Replace the worker path if using `CARGO_TARGET_DIR`. Choose an available CPU on your host. The [runner](run.py) needs the existing comparison environment. It keeps all exit codes, stops on execution errors, and saves numerical failures for inspection. After packing and checking both archives it exits with status 1 if any case failed numerically. Run the review even in that case. The archive audit uses only the Python standard library.

```sh
cargo build --locked --manifest-path crates/burn/Cargo.toml --release \
  --example supervised --no-default-features --features cpu-fast,mlp-plan
folder=crates/bench/compare/training/supervised/alpha
taskset -c 4 crates/bench/compare/.venv/bin/python3 -B "$folder/run.py" \
  crates/burn/target/release/examples/supervised target/alpha-panel
python3 -BS "$folder/review.py" target/alpha-panel
```

## Results

On 28 December 2026 UTC the x86-64 run used one logical CPU (4), Rust 1.101.0 in release mode and JAX 0.12.1. The [Burn](../../../../measurements/index.md#supervised-alpha) and [plan](../../../../measurements/index.md#supervised-alpha) archives have the same Rust worker digest and fixture identities. Both preserve the process orders, exit checks, and individual measurements. The [full tables](../../../../measurements/samples.md) (`results.tsv`) include the 40 rejected pairs and all 48 workload summaries. Reproduce the tables from these archives with `python3 -BS "$folder/review.py"`. The run completed with status 1.

### Speed and Memory

Each row has 36 cases. Five failed numerical checks in every row, leaving 31 cases with 62 pairs. The latency columns count pairs where Rust had a lower time. The throughput column counts objective and shape combinations where Rust processed more rows per second. The last column gives the largest peak RSS among the eligible workers, including the cost of the runtime.

| Execution | Wait | Lower P50 out of 62 | Lower P95 out of 62 | Higher Throughput out of 12 | Peak MiB Rust / JAX |
|---|---|---:|---:|---:|---:|
| Burn | Step | 60 | 56 | 11 | 10.91 / 544.07 |
| Burn | Group | 0 | 0 | 0 | 10.91 / 558.72 |
| Fixed plan | Step | 62 | 62 | 12 | 10.62 / 544.52 |
| Fixed plan | Group | 57 | 55 | 9 | 10.90 / 557.74 |

Hard classification illustrates the effect of grouping. Times in milliseconds cover 32 updates with one wait at the end. Each cell gives Rust / JAX. The first two batch sizes include all three seeds. The final one has two eligible seeds.

| Execution | Rows per Update | P50 | P95 | Rows per Second |
|---|---:|---:|---:|---:|
| Burn | 1 | 0.991 / 0.108 | 1.599 / 0.145 | 29,771 / 284,620 |
| Fixed plan | 1 | 0.027 / 0.098 | 0.032 / 0.116 | 1,125,529 / 317,996 |
| Burn | 17 | 1.193 / 0.364 | 1.975 / 0.568 | 397,974 / 1,378,535 |
| Fixed plan | 17 | 0.130 / 0.339 | 0.147 / 0.528 | 4,082,624 / 1,515,790 |
| Burn | 128 | 3.905 / 2.131 | 4.461 / 2.787 | 1,081,399 / 1,867,324 |
| Fixed plan | 128 | 1.973 / 1.948 | 2.186 / 2.152 | 2,035,687 / 2,059,940 |

For the grouped plan, all pairs where JAX was faster occurred in the wide workloads. For soft classification and the joint objective at that width, only seed 1743103 qualified for timing. Each grouped call completes the same work. JAX compiles a scan, while the Rust paths run precompiled code. The fixed plan can reuse buffers and its own differentiation path for this network. It does not show that arbitrary Burn models achieve these speeds. The step measurements include calls from Python on the JAX side. Keep the two modes separate.

### Numerical Agreement and Quality

At update 33, 140 of 144 cases had passed every check. At 129, 124 still passed. All failures used 128 rows, 32 input features, 128 hidden units, and eight outputs. The same five fixtures failed in both orders, both execution paths, and both completion modes.

| Objective | Seed | First Failing Checkpoint | Failed Comparisons at 129 |
|---|---:|---:|---|
| Hard classification | 1743101 | 129 | Parameters and scores |
| Soft classification | 1743101 | 129 | Parameters and scores |
| Soft classification | 1743102 | 129 | Parameters and scores |
| Joint | 1743101 | 129 | Parameters, scores, and loss at update 117 |
| Joint | 1743102 | 33 | Parameters and scores |

At each checkpoint (0, 1, 33 and 129), all 216 classification pairs agreed on the label of every held-out row. This includes the failed cases. At 129 the maximum absolute differences in the 512-row quality metrics were at most 0 for accuracy, 0.00003825 for cross-entropy, 0.00001959 for root mean squared error and 0.00002256 for mean absolute error. The raw parameters and scores can diverge while the leading class stays the same. The [gate analysis](gates/README.md) tests how small changes in the derivative of the activation function affect training.

For the wide joint task, averaging over all three seeds gave accuracy 0.7611 for both sides and root mean squared error 0.235202 / 0.235204. The two repeats draw on the same held-out data. Neither the agreement nor the quality on this synthetic task guarantees agreement in closed-loop control.
