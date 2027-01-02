# Residual Othello training on an NVIDIA A16

Burn had lower warm median and P95 fit times in all [16 process pairs](../../../../../../../crates/bench/measurements/index.md#burn-continuous-residual). Its sampled GPU footprint was larger on every schedule. **The 32-update fit still diverged numerically** even though the two policies chose the same held-out moves.

## Matched Timing

Both workers used the same [records](../../../../../../../crates/bench/measurements/samples.md) (`../records.csv`), initial weights, resident batches of 32, and fresh Adam state. A fit includes all update groups and one synchronized read of the loss history. Each of four fresh process pairs per record used a balanced random order and 2.2 seconds of warmup per worker. All timed windows passed the clock checks with samples at 1755 MHz. Shared CUDA libraries matched by file identity in every pair.

The [timing table](../../../../../../../crates/bench/measurements/samples.md) (`pairs.csv`) pools fits for each latency in milliseconds. Throughput divides updates per fit by the pooled median time. Values show **Burn / JAX**. The last column takes the median of the four within-pair Burn-to-JAX ratios separately for each metric. Four pairs give no finite 95% sign interval. Repeated fits in the same process share setup.

| Updates | Median | P95 | Updates per Second | Median and P95 Ratios |
|---:|---:|---:|---:|---:|
| 2 | 0.5477 / 0.9972 | 0.5916 / 1.1723 | 3652 / 2006 | 0.5493, 0.4905 |
| 12 | 8.8491 / 9.3860 | 8.8924 / 9.5415 | 1356 / 1279 | 0.9426, 0.9328 |
| 18 | 10.2439 / 11.0003 | 10.3204 / 11.2004 | 1757 / 1636 | 0.9329, 0.9214 |
| 32 | 55.9208 / 57.5244 | 56.0593 / 57.8510 | 572 / 556 | 0.9725, 0.9701 |

For each process, add setup and first-fit time before taking the median. This window includes Burn graph capture and JAX compilation. It excludes process launch, record loading, warmup and the separate first-update check. Host RSS and live GPU residency show the largest reported values across workers in MiB. GPU residency is a sample taken with the process still alive.

| Updates | Setup + First Fit (Milliseconds) | Peak Host RSS | GPU Sample | Optimal Moves | Mean Regret |
|---:|---:|---:|---:|---:|---:|
| 2 | 981.0 / 4313.3 | 703.1 / 1168.3 | 92 / 88 | 11/32 | 1.125 |
| 12 | 1010.9 / 4744.2 | 718.9 / 1185.7 | 102 / 92 | 34/64 | 0.796875 |
| 18 | 1073.1 / 4943.3 | 716.1 / 1185.0 | 100 / 92 | 41/64 | 0.59375 |
| 32 | 1140.3 / 5198.0 | 726.8 / 1276.8 | 120 / 108 | 34/64 | 0.78125 |

## Where the 32-Update Fit Diverged

Each worker reproduced its own loss history and final float32 weights across processes. For the first three schedules the largest absolute differences were 4.77e-7 in loss and 1.13e-6 in final weights. The 32-update loss difference peaked at **0.002251 before update 27**. The largest weight difference grew from 3.95e-7 after one update to **0.002560** in `blocks.1.first` at the end. Final relative L2 error was 0.002057. Holdout value MAE was 0.571508 / 0.570593. The common move counts and regret above cover only these fixed positions.

The untimed [trajectory](../../../../../../../crates/bench/measurements/index.md#burn-continuous-residual) reproduced the endpoint fingerprints of all four timed pairs at group size eight. Group size one gave the same endpoint fingerprints within each worker, the same four shared weight error summaries and the same three shared probes.

Before update 6 the losses agreed exactly. That update increased the largest weight difference from 4.02e-7 to 6.30e-5. The [same-batch probe](../audit.md#test-the-effect-of-a-relu-derivative) evaluated both saved step-5 weight vectors on batch 6 using one JAX objective. The ReLU derivative masks differed at one of 655,360 sites. Holding either mask fixed across both vectors reduced the gradient difference in L2 norm from 0.01991 to about 2.92e-6. Reapplying each vector's own mask left its gradient unchanged.

By update 32 the masks differed at 2,200 sites. Even with a common mask the gradient difference was 0.0478. The [probes](../../../../../../../crates/bench/measurements/index.md#burn-continuous-residual) show local amplification, leaving the source of the initial rounding difference open.

## What the Traces Show

Each [Nsight Systems capture](../../../../../../../crates/bench/measurements/samples.md) (`profiles.csv`) covers three additional fits after a 450 ms warmup. All columns give totals over three fits. Kernel time sums device durations. Gaps count time with no recorded device activity inside the trace. Profiling can change these gaps, particularly for the two-update run.

| Updates | Graph Launches | Direct Kernel Launches | Device Kernels | Kernel in Milliseconds | Gap in Milliseconds |
|---:|---:|---:|---:|---:|---:|
| 2 | 6 / 15 | 18 / 126 | 324 / 264 | 1.30 / 1.21 | 0.77 / 10.03 |
| 12 | 12 / 135 | 48 / 576 | 2112 / 1692 | 26.13 / 25.86 | 1.23 / 3.22 |
| 32 | 12 / 315 | 84 / 2880 | 7296 / 5580 | 166.82 / 167.66 | 3.35 / 6.68 |

JAX ran fewer device kernels on each record. Burn submitted one graph per group and fewer direct launches. At 32 updates the leading [convolution weight-gradient kernel family](../../../../../../../crates/bench/measurements/samples.md) (`kernels.csv`) accounted for about 56% of summed kernel time in both workers. At 12 updates the [native control](../../../../../../../crates/bench/compare/cubecl/activation/a16/README.md) ran 2364 kernels against 2112 for the patched backend, with the same graph launch count.

All seven traces recorded zero allocation API calls, graph captures, and uploads during replay. Burn recorded six event synchronizations and a context synchronization per trace. JAX recorded one synchronization. [Reads to the host](../../../../../../../crates/bench/measurements/samples.md) (`transfers.csv`) totaled four bytes per update in every case. Synchronization can overlap device work.

## Reproduce

Generate `stu2.json`, `stu12.json`, `stu18.json` and `stu32.json` with the [record commands](../reproduce.md#prepare-the-four-training-records). Check the [replay digests](../reproduce.md#verify-the-input-bytes) and build the [control and precise workers](../../../../../../../crates/bench/compare/cubecl/activation/a16/README.md#reproduction) into the same fresh `$out` directory. Use Bash at the project root. The A16 run used the default six-CPU affinity, driver 580.178.04, CUDA 13, cuDNN 9.29.0.40, cuBLAS 13.11.0.59, version 0.12.2 of JAX and jaxlib, NumPy 2.5.5, Pgx 2.6.0, and Nsight Systems 2026.5.2. Make the cuDNN and cuBLAS files from the JAX environment available to both workers.

Define [`profile_residual_student`](../reproduce.md#collect-the-cuda-traces) from the tracing instructions before running the commands below. The [runner](../../../../../../../crates/bench/compare/python/othello_fit/compare_student.py) saves worker and input hashes. The [exporter](../export.py) and [audit](../audit.py) regenerate these tables from the paired reports, profile summaries, and two untimed runs. Omit `--write` to check an existing export of the same reports.

```bash
set -euo pipefail
report=docs/performance/burn/updates/continuous/residual
bench="$PWD/crates/bench/compare"
export PYTHONPATH="$bench/python:$PWD/device/bench:$bench/training:$PWD/python:$bench/cubecl"
export RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda ARBOLEARN_TEST_CUDA=1
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
bin="$out/precise"
mkdir "$out/tables" "$out/ns-precise" "$out/ns-control"
pairs=()
for spec in "2 1 311 21406" "12 3 101 21403" "18 3 101 21408" "32 8 51 21407"; do
  read -r n group repeats seed <<< "$spec"
  dest="$out/vs-$n-4-$seed"
  python3 -B "$bench/python/othello_fit/compare_student.py" "$bin" "$out/stu$n.json" "$dest" \
    --group "$group" --blocks 4 --repeats "$repeats" --warmup-ms 2200 --seed "$seed"
  pairs+=(--pairs precise "$dest")
done
fit=(python3 -B "$bench/python/othello_fit/trace_student.py" "$bin" "$out/stu32.json" --relu)
"${fit[@]}" --group 8 --paired "$out/vs-32-4-21407" > "$out/audit32-8.json"
"${fit[@]}" --group 1 > "$out/audit32-1.json"
for spec in "precise rust 12 3" "control rust 12 3" "precise jax 12 3" \
  "precise rust 32 8" "precise jax 32 8" "precise rust 2 1" "precise jax 2 1"; do
  read -r label arm n group <<< "$spec"
  bin="$out/$label"
  ns="$out/ns-$label"
  profile_residual_student "$arm" "$n" "$group"
done
python3 -BS "$report/export.py" "${pairs[@]}" --profiles precise "$out/ns-precise" \
  --profiles control "$out/ns-control" --out "$out/tables" --write
python3 -BS "$report/audit.py" --index "$out/tables/pairs.csv" --pairs precise "$out/vs-32-4-21407" \
  --traces precise "$out/audit32-8.json" --traces precise "$out/audit32-1.json" --out "$out/tables" --write
```
