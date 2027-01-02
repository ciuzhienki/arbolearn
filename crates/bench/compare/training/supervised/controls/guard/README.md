# Checking Gradients During Grouped Adam Updates

A CUDA prototype checked each reduced gradient as Adam loaded it. The reference ran a separate check. On one A16, the prototype lowered median latency in all 36 pairs. Median paired reductions were **4.4%** on hard classification, **2.9%** on regression, and **7.3%** on soft classification. Every numerical check passed. The P95 result for the smallest batches depended on which worker ran first.

These two test builds used `profile-rolling,cube-blas`, the same packed inputs, and groups of eight updates. The [protocol](protocol.md) fixed the workloads and comparison before the run. The results cover supervised training with data resident on the device. The panel alone cannot establish kernel counts or failure behavior.

## What Changed in the Library

The [grouped update](../../../../../../burn/src/_adam/cube/rolling.rs) reads each reduced gradient once for Adam and checks its magnitude there. Each thread that detects an invalid square sets the same bits in the private loss slot for that step. Setting those bits is idempotent. A failure sets the reported loss to NaN even if the forward loss was finite. The learner checks the report before publishing the weights and Adam state. The [separate check](../../../../../../burn/src/_adam/check/cuda.rs) remains available outside the grouped update. Both paths use the same overflow test.

The [six traces](../../profiling/guard/README.md) show 32 fewer graph kernels per fit. The host still launches four graphs and reads 128 bytes. The [window tests](../../../../../../burn/src/supervised/tests/window.rs) cover rejection and reuse. On the [longer replay](../../../../cubecl/optimizer-state/published/labelled/timing/current/README.md), 39,240 losses and 144 snapshots matched the previous Burn results. The [DQN and Double DQN runs](control/README.md) check the library implementation on control tasks. The [JAX comparison](../../archive/guard/README.md) times the prototype independently.

## Time and Throughput

Each case used 12 pairs of processes with seeds 8501 through 8512. Each process supplied 31 timings. Each fit used a fresh learner and a separate first Adam update. The interval covers the next 32 updates through completion and reading the losses. The [timing rules](../columns/protocol.md#boundary-and-checks) also describe how the workers warm up.

Times are in milliseconds. P50 and P95 pool the 372 observations per case and worker type. Throughput divides rows processed in one interval by its pooled P50. First request gives the median over processes. These columns list **prototype / reference**. Paired ratios and lower counts list **P50 / P95**. They give the median prototype-to-reference ratio across the 12 pairs and the number of ratios below one.

| Control | Case | P50 | P95 | Rows per Second | Paired Ratios | Lower Counts | First Request |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| guard | ce-odd | 1.102 / 1.151 | 1.132 / 1.179 | 493,863 / 472,833 | 0.956 / 0.957 | 12 / 12 | 501.0 / 526.2 |
| guard | mse-wide | 1.458 / 1.503 | 1.484 / 1.530 | 2,808,933 / 2,725,708 | 0.971 / 0.969 | 12 / 12 | 330.5 / 349.9 |
| guard | soft-tiny | 0.608 / 0.654 | 0.736 / 0.701 | 52,653 / 48,940 | 0.927 / 1.004 | 12 / 6 | 441.7 / 468.9 |

## Worker Order

On `soft-tiny`, pooled P95 rose from 0.701 to 0.736 ms. The median paired P95 ratio was 1.004, with six pairs favoring each build. The pooled statistic ranks all intervals together. The paired statistic compares rank 30 of 31 within each process before taking the median ratio.

In this post hoc split, the first worker had the higher P95 in **all 12** soft classification pairs. The [controller](../../variants.py) starts the processes in the recorded order. The [measurement loop](../../panel.py) uses that same order for the first request and each timed block. Each worker completes 31 timed fits together. Launch order, measurement order, and the two sets of seeds are therefore confounded. These data cannot identify the cause of the difference.

Each line below covers six pairs. The prototype is `rust`. Ratios and lower counts retain the same direction regardless of which worker went first.

| Case | First Worker | Paired Ratios | Lower Counts |
| --- | --- | ---: | ---: |
| ce-odd | rust | 0.959 / 0.976 | 6 / 6 |
| ce-odd | reference | 0.955 / 0.950 | 6 / 6 |
| mse-wide | rust | 0.971 / 0.973 | 6 / 6 |
| mse-wide | reference | 0.970 / 0.966 | 6 / 6 |
| soft-tiny | rust | 0.929 / 1.071 | 6 / 0 |
| soft-tiny | reference | 0.926 / 0.937 | 6 / 6 |

## Numerical Agreement and Memory

Checks count pairs passing through step 33 / at step 129. Gaps are maximum absolute differences across steps 0, 1, 33, and 129. Both workers produced the same recorded losses, parameters, and validation scores. Memory columns show the maximum peak host RSS and the largest device sample across processes in MiB. Device samples can miss temporary allocations.

| Control | Case | Peak RSS | Device Sample | Checks | Loss Gap | Parameter Gap | Score Gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| guard | ce-odd | 468.93 / 467.05 | 102.00 / 102.00 | 12 / 12 | 0 | 0 | 0 |
| guard | mse-wide | 443.32 / 442.52 | 114.00 / 114.00 | 12 / 12 | 0 | 0 | 0 |
| guard | soft-tiny | 451.82 / 451.39 | 102.00 / 102.00 | 12 / 12 | 0 | 0 | 0 |

The validation set has 512 rows per seed. Values are mean cross-entropy, accuracy as a fraction, root mean squared error, or mean absolute error. For every metric the paired differences and their standard errors were zero at both checkpoints.

| Control | Case | Metric | After 33 | After 129 |
| --- | --- | ---: | ---: | ---: |
| guard | ce-odd | CE | 0.886152 / 0.886152 | 0.519838 / 0.519838 |
| guard | ce-odd | Accuracy | 0.641602 / 0.641602 | 0.784668 / 0.784668 |
| guard | mse-wide | RMSE | 0.317439 / 0.317439 | 0.238381 / 0.238381 |
| guard | mse-wide | MAE | 0.251307 / 0.251307 | 0.189343 / 0.189343 |
| guard | soft-tiny | CE | 1.138918 / 1.138918 | 1.118659 / 1.118659 |
| guard | soft-tiny | Accuracy | 0.391113 / 0.391113 | 0.448568 / 0.448568 |

## Setup and First Request

The first request includes communication, lazy work, and three warmup fits. It took less time in all 36 prototype processes. Median setup time rose for regression and soft classification. Setup lists prototype / reference medians in milliseconds. Changes subtract the reference within each pair. P50 change gives the median. First request and peak RSS changes show minimum / median / maximum, with RSS in MiB. Lower count covers the first request.

| Control | Case | P50 Change | Setup | First Request Change | Lower Count | Peak RSS Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| guard | ce-odd | -0.050 | 257.5 / 264.6 | -35.58 / -27.32 / -1.21 | 12 | -0.38 / +0.01 / +1.89 |
| guard | mse-wide | -0.044 | 327.0 / 310.1 | -40.45 / -18.46 / -4.38 | 12 | -0.39 / -0.10 / +0.80 |
| guard | soft-tiny | -0.048 | 242.6 / 230.2 | -54.40 / -25.87 / -10.19 | 12 | -2.20 / -0.11 / +2.44 |

All SM frequency samples were 1,755 MHz before and after each timing block. These readings cannot rule out changes during a block.

| Control | Case | Worker | Range | Start | End |
| --- | --- | ---: | ---: | ---: | ---: |
| guard | ce-odd | rust | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| guard | ce-odd | reference | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| guard | mse-wide | rust | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| guard | mse-wide | reference | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| guard | soft-tiny | rust | 1755 to 1755 | 1755 × 12 | 1755 × 12 |
| guard | soft-tiny | reference | 1755 to 1755 | 1755 × 12 | 1755 × 12 |

## Reproduce the Two Builds

Start at the repository root with Bash, Git, Python 3.11 or later and an idle A16 with CUDA 13. The first build restores the separate check in a disposable copy of the current source. Apply only the six production files shared by [separate.patch](separate.patch) and [prototype.patch](prototype.patch). The rest of the first patch changes earlier APIs and tests for checkpoints, the library, and supervised learning. Some of those changes no longer apply. The second build applies the complete prototype patch on top of the reference. This repeats the algorithm comparison with the current dependencies and benchmark harness. Binary fingerprints and timings can change.

```bash
set -euo pipefail
out=$(mktemp -d)
echo "$out"
python3 -BS scripts/measurements.py sources --current --output "$out/tree"
study=$out/tree/crates/bench/compare/training/supervised/controls/guard
unset CUBECL_ENVIRONMENT CUBECL_TRACE_GUARDS CUDA_LAUNCH_BLOCKING MCTS_BENCH_PROFILE
(
    cd "$out/tree"
    export GIT_CEILING_DIRECTORIES="$out"
    export CUDARC_CUDA_VERSION=13000 CARGO_INCREMENTAL=0 CARGO_TARGET_DIR="$out/build"
    git apply --directory=crates \
        --include=crates/burn/src/{_adam/{check,check/cuda,cube,cube/rolling},_capture/groups,_parallel}.rs \
        "$study/separate.patch"
    cargo fetch --locked --manifest-path crates/burn/Cargo.toml --target x86_64-unknown-linux-gnu
    for arm in reference optimized; do
        if [[ $arm == optimized ]]; then
            git apply --directory=crates "$study/prototype.patch"
        fi
        cargo build --locked --offline --release --manifest-path crates/burn/Cargo.toml \
            --no-default-features --features profile-rolling,cube-blas --example supervised
        cp "$CARGO_TARGET_DIR/release/examples/supervised" "$out/$arm"
    done
)
python3 -B "$study/../../variants.py" "$out/optimized" "$out/reference" \
    --cuda --seed 8501 --pairs 12 --repeat 31 --rolling 8 --columns --reference-columns \
    > "$out/guard.json"
```

## Verify the Archive

The [archive](../../../../../measurements/index.md#supervised-controls) has uncompressed SHA-256 `a7e6804a5f3f5b8dcf43b3090cfda3a4c5dd047de8819d112afa2b1412195055`. It contains the original report with timings, quality measures, clock readings, exit status, and digests for each worker and the shared scripts. Its [package list](../columns/versions.txt) matches the earlier layout experiment byte for byte. No JAX worker ran in this comparison.

Run the [verifier](review.py) from the repository root with Python 3.11 or later. It checks the archive, protocol, workers, numerical evidence, and tables. The [tests](test_review.py) include a late failure that suppresses timing for both orders of the affected case. Fetch the data once with `python3 -EsB scripts/data fetch --group supervised-controls`. The following offline check covers both this experiment and [control](control/README.md).

The archived report binds the current [protocol](protocol.md) bytes. The checkout's [older receipt](protocol.sha256) covers the version with a different relative link to Burn. In the scratch copy only, use the fixed digest from the report. The verifier checks it against both the document and the archived metadata.

```sh
set -eu
out=$(mktemp -d)
echo "$out"
python3 -BS scripts/measurements.py sources --current --output "$out/tree"
python3 -EsB scripts/data extract --group supervised-controls "$out/raw"
d=bench/compare/training/supervised/controls/guard
printf '%s  protocol.md\n' fe68a0544e9936c282f9c5386d27fea7a3c17ccadc30a59b021f1050e7d99857 \
    > "$out/tree/crates/$d/protocol.sha256"
for folder in "$d" "$d/control"; do
    study="$out/tree/crates/$folder"
    cp "$out/raw/$folder/runs.jsonl.xz" "$study/"
    python3 -BS "$study/review.py"
    python3 -BS "$study/test_review.py"
done
```

To verify the original supervised files directly, run `python3 -BS "$out/tree/crates/$d/review.py" --raw DIR --readme`. The directory must contain `guard.json`, `guard.exit`, `optimized.sha256`, `reference.sha256`, and `versions.txt`. Use `--raw DIR --create` to restore a missing archive.
