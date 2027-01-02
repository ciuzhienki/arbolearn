# Continuing a Supervised Learner in Burn and JAX

Only 16 of 36 A16 pairs met every numerical condition after 1,090 steps. All 36 processes on each side finished. All three tasks improved between steps 33 and 1,090 on the held-out data. The largest mean accuracy difference at the end was 0.033 percentage points. The separation of individual trajectories is real even when final task scores are close.

The [protocol](protocol.md) compares the [Rust window](../window/README.md) and an independent [JAX scan](../../../../../../training/supervised/continuation.py). Both train from the same ordinary prefix, carry model and optimizer state through 34 intervals of 32 updates, then resume for an ordinary step. Each pair has a different Rust export with 16 training batches and 512 separate validation rows. The study uses a synthetic generator and a two-layer ReLU network. These observations do not give an equivalence margin for new data.

## Numerical Agreement

Counts are cumulative out of 12 process pairs per task. Losses include **every** update through the checkpoint. The other fields are snapshots. Each prediction, weight, loss and Adam slot must pass the original f32 tolerance. The review aligns the [shape and slot order](../probe.rs) in Burn with the JAX layer order, checks sizes and recomputes quality from the exported validation labels. It also checks the initial loss independently.

Quality shows Burn / JAX. Both classifiers report accuracy, and regression reports mean absolute error. Change is Burn minus JAX with the standard error of the 12 paired differences. It includes failed comparisons. These are descriptive estimates. Repeated observations of one optimizer are dependent.

| Case | Step | Losses | Weights | Moments | Scores | All | Quality | Change ± SE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | 33 | 12 | 12 | 12 | 12 | 12 | 0.655436 / 0.655436 | +0.000000 ± 0.000000 |
| ce-odd | 129 | 12 | 11 | 12 | 10 | 10 | 0.780111 / 0.780111 | +0.000000 ± 0.000000 |
| ce-odd | 1089 | 7 | 6 | 8 | 4 | 4 | 0.811849 / 0.812012 | -0.000163 ± 0.000163 |
| ce-odd | 1090 | 7 | 6 | 8 | 4 | 4 | 0.812012 / 0.812337 | -0.000326 ± 0.000219 |
| mse-wide | 33 | 12 | 10 | 10 | 10 | 10 | 0.252292 / 0.252292 | +0.000000 ± 0.000000 |
| mse-wide | 129 | 9 | 7 | 7 | 7 | 7 | 0.190430 / 0.190431 | -0.000001 ± 0.000001 |
| mse-wide | 1089 | 1 | 1 | 1 | 1 | 1 | 0.065964 / 0.065962 | +0.000002 ± 0.000040 |
| mse-wide | 1090 | 1 | 1 | 1 | 1 | 1 | 0.066109 / 0.066094 | +0.000015 ± 0.000027 |
| soft-tiny | 33 | 12 | 12 | 12 | 12 | 12 | 0.370605 / 0.370605 | +0.000000 ± 0.000000 |
| soft-tiny | 129 | 12 | 12 | 12 | 12 | 12 | 0.439128 / 0.439128 | +0.000000 ± 0.000000 |
| soft-tiny | 1089 | 11 | 11 | 12 | 11 | 11 | 0.514486 / 0.514486 | +0.000000 ± 0.000000 |
| soft-tiny | 1090 | 11 | 11 | 12 | 11 | 11 | 0.514323 / 0.514323 | +0.000000 ± 0.000000 |

The first pair of values comes from the earliest observed failing step for that field. Ties use the lowest seed. The maximum error covers every seed and checkpoint for the field. A late checkpoint can reveal a much earlier change. For example, regression at step 33 already has two failed weight checks but all loss checks still pass.

| Case | Field | First Step | Seed | First Pair | Max Error |
| --- | --- | ---: | ---: | ---: | ---: |
| ce-odd | losses | 222 | 8303 | 0.4697274 / 0.4697631 | 0.001358 |
| ce-odd | weights | 129 | 8301 | 0.1454338 / 0.145412 | 0.021314 |
| ce-odd | moments | 1089 | 8301 | -0.0005210216 / -0.000526301 | 0.0016825 |
| ce-odd | scores | 129 | 8301 | -0.142051 / -0.1419846 | 0.075459 |
| mse-wide | losses | 96 | 8308 | 0.05932034 / 0.05932967 | 0.00011232 |
| mse-wide | weights | 33 | 8301 | -0.01296307 / -0.01301312 | 0.11001 |
| mse-wide | moments | 33 | 8301 | 0.0001235374 / 0.0001369218 | 0.00034962 |
| mse-wide | scores | 33 | 8301 | -0.06213907 / -0.06211857 | 0.076056 |
| soft-tiny | losses | 698 | 8311 | 0.6878558 / 0.6878152 | 4.0591e-05 |
| soft-tiny | weights | 1089 | 8311 | -0.4710865 / -0.47105 | 5.4032e-05 |
| soft-tiny | moments | - | - | - | 4.3958e-07 |
| soft-tiny | scores | 1089 | 8311 | 0.0447818 / 0.04479283 | 0.00012749 |

## Operational Measurements

All three tasks missed the substitution criterion, so paired speed comparisons are withheld. These measurements describe the resources that each worker used. Times show Burn / JAX in milliseconds. A timed interval includes 32 updates with one loss barrier and completed state. Omit three warm intervals, take P50 and rank-30 P95 over 31 intervals in each worker, then take the median over workers. Throughput divides rows in a block by its median elapsed time.

| Case | P50 | P95 | Rows per Second | Paired P50 | Paired P95 | Lower Counts | Setup | Peak RSS | Device Sample |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | 1.283 / 1.166 | 1.317 / 1.277 | 424,124 / 466,420 | - | - | - | 170.15 / 897.47 | 452.3 / 977.4 | 88 / 328 |
| mse-wide | 1.625 / 1.441 | 1.678 / 1.519 | 2,520,898 / 2,841,501 | - | - | - | 63.89 / 2938.77 | 428.3 / 1063.0 | 96 / 328 |
| soft-tiny | 0.780 / 1.061 | 0.852 / 1.171 | 41,027 / 30,149 | - | - | - | 157.87 / 367.52 | 439.4 / 949.2 | 88 / 328 |

Setup starts after the completed prefix. Burn adopts the optimizer and records the graph. JAX prepares the resident scan input and compiles the scan. The two setup paths contain different work and exclude process and runtime startup. Each timed Rust window also constructs its Adam schedule and publishes an independently usable learner. JAX computes the corrections in the scan and retains device arrays. The Rust path uses four graphs of eight updates. Both check finite gradients and expose all 32 losses.

Peak RSS is the median process high-water mark in MiB. Device sample shows the maximum process reading in MiB after the timed intervals and before resuming ordinary training. A snapshot can miss peaks. Both measurements include runtime costs. See the [separate trace](../window/profile/README.md) for the impact of grouping checks within Burn.

## Verify and Reproduce

The [archive](../../../../../../../measurements/index.md#cubecl-optimizer) keeps all sample times, worker and input digests, quality values, per-field counts, and the first numerical witness and maximum error for each interval. Its uncompressed SHA-256 is `7e5e4cbf79747e29a46bdd51f4a9a9c28c3a296ab27a205add65bae1c8fedc6d`. The [toolchain](versions.txt) used JAX and `jaxlib` 0.12.2 on the same device. All workers returned successfully with no JAX delay-kernel warnings. The smoke seed 8015 is outside this archive.

```sh
d=crates/bench/compare/cubecl/optimizer-state/published/labelled/timing
python3 -BS "$d/jax/agreement.py" --readme
```

Build the [Rust test executable](../../README.md) and install the optional CUDA JAX environment for the [fixed comparisons](../../../../../../training/supervised/README.md). Run from the project root with an idle A16. The driver rejects concurrent work and exports each workload in a separate process. Set `worker` to the absolute path to the test executable and use fresh directories.

```sh
d=crates/bench/compare/cubecl/optimizer-state/published/labelled/timing
py=crates/bench/compare/.venv/bin/python3
base=$(mktemp -d)
"$py" -B "$d/run.py" "$worker" "$base/smoke" --jax --smoke
"$py" -B "$d/run.py" "$worker" "$base/raw" --jax
"$py" -B "$d/jax/agreement.py" --raw "$base/raw" --directory "$base/result" --create
```

The original protocol file now has a `.txt` extension. Its bytes and SHA-256 are unchanged. The archived comparisons use the original release build. New executables and timings produce different archives. Pass the original raw directory with `--raw` and omit `--directory` to check it against the published bytes.
