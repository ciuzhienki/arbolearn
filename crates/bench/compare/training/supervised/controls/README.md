# Paired Rust Controls on NVIDIA A16

A [separate comparison](guard/README.md) tested gradient validation inside Adam. Its two workers used the same packed columns and group width. It also covers the [control tasks](guard/control/README.md) with DQN and Double DQN.

Binding fixed examples once during setup changed which replay width had lower latency after warmup. The earlier `ml3` build had lower P50 and P95 at width 8 in all 36 pairs against width 32. With `ml9`, width 32 had lower P50 in all 36 pairs and lower P95 in 35. The exception was hard classification at seed 472, with a P95 of 1.253 / 1.245 ms at widths 32 / 8. Width 32 also had a slower first request and a 4 MiB larger device sample in every `ml9` width pair.

The separate matrix provider and reduction comparisons had smaller median differences on classification. Wide regression failed numerical checks for both changes, so those two cells have no timing summary.

The [controller](../variants.py) compared two Rust workers in each process pair. The [JAX comparison](../archive/gpu/README.md) uses a different protocol and seed. All five controls used release builds with `profile-rolling`, checked gradients, and f32 inputs. Paired measurements list candidate / reference.

| Control | Candidate | Reference | Change |
| --- | --- | --- | --- |
| width | `ml3` at 32 | `ml3` at 8 | Compare one launch of 32 updates with four launches of eight updates. |
| provider | `ml5` at 8 | `ml4` at 8 | Enable `cube-lt` in place of `cube-blas` alone. |
| reduction | `ml6` at 8 | `ml5` at 8 | Apply the [column reduction patch](../../../cubecl/plane-reduction.patch) to the `cube-lt` build. |
| binding | `ml9` at 32 | `ml8` at 32 | Copy fixed inputs once for a single group. |
| ml9 width | `ml9` at 32 | `ml9` at 8 | Compare the two widths with the new input handling. |

The [build metadata](../../../../../burn/bench/metadata.rs) also sets `joint_rows` when `cube-lt` and `profile-graph` are both enabled. This flag describes a separate control workload. The [matrix adapter](../../../cubecl/README.md) can use `cuBLASLt` for eligible projections. The patch changes how the dense bias gradient sums over examples. It requests independent planes for contiguous f32 matrices with more than one row and no tiling. The single-row workload does not take this path. The reports identify builds and inputs. They cannot confirm which optional kernels ran.

Each control used seeds 461 through 472 for each of three [workloads](../README.md#run). The controller shuffled workload order within each seed. For each pair of adjacent seeds, it ran one side first on the first seed and the other side first on the second seed. Each side ran first six times per workload. Both workers stayed alive during the pair. The controller required matching initial weights, training data, and evaluation data by fixture hash. The two later controls used fresh processes but repeated the same 36 fixtures and worker order. The five controls together cover 12 distinct seeds.

These descriptive results cover one NVIDIA A16 with driver 580.178.04 and two logical CPUs. All GPU clock readings at block boundaries were 1,755 MHz. The samples cannot establish the clock during the block or rule out effects from worker order and shared caches.

## Timing

Each fresh process ran three warmup fits and another three just before its block of 31 timed samples. Each fit reset parameters and Adam state, completed one prefix update, and timed the next 32 updates through the loss read and final synchronization. A cell contributes timing statistics only if all 12 pairs passed both numerical checks. Raw times remain available for every cell.

P50 and P95 give milliseconds across 372 samples per side. Rows per second use `32 × batch size` divided by the pooled median time in seconds. Paired Ratios and Lower Counts list P50 / P95. Ratios give the median of 12 candidate/reference ratios of block P50 or P95. Counts give the number of pairs with a lower candidate statistic. P95 uses [nearest rank](../../../../../device/bench/_timing.py) 354 for the pool and 30 for each block. First Request gives median milliseconds for the first three warmup fits together, including communication and any lazy preparation. It excludes process launch and the initial data exchange.

| Control | Case | P50 | P95 | Rows per Second | Paired Ratios | Lower Counts | First Request |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| width | ce-odd | 1.433 / 1.222 | 1.494 / 1.250 | 379,604 / 445,093 | 1.172 / 1.188 | 0 / 0 | 467.0 / 437.8 |
| width | mse-wide | 1.752 / 1.572 | 1.793 / 1.618 | 2,337,350 / 2,605,293 | 1.114 / 1.114 | 0 / 0 | 335.9 / 303.7 |
| width | soft-tiny | 0.935 / 0.778 | 1.046 / 0.953 | 34,232 / 41,155 | 1.202 / 1.096 | 0 / 0 | 414.7 / 388.9 |
| provider | ce-odd | 1.188 / 1.222 | 1.244 / 1.260 | 457,928 / 445,158 | 0.972 / 0.971 | 12 / 10 | 422.5 / 440.8 |
| provider | mse-wide | withheld | - | - | - | - | - |
| provider | soft-tiny | 0.764 / 0.770 | 0.922 / 0.934 | 41,899 / 41,543 | 0.989 / 1.003 | 9 / 6 | 374.5 / 389.1 |
| reduction | ce-odd | 1.180 / 1.186 | 1.251 / 1.244 | 460,845 / 458,529 | 0.995 / 0.996 | 10 / 7 | 445.3 / 419.3 |
| reduction | mse-wide | withheld | - | - | - | - | - |
| reduction | soft-tiny | 0.760 / 0.757 | 1.000 / 1.016 | 42,103 / 42,254 | 1.003 / 1.068 | 6 / 6 | 368.2 / 367.4 |
| binding | ce-odd | 1.132 / 1.430 | 1.169 / 1.510 | 480,665 / 380,337 | 0.793 / 0.790 | 12 / 12 | 462.2 / 468.0 |
| binding | mse-wide | 1.488 / 1.757 | 1.515 / 1.846 | 2,753,609 / 2,331,713 | 0.846 / 0.842 | 12 / 12 | 338.2 / 337.4 |
| binding | soft-tiny | 0.633 / 0.929 | 0.660 / 0.982 | 50,529 / 34,459 | 0.683 / 0.672 | 12 / 12 | 413.9 / 413.9 |
| ml9 width | ce-odd | 1.134 / 1.222 | 1.161 / 1.253 | 479,603 / 445,237 | 0.928 / 0.926 | 12 / 11 | 467.8 / 435.8 |
| ml9 width | mse-wide | 1.489 / 1.577 | 1.513 / 1.631 | 2,751,612 / 2,597,425 | 0.944 / 0.936 | 12 / 12 | 338.7 / 306.0 |
| ml9 width | soft-tiny | 0.634 / 0.777 | 0.665 / 0.959 | 50,447 / 41,173 | 0.812 / 0.720 | 12 / 12 | 416.7 / 391.9 |

## Memory and Numerical Checks

Peak RSS and Device Sample report the largest [process readings](../../control.py) in MiB over 12 pairs. RSS covers setup through evaluation. Device Sample is one GPU residency reading per worker after both workers finished. It cannot establish a GPU peak or simultaneous combined usage. All workers supplied both readings.

The Checks column counts pairs passing the short / long comparisons. The short comparison covers 0, 1, and 33 updates. The long comparison covers 129 updates. Gaps give maximum absolute differences across all checkpoints and seeds. The [verifier](../_review.py) compares f32 values with `5e-6 + 5e-5 × abs(reference)`. It checks each loss, the final repeat's parameters, and predictions on 512 held-out rows. A separate f64 calculation checks the first loss.

| Control | Case | Peak RSS | Device Sample | Checks | Loss Gap | Parameter Gap | Score Gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| width | ce-odd | 445.00 / 441.90 | 106.00 / 102.00 | 12 / 12 | 0 | 0 | 0 |
| width | mse-wide | 422.60 / 419.48 | 112.00 / 108.00 | 12 / 12 | 0 | 0 | 0 |
| width | soft-tiny | 434.75 / 432.03 | 106.00 / 102.00 | 12 / 12 | 0 | 0 | 0 |
| provider | ce-odd | 445.85 / 442.06 | 102.00 / 102.00 | 12 / 12 | 2.3842e-07 | 2.9802e-07 | 9.5367e-07 |
| provider | mse-wide | 424.00 / 419.92 | 108.00 / 108.00 | 12 / 10 | 5.6997e-06 | 0.0017991 | 0.0016694 |
| provider | soft-tiny | 439.42 / 432.05 | 102.00 / 102.00 | 12 / 12 | 2.3842e-07 | 1.1921e-07 | 4.9919e-07 |
| reduction | ce-odd | 467.96 / 446.08 | 102.00 / 102.00 | 12 / 12 | 1.7881e-07 | 2.3842e-07 | 9.5367e-07 |
| reduction | mse-wide | 447.49 / 424.08 | 108.00 / 108.00 | 12 / 11 | 5.6922e-06 | 0.0012984 | 0.00071879 |
| reduction | soft-tiny | 454.91 / 439.66 | 102.00 / 102.00 | 12 / 12 | 0 | 0 | 0 |
| binding | ce-odd | 467.20 / 468.48 | 106.00 / 106.00 | 12 / 12 | 0 | 0 | 0 |
| binding | mse-wide | 445.21 / 445.63 | 112.00 / 112.00 | 12 / 12 | 0 | 0 | 0 |
| binding | soft-tiny | 458.46 / 456.40 | 106.00 / 106.00 | 12 / 12 | 0 | 0 | 0 |
| ml9 width | ce-odd | 444.85 / 441.98 | 106.00 / 102.00 | 12 / 12 | 0 | 0 | 0 |
| ml9 width | mse-wide | 422.67 / 419.69 | 112.00 / 108.00 | 12 / 12 | 0 | 0 | 0 |
| ml9 width | soft-tiny | 434.63 / 447.26 | 106.00 / 102.00 | 12 / 12 | 0 | 0 | 0 |

All 180 pairs passed the short checks and 177 passed at update 129. Each worker repeated its loss trace exactly across 31 samples. The first 33 losses also matched the beginning of that worker's 129-update trace. Both width comparisons and the binding comparison had zero recorded gaps throughout. Their saved checks, including the quality metrics, agreed for each fixture.

## Fixed Inputs and Startup Cost

The binding control holds width 32 fixed and changes only the handling of immutable examples in a single group. In that comparison `ml9` had lower P50 and P95 in all 36 pairs. Its median paired time ratios at P50 were 0.793, 0.846, and 0.683 for hard classification, regression, and soft classification. The separate `ml9` width comparison held the executable fixed. Each row has its own paired measurements. The earlier [graph timelines](../profiling/windows/README.md) used `ml4` and precede the change.

The [sequence implementation](../../../../../burn/src/_capture/groups/sequence.rs) records the prefix separately. The 32 timed updates form one group at width 32 and four at width 8. A single group can keep its inputs in the same private slots for every replay. Four groups share the slots and refresh them between launches. Both widths still refresh the schedule, parameters, and Adam moments. Both can bind the separate prefix outside the timed interval. The 129-update check has multiple groups after the prefix at either width.

The measured `ml9` build called `only.inputs.clear()` to mark the completed copy. The later `ml10` implementation represents this state as `None`. The measurements here cover `ml8` and `ml9`. They cannot establish the performance of `ml10`.

Changes below are candidate minus reference within each pair. P50 Change gives the median difference between warmed block medians. Setup gives the median [worker setup times](../../../../../burn/bench/supervised.rs) for device initialization, model creation, and preparation of the prefix before the first request. First Request Change and Peak RSS Change give the minimum / median / maximum of the paired differences. The Lower Count column shows how often the candidate completed the first request sooner. Times use milliseconds and memory uses MiB.

| Control | Case | P50 Change | Setup | First Request Change | Lower Count | Peak RSS Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| binding | ce-odd | -0.296 | 232.1 / 242.0 | -61.61 / -7.22 / +56.63 | 9 | -1.28 / -0.02 / +0.38 |
| binding | mse-wide | -0.270 | 299.1 / 301.9 | -20.63 / +1.87 / +26.26 | 3 | -0.42 / -0.05 / +0.39 |
| binding | soft-tiny | -0.294 | 213.2 / 211.1 | -23.36 / +0.09 / +19.29 | 6 | -0.79 / +0.11 / +2.06 |
| ml9 width | ce-odd | -0.087 | 239.2 / 244.4 | +6.10 / +30.33 / +106.94 | 0 | +2.62 / +2.84 / +3.21 |
| ml9 width | mse-wide | -0.088 | 297.1 / 303.0 | +7.03 / +33.72 / +49.44 | 0 | +2.67 / +2.90 / +3.47 |
| ml9 width | soft-tiny | -0.146 | 221.8 / 214.5 | +19.05 / +25.65 / +37.84 | 0 | -12.62 / +2.55 / +3.61 |

At fixed width 32 the device samples matched and first request differences had both signs in each workload. On `ml9`, width 32 saved a median 0.087 to 0.146 ms per warmed sample of 32 updates compared with width 8. The corresponding first request took a median 25.65 to 33.72 ms longer. It includes three fits and any recording during that request. Neither counter measures full cold process startup. For soft classification the width 8 maximum RSS came from seed 461. Although the width 32 maximum was lower, the median paired RSS change was +2.55 MiB.

## Held-Out Quality

Each seed has equal weight, including seeds with numerical mismatches. The two reference columns show mean quality at updates 33 and 129 for `ml3` at width 8. The `ml4`, `ml8`, and `ml9` runs reproduced the saved `ml3` loss traces and quality metrics per fixture. The `ml5` records also agreed across its two runs. Each change column gives the mean signed change / largest absolute change at update 129 against that control's own reference.

| Case | Metric | Reference at 33 | Reference at 129 | Provider Change | Reduction Change |
| --- | --- | ---: | ---: | ---: | ---: |
| ce-odd | CE | 0.885791 | 0.531872 | -1.806e-09 / 8.423e-09 | -9.041e-10 / 4.356e-09 |
| ce-odd | Accuracy | 0.647949 | 0.772786 | 0 / 0 | 0 / 0 |
| mse-wide | RMSE | 0.319897 | 0.241535 | 3.564e-08 / 5.139e-07 | -4.282e-08 / 5.117e-07 |
| mse-wide | MAE | 0.253556 | 0.191710 | -1.043e-07 / 2.588e-06 | -1.111e-07 / 1.336e-06 |
| soft-tiny | CE | 1.136991 | 1.115109 | 1.015e-09 / 5.825e-09 | 0 / 0 |
| soft-tiny | Accuracy | 0.356771 | 0.431803 | 0 / 0 | 0 / 0 |

CE is cross-entropy. Accuracy uses the class with the largest target count. No classification pair changed a predicted label at any checkpoint. RMSE and MAE give root mean squared error and mean absolute error on the regression scores.

### Failed Wide Regression Checks

All loss differences stayed within tolerance, including the three failed comparisons. At update 129 both the parameters and the scores exceeded tolerance in each failure. The two witness columns give the first zero-based flat index / absolute difference / tolerance. The quality changes use candidate minus reference on the same seed.

| Control | Seed | First Parameter | First Score | RMSE Change | MAE Change |
| --- | --- | ---: | ---: | ---: | ---: |
| provider | 466 | 1 / 1.1116e-05 / 6.1551e-06 | 2 / 5.3018e-05 / 1.9848e-05 | +5.139e-07 | +1.3361e-06 |
| provider | 467 | 5 / 0.00015076 / 6.357e-06 | 0 / 4.7505e-05 / 4.3969e-05 | -8.7699e-08 | -2.5878e-06 |
| reduction | 466 | 1 / 1.1114e-05 / 6.1545e-06 | 2 / 5.2869e-05 / 1.9845e-05 | -5.1174e-07 | -1.336e-06 |

Small changes in the aggregate errors can coexist with individual prediction differences. The reports retain summaries and first mismatches for dense outputs. They cannot locate the first operation that diverged. The 129-update comparison runs a fresh fit and checks its final outputs. It does not inspect every intermediate parameter.

## Verify Offline

Run the [reader](review.py) with the Python standard library from the repository root.

```sh
folder=crates/bench/compare/training/supervised
python3 -BS "$folder/controls/review.py"
```

Each compressed JSON Lines file begins with a manifest, followed by the original reports in table order. Manifests preserve exit codes, file hashes, and worker names without directories. SHA-256 digests cover the decompressed bytes.

* The [original archive](../../../../measurements/index.md#supervised-controls) holds the width, provider, and reduction runs. They exited 0, 1, and 1 respectively. The digest is `520bdf5eef06ff5c31229671623691d312ed0ab2fe33e11c037439fcef28a4bc`.
* The [binding archive](../../../../measurements/index.md#supervised-controls) holds the binding and `ml9` width runs. Both exited 0. The digest is `9535865d641693583a67d64f2a94746bff50e361290932980c75f11e9a55cf22`.

The reader checks each report against its hash and each recorded executable hash against its build manifest. It reconstructs the schedule, compares fixtures, verifies the [package list](../archive/gpu/versions.txt) and patch hashes, and uses the [shared numerical checks](../archive/_audit.py) and [paired statistics](../../../../../device/bench/_regression/paired.py) to recover all five result tables. The controller returns 1 for any short or long mismatch. Offline checks use the saved loss vectors and witness summaries. The original parameter and score tensors are absent.

Append `--raw "$original"` or `--binding-raw "$binding"` to compare either set of source files. Each directory contains the reports and exit files named after the pairs below plus one `mlN-worker.sha256` manifest per binary. Its parent contains `versions.txt`. Add `--create` to rebuild missing archives from their original inputs.

## Repeat the Comparisons

Use the [CUDA comparison environment](../archive/gpu/README.md#execution). Build the supervised example in release mode with `--locked --no-default-features`. Use `--features profile-rolling,cube-blas` for `ml3`, `ml4`, `ml8`, and `ml9`. Use `--features profile-rolling,cube-lt` for `ml5` and `ml6`. Use a separate checkout with the patch for `ml6`. Preserve the six executables under `bin`. The historical `ml3` and `ml4` have different hashes. The commands below assume you have preserved each historical build. The feature flags alone cannot reconstruct the versions before and after binding.

```sh
folder=crates/bench/compare/training/supervised
py=crates/bench/compare/.venv/bin/python3
for pair in ml3-ml3 ml5-ml4 ml6-ml5 ml9-ml8 ml9-ml9
do
    width=8
    reference=8
    if [ "$pair" = ml3-ml3 ] || [ "$pair" = ml9-ml8 ] || [ "$pair" = ml9-ml9 ]
    then
        width=32
    fi
    if [ "$pair" = ml9-ml8 ]
    then
        reference=32
    fi
    status=0
    "$py" -B "$folder/variants.py" "bin/${pair%-*}" "bin/${pair#*-}" \
        --cuda --rolling "$width" --reference-rolling "$reference" \
        --pairs 12 --repeat 31 --seed 461 > "$pair.json" || status=$?
    printf '%s\n' "$status" > "$pair.exit"
    [ "$status" -le 1 ] || exit "$status"
done
```
