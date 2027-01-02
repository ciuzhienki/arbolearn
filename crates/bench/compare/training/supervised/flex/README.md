# Flex Mean Gradient on One CPU

Hard classification showed the clearest change. The new Flex build had a lower median time in 23 of 24 grouped pairs and all 24 stepwise pairs. Its median paired reductions were 2.7% and 4.1% respectively. Wide regression showed little change in grouped median time and a higher pooled P95. All 144 pairs passed the numerical checks.

The [row loss](../../../../../burn/src/_loss/rows.rs) multiplies its saved slope by the incoming gradient of the mean. The earlier build scaled a tensor with one element and broadcast it in the product. The new [Flex implementation](../../../../../burn/src/_loss/mean.rs) reads the scalar directly when available, preserves f32 rounding of the scale, and multiplies the slope by that scalar. Flex can reuse an owned slope. The general tensor operation remains available as a fallback.

Only the handling of `weighted` in those two files changed. Both builds report `mean_adjoint=true` and `weighted_slope=false`. The [metadata](../../../../../burn/bench/metadata.rs) uses `weighted_slope` for the Cube loss feature alone. The reports distinguish the two Rust executables by SHA-256. The timings cover complete supervised updates on Flex and include the model and Adam.

The [shared output comparison](columns/README.md) keeps this scalar change in both builds and tests how Flex combines classification and regression gradients.

## Timing

The [controller](../variants.py) ran the three [synthetic workloads](../README.md#run) with seeds 701 through 712 and 901 through 912. It shuffled case order within each seed and balanced which worker went first across adjacent seeds. Each case and boundary has 24 fresh process pairs, with each build first 12 times. Both workers remained alive during a pair. The two boundaries used identical inputs and worker order for each seed. They share the same 72 fixtures.

Each [worker](../../../../../burn/bench/supervised.rs) ran three warmup fits and another three just before its 41 samples. Each fit started with the original weights and fresh Adam state. The timer covered the next 32 updates after one initial update. Group mode staged the prefix and sequence before timing, read the losses together, and waited once. Step mode cycled through 16 resident batches and waited after each update. Both included all 32 losses and the final wait.

Times give new / earlier milliseconds. P50 and P95 pool 984 samples per build within a row. Rows per second divide 32 times the batch size by the pooled median in seconds. Paired Ratios give the medians of 24 new-to-earlier time ratios, computed per pair at P50 / P95. Lower Counts give the corresponding numbers of pairs below one. P95 uses [nearest rank](../../../../../device/bench/_timing.py) 39 within a block and 935 in the pool. First Request gives the median round trip for the first three warmup fits together, including communication but excluding process startup and fixture exchange.

| Boundary | Case | P50 | P95 | Rows per Second | Paired Ratios | Lower Counts | First Request |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| group | ce-odd | 2.087 / 2.154 | 3.354 / 3.379 | 260,684 / 252,561 | 0.973 / 0.966 | 23 / 16 | 108.2 / 107.5 |
| group | mse-wide | 5.684 / 5.698 | 8.409 / 6.893 | 720,584 / 718,843 | 1.000 / 1.006 | 12 / 12 | 120.5 / 116.8 |
| group | soft-tiny | 1.706 / 1.749 | 2.697 / 2.418 | 18,754 / 18,294 | 0.973 / 0.965 | 19 / 16 | 5.9 / 6.2 |
| step | ce-odd | 2.123 / 2.221 | 2.440 / 2.906 | 256,284 / 244,974 | 0.959 / 0.957 | 24 / 21 | 103.5 / 103.6 |
| step | mse-wide | 5.719 / 5.799 | 6.311 / 6.799 | 716,219 / 706,291 | 0.987 / 0.977 | 21 / 16 | 113.5 / 113.5 |
| step | soft-tiny | 1.758 / 1.800 | 1.971 / 1.977 | 18,200 / 17,776 | 0.974 / 1.000 | 21 / 12 | 6.0 / 6.1 |

The next table separates the two 12-seed runs by starting seed. Each ratio column lists paired P50 / P95. Grouped regression changed direction between runs. Grouped soft classification had a lower paired P95 in 16 pairs, yet pooling all samples raised P95 from 2.418 to 2.697 ms. A few blocks can contribute many slow samples.

| Boundary | Case | Ratios at 701 | Ratios at 901 | P50 Interval | P95 Interval |
| --- | --- | ---: | ---: | ---: | ---: |
| group | ce-odd | 0.9784 / 0.9881 | 0.9666 / 0.9548 | 0.9545 to 0.9890 | 0.9334 to 1.0296 |
| group | mse-wide | 1.0077 / 1.0191 | 0.9944 / 0.9805 | 0.9856 to 1.0154 | 0.8536 to 1.5871 |
| group | soft-tiny | 0.9666 / 0.9772 | 0.9777 / 0.9540 | 0.9474 to 1.0009 | 0.8620 to 1.0967 |
| step | ce-odd | 0.9622 / 0.9602 | 0.9549 / 0.9385 | 0.9445 to 0.9647 | 0.8973 to 0.9955 |
| step | mse-wide | 0.9911 / 0.9996 | 0.9845 / 0.9643 | 0.9702 to 0.9979 | 0.8935 to 1.0058 |
| step | soft-tiny | 0.9761 / 1.0036 | 0.9736 / 0.9958 | 0.9606 to 0.9897 | 0.9151 to 1.1081 |

The [sign intervals](../../../../../device/bench/_regression/paired.py) use the fifth and twentieth ordered ratios among 24 pairs. They target 95% simultaneous coverage across both boundaries, three cases, and two metrics with a Bonferroni adjustment. This assumes independent pairs within each row. Host activity may correlate nearby blocks. Only stepwise hard classification had a P95 interval entirely below one. The repeated fixtures across boundaries provide no extra independent pairs.

## Memory

Peak RSS and Anonymous give the largest new / earlier readings in MiB over 24 pairs. Changes give minimum / median / maximum differences in KiB, new minus earlier within a pair. The [Linux counters](../../control_profiling.py) cover different periods. Peak RSS is the process high-water mark through evaluation and the 129-update check. Anonymous is one sample after both workers finished the checks.

| Boundary | Case | Peak RSS | RSS Change | Anonymous | Anonymous Change |
| --- | --- | ---: | ---: | ---: | ---: |
| group | ce-odd | 7.438 / 8.461 | -1412 / -1020 / -768 | 1.199 / 1.203 | -12 / +0 / +8 |
| group | mse-wide | 10.703 / 11.867 | -1328 / -1066 / -896 | 4.527 / 4.527 | -4 / +0 / +8 |
| group | soft-tiny | 7.148 / 8.301 | -1352 / -1092 / -772 | 0.969 / 0.969 | -4 / +0 / +4 |
| step | ce-odd | 7.156 / 8.234 | -1380 / -1140 / -744 | 0.922 / 0.922 | -4 / +0 / +8 |
| step | mse-wide | 10.730 / 11.902 | -1260 / -1058 / -700 | 4.711 / 4.711 | -4 / +0 / +8 |
| step | soft-tiny | 6.891 / 7.984 | -1324 / -1170 / -676 | 0.707 / 0.707 | -8 / +0 / +8 |

Peak RSS was lower in every pair, by about 1 MiB at the median. RSS includes file-backed pages. Median paired anonymous memory changes were zero in all six rows. These counters cannot establish fewer allocations or a smaller peak heap.

## Held-Out Quality

Both builds passed at 0, 1, 33, and 129 updates. The [verifier](../_review.py) compares f32 values with tolerance `5e-6 + 5e-5 × abs(reference)` and checks the first loss against an independent f64 calculation. All reported maximum absolute differences were zero for losses, final parameters, and predictions on 512 held-out rows. Every repeated loss trace matched, shorter traces matched the 129-update prefix, and no predicted label changed. The saved numerical records agreed across boundaries for each fixture.

The table gives means across 24 seeds per case, counting each seed once. Classification uses cross-entropy and accuracy against the largest target count. Regression uses root mean squared error and mean absolute error. Each checkpoint starts a separate fit. These short fits leave longer training and other data untested.

| Case | Metrics | Initial | After 33 | After 129 |
| --- | --- | ---: | ---: | ---: |
| ce-odd | CE / Accuracy | 1.147290 / 0.337891 | 0.877590 / 0.650065 | 0.528225 / 0.776937 |
| mse-wide | RMSE / MAE | 0.740652 / 0.606821 | 0.318891 / 0.253124 | 0.238972 / 0.190113 |
| soft-tiny | CE / Accuracy | 1.193238 / 0.339518 | 1.154337 / 0.369548 | 1.123549 / 0.434733 |

## Verify Offline

Run the [reader](review.py) from the repository root with the Python standard library.

```sh
python3 -BS crates/bench/compare/training/supervised/flex/review.py
```

The [archive](../../../../measurements/index.md#supervised-flex) contains the four original JSON lines in run order. The decompressed SHA-256 is `c1e2af1b4bd5db58e22ecd66c25aa2420132f9e8747540d3c8082485c7c7e928`. The reader checks the digest, build flags, execution order, fixtures, loss traces, recorded differences, and timings, then regenerates all four tables. It reuses the [paired summaries](../controls/review.py) and [numerical checks](../archive/_audit.py). The reports store summaries of dense parameters and scores. They omit the tensors needed to recompute those differences or verify bit patterns independently.

## Repeat the Comparison

The [HW4](../../../../measurements/hardware.md) run used logical CPU 14. No other tests from this project ran alongside it. The host also served other work. Build both source versions separately and save the executable paths in `after` and `before`. The archive identifies the historical binaries by hash and omits their source trees.

```sh
cargo build --offline --locked --manifest-path crates/burn/Cargo.toml --release \
    --no-default-features --features cpu-fast,search --example supervised
```

Run the four comparisons in this order with the [comparison environment](../README.md#run).

```sh
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
compare_flex() {
    taskset -c 14 crates/bench/compare/.venv/bin/python3 -B \
        crates/bench/compare/training/supervised/variants.py "$after" "$before" \
        --pairs 12 --repeat 41 "$@"
}
compare_flex --seed 701 > group-701.json
compare_flex --seed 701 --step > step-701.json
compare_flex --seed 901 --step > step-901.json
compare_flex --seed 901 > group-901.json
```
