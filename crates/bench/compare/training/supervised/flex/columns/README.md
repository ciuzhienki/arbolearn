# Shared Classification and Regression Outputs on Flex

The new reverse pass reduced median paired latency by 3.8% to 12.3% across three batch sizes and both completion boundaries. Both worker orders showed a lower median in every case. The tail was less consistent. On the smallest grouped workload the pooled P95 rose from 4.208 to 5.341 ms. All 144 pairs passed the numerical checks.

The [worker](../../../../../../burn/bench/supervised.rs) trains a single MLP with two objectives on the same rows. Batches of 1 and 17 have two class logits and one regression output. Batches of 128 have four of each. Class targets assign seven counts to the largest class and one to each other class. Regression targets stay in their original units. The total loss adds cross-entropy averaged over rows to squared error averaged over regression elements.

Both builds use the [Flex scalar gradient](../README.md). The earlier build (`jointref469`) split tracked outputs and propagated each loss through its slice. The new build (`joint471`) computes the same forward reductions. Its [shared output path](../../../../../../burn/src/_network/heads.rs) saves each block's slope and denominator. One [backward operation](../../../../../../burn/src/_loss/columns.rs) scales and joins the blocks along the column axis, avoiding a separate scatter into a full gradient for each head. The [build flag](../../../../../../burn/bench/metadata.rs) `joint_rows` refers to a separate GPU configuration and was false in both executables.

## Timing

The [controller](../../variants.py) ran 12 seeds starting at 1101 and another 12 starting at 1301. It shuffled the workload order within each seed and balanced which worker went first in adjacent pairs. Each row covers 24 fresh process pairs. Both boundaries reused the same 72 fixtures and worker order. They remain separate comparisons.

Each fit reset weights and Adam state. After one initial update, the timer covered 32 updates, including all losses and the final wait. Group mode staged the batches before timing and waited once inside the interval. Step mode cycled through 16 batches and waited after each update. Each worker ran three warmup fits and repeated that warmup just before its block of 41 samples.

Times give new / earlier milliseconds. P50 and P95 pool 984 samples per build within each row. Rows per second use 32 times the batch size divided by the pooled median in seconds. Paired Ratios give the medians of 24 new-to-earlier block ratios at P50 / P95. Lower Counts give the number of pairs below one for each metric. P95 uses nearest rank 39 in each block and 935 in the pool. First Request gives the median round trip for the first three warmup fits together, including communication but excluding process startup and initial data exchange.

| Boundary | Case | P50 | P95 | Rows per Second | Paired Ratios | Lower Counts | First Request |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| group | joint-tiny | 2.420 / 2.771 | 5.341 / 4.208 | 13,225 / 11,547 | 0.877 / 0.872 | 22 / 19 | 8.3 / 9.5 |
| group | joint-odd | 2.928 / 3.268 | 9.170 / 10.184 | 185,762 / 166,485 | 0.898 / 0.909 | 24 / 17 | 126.9 / 126.8 |
| group | joint-wide | 7.177 / 7.514 | 22.788 / 25.929 | 570,726 / 545,136 | 0.950 / 0.924 | 21 / 15 | 143.9 / 146.6 |
| step | joint-tiny | 2.524 / 2.873 | 5.429 / 8.060 | 12,677 / 11,137 | 0.877 / 0.866 | 23 / 17 | 8.5 / 9.5 |
| step | joint-odd | 2.992 / 3.305 | 4.859 / 5.371 | 181,811 / 164,603 | 0.904 / 0.927 | 22 / 17 | 130.9 / 125.7 |
| step | joint-wide | 7.305 / 7.537 | 12.183 / 12.768 | 560,677 / 543,467 | 0.962 / 0.940 | 23 / 16 | 141.6 / 142.3 |

The two seed columns give paired P50 / P95 ratios in each run of 12 pairs. The [sign intervals](../../../../../../device/bench/_regression/paired.py) use the fifth and twentieth ordered ratios among all 24 pairs per row. They target 95% simultaneous coverage across the 12 comparisons with a Bonferroni adjustment. Every P50 interval lies below one. Every P95 interval includes one.

| Boundary | Case | Ratios at 1101 | Ratios at 1301 | P50 Interval | P95 Interval |
| --- | --- | ---: | ---: | ---: | ---: |
| group | joint-tiny | 0.8775 / 0.8816 | 0.8693 / 0.8615 | 0.8536 to 0.8925 | 0.6999 to 1.0391 |
| group | joint-odd | 0.9063 / 0.9162 | 0.8892 / 0.8658 | 0.8699 to 0.9177 | 0.7747 to 1.0359 |
| group | joint-wide | 0.9517 / 0.9081 | 0.9497 / 0.9472 | 0.9185 to 0.9753 | 0.6804 to 1.1506 |
| step | joint-tiny | 0.8864 / 0.9385 | 0.8702 / 0.8310 | 0.8558 to 0.8977 | 0.6563 to 1.0717 |
| step | joint-odd | 0.9100 / 0.9268 | 0.8991 / 0.9185 | 0.8785 to 0.9331 | 0.6841 to 1.1325 |
| step | joint-wide | 0.9626 / 0.9250 | 0.9622 / 0.9778 | 0.9336 to 0.9892 | 0.7055 to 1.1671 |

## Worker Order and Slow Samples

New First and Earlier First give paired P50 / P95 ratios for the 12 pairs in each order. These subsets use different seeds, so the differences cannot isolate an order effect. The last two columns identify the seed contributing the most samples strictly above each build's pooled P95, with its count and the total above that cutoff. Ties use the earliest seed.

| Boundary | Case | New First | Earlier First | New Tail | Earlier Tail |
| --- | --- | ---: | ---: | ---: | ---: |
| group | joint-tiny | 0.8742 / 0.8791 | 0.8783 / 0.7946 | 1303 (30/49) | 1112 (7/49) |
| group | joint-odd | 0.8966 / 0.9224 | 0.8985 / 0.9083 | 1109 (23/49) | 1111 (31/49) |
| group | joint-wide | 0.9510 / 0.9688 | 0.9497 / 0.8624 | 1111 (29/49) | 1111 (24/49) |
| step | joint-tiny | 0.8713 / 0.8164 | 0.8887 / 0.9385 | 1110 (23/49) | 1110 (37/49) |
| step | joint-odd | 0.9027 / 0.8263 | 0.9076 / 0.9521 | 1109 (6/49) | 1112 (4/49) |
| step | joint-wide | 0.9604 / 0.9823 | 0.9644 / 0.9250 | 1303 (6/49) | 1110 (4/49) |

For grouped batches of one, the new build had a lower block P95 in 19 pairs. Seed 1303 alone supplied 30 of its 49 samples above the pooled P95. For stepwise batches of one, seed 1110 supplied 37 of the earlier build's 49 slow samples. All samples remain in the tables.

The [HW4](../../../../../measurements/hardware.md) run used logical CPU 14. No other project build or test ran alongside it, but the other logical CPU on the same physical core had background work. That load may correlate consecutive blocks. The intervals assume independent process pairs within a row. The reports cannot identify the cause of a particular slow sample.

## Memory

Peak RSS and Anonymous show the largest new / earlier readings in MiB across 24 pairs. Changes give minimum / median / maximum differences in KiB, new minus earlier within each pair. The [Linux counters](../../../control_profiling.py) measure peak process RSS through evaluation and the 129-update check, then sample anonymous memory once after both workers finish their checks.

| Boundary | Case | Peak RSS | RSS Change | Anonymous | Anonymous Change |
| --- | --- | ---: | ---: | ---: | ---: |
| group | joint-tiny | 8.211 / 7.344 | +676 / +868 / +1128 | 0.973 / 0.969 | -4 / +4 / +12 |
| group | joint-odd | 8.441 / 7.648 | +480 / +786 / +948 | 1.199 / 1.203 | -12 / +0 / +8 |
| group | joint-wide | 11.953 / 11.113 | +532 / +834 / +1052 | 4.527 / 4.523 | +0 / +4 / +8 |
| step | joint-tiny | 7.953 / 7.031 | +532 / +870 / +1020 | 0.707 / 0.703 | -4 / +4 / +12 |
| step | joint-odd | 8.156 / 7.367 | +540 / +842 / +1004 | 0.922 / 0.918 | +0 / +4 / +12 |
| step | joint-wide | 11.949 / 11.141 | +544 / +800 / +964 | 4.711 / 4.707 | +0 / +4 / +12 |

Peak RSS was higher in every pair, with median increases of 786 to 870 KiB. Median changes in the anonymous sample were zero or 4 KiB. RSS includes file-backed pages, and a single anonymous sample can miss a transient peak. Neither counter measures allocation traffic.

## Held-Out Quality

The [verifier](../../_review.py) compared losses, final parameters, and predictions on 512 held-out rows at 0, 1, 33, and 129 updates. It used f32 tolerance `5e-6 + 5e-5 × abs(reference)` and an independent f64 calculation of the first loss. Across 576 checkpoints every saved maximum absolute difference was zero. Loss repeats matched, the shorter traces matched the start of the 129-update trace, and no predicted class changed.

Both builds and both boundaries produced the same saved quality metrics per fixture. The table counts each of the 24 seeds once per shape. Classification uses cross-entropy and accuracy. Regression uses root mean squared error and mean absolute error. These synthetic fits test short trajectories with fresh optimizers.

| Case | Metrics | Initial | After 33 | After 129 |
| --- | --- | ---: | ---: | ---: |
| joint-tiny | CE / Accuracy | 0.766881 / 0.505127 | 0.734638 / 0.524414 | 0.708927 / 0.569499 |
| joint-tiny | RMSE / MAE | 0.820823 / 0.667240 | 0.741650 / 0.602714 | 0.651502 / 0.525527 |
| joint-odd | CE / Accuracy | 0.730020 / 0.520508 | 0.606641 / 0.758952 | 0.519273 / 0.852865 |
| joint-odd | RMSE / MAE | 0.758733 / 0.622644 | 0.426811 / 0.342947 | 0.262025 / 0.206795 |
| joint-wide | CE / Accuracy | 1.434799 / 0.249919 | 1.181628 / 0.704427 | 1.155921 / 0.746338 |
| joint-wide | RMSE / MAE | 0.722749 / 0.592518 | 0.316678 / 0.251026 | 0.236715 / 0.188428 |

## Verify Offline

Run the [shared reader](../review.py) with the Python standard library from the repository root.

```sh
python3 -BS crates/bench/compare/training/supervised/flex/review.py --joint
```

The [archive](../../../../../measurements/index.md#supervised-flex) contains the four original JSON reports in execution order. The decompressed SHA-256 is `b44a445bcef0df8a0f80325c466968cd3023b328ef56a59d09af7cd4eed5d122`. The reader checks the digest, schedule, build flags, fixture hashes, numerical records, and timings before regenerating the tables. The reports preserve loss vectors and summaries of dense outputs. They omit the raw parameter and prediction tensors needed for an independent check of individual values.

## Repeat the Comparison

Use the [same release build and thread settings](../README.md#repeat-the-comparison) with `cpu-fast,search`. Preserve `joint471` as `after` and `jointref469` as `before`. Each report includes both executable hashes. The source trees and executables are outside this archive.

```sh
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
compare_flex_columns() {
    taskset -c 14 crates/bench/compare/.venv/bin/python3 -B \
        crates/bench/compare/training/supervised/variants.py "$after" "$before" \
        --joint --pairs 12 --repeat 41 "$@"
}
compare_flex_columns --seed 1101 > group-1101.json
compare_flex_columns --seed 1101 --step > step-1101.json
compare_flex_columns --seed 1301 --step > step-1301.json
compare_flex_columns --seed 1301 > group-1301.json
```
