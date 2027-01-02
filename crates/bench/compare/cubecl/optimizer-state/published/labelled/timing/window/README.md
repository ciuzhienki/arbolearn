# Checking Several Adam Groups Together

Deferring loss checks and state export to the end of a 32-update window reduced P50 and P95 in all 36 matched process pairs on one NVIDIA A16. The paired median reduction in P50 ranged from 20.0% to 34.9% across the three tasks. Both paths publish the learner once per window.

## What Changes Within a Window

The [protocol](protocol.md) holds the transaction boundary fixed. The [session](../../resume.rs) checks the clock and report length before binding the new optimizer.

- `once` checks losses and exports independent weights and moments after every group of eight updates. The next replay imports that state.
- `window` keeps [private graph outputs](../../../../../../../../burn/src/_capture/groups/sequence/window.rs) across groups and saves earlier [loss reports](../../deferred.patch) in separate buffers. It copies the final weights and moments and checks all 32 losses together before committing the learner.

Each replay still needs the current inputs and Adam schedule. A late check can waste work when an early group produces a loss of `NaN` or infinity. The entire window must then leave the published learner unchanged. This experiment combines changes to intermediate copies, state handling, and report checks. The timings alone cannot count transfers or device waits, or isolate their individual costs.

## Measurements

The [worker](../probe.rs) uses the same synthetic tasks and [measurement rules](../README.md#measurements) as the publication study. This run uses separate seeds 8201 through 8212. Each mode runs first in six of 12 process pairs per case. Compare within this run because the worker build and seeds differ between studies.

Following one ordinary update, both modes carry optimizer and model state through 34 intervals of 32 updates on resident batches. The timer includes schedule preparation through the final device wait. Input staging, snapshots, and memory queries fall outside the interval. The first three intervals warm up the learner.

Values appear as `window / once`. Times in milliseconds give medians across processes of each process's P50 and P95 at ranks 16 and 30 of 31. Rows per second use the unrounded P50. Paired columns summarize the median of ratios within seeds. Lower counts give the number of pairs with lower P50 and P95 respectively. The 31 consecutive intervals within a worker share training state.

| Case | P50 | P95 | Rows per Second | Paired P50 | Paired P95 | Lower Counts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ce-odd | 1.292 / 1.739 | 1.339 / 1.975 | 421,105 / 312,829 | 0.7489 | 0.6794 | 12 / 12 |
| mse-wide | 1.639 / 2.060 | 1.701 / 2.237 | 2,499,841 / 1,988,525 | 0.8001 | 0.7635 | 12 / 12 |
| soft-tiny | 0.773 / 1.186 | 0.823 / 1.522 | 41,397 / 26,990 | 0.6515 | 0.5393 | 12 / 12 |

Setup in milliseconds includes adoption of the existing optimizer and recording. Adoption and publication use host timers in microseconds. Publication measures binding and replacing state. Its small changes cannot explain the full reduction in elapsed time. Peak process RSS and the device sample give maxima across workers in MiB. The single device reading after interval 34 cannot establish the peak cost of retaining intermediate buffers.

| Case | Setup | Adoption | Publication P50 | Publication P95 | Peak RSS | Device Sample |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ce-odd | 192.164 / 189.360 | 374.071 / 362.589 | 27.722 / 29.088 | 37.392 / 43.230 | 452.23 / 452.17 | 88 / 88 |
| mse-wide | 70.571 / 71.900 | 393.933 / 400.358 | 30.267 / 28.660 | 41.808 / 41.162 | 428.15 / 428.24 | 96 / 96 |
| soft-tiny | 172.579 / 171.721 | 372.518 / 370.791 | 23.781 / 28.445 | 33.628 / 35.707 | 441.58 / 441.80 | 88 / 88 |

## Training Checks

All 1,090 f32 losses matched bit for bit in each pair. So did weights, both Adam moments, and predictions on 512 held-out rows at the four checkpoints. The clock advanced correctly through every interval. Step 1090 follows an ordinary update after leaving the session. The table reports mean accuracy or mean absolute error across seeds. A failed comparison blocks the timing result for that case.

| Case | Measure | Passed | Step 33 | Step 129 | Step 1089 | Step 1090 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ce-odd | Accuracy | 12 | 0.661947 / 0.661947 | 0.779785 / 0.779785 | 0.816081 / 0.816081 | 0.816243 / 0.816243 |
| mse-wide | MAE | 12 | 0.253147 / 0.253147 | 0.192158 / 0.192158 | 0.066324 / 0.066324 | 0.066411 / 0.066411 |
| soft-tiny | Accuracy | 12 | 0.377279 / 0.377279 | 0.432129 / 0.432129 | 0.521810 / 0.521810 | 0.521973 / 0.521973 |

## Sensitivity to Periodic Cleanup

The [root counter](../../../../../../../../burn/src/_capture/gradient.rs) triggers cleanup at 256 exported parameter tensors. Four parameters per group and four exports per interval put the reference at this threshold on intervals 16 and 32, counting warmups from one. The window exports four parameters per interval and accumulates 136 over this run. Its first scheduled cleanup falls at interval 64, outside the timed study.

The next table counts how often the two marked intervals reached or exceeded their process P95, out of 24 observations per case and mode. Across tasks, this occurred 16 of 72 times for `window` and 60 of 72 for `once`.

| Case | Marked at or Above P95 | Full Ratio | Reduced Ratio | Reduced Wins |
| --- | --- | ---: | ---: | ---: |
| ce-odd | 6 / 19 | 0.6794 | 0.7108 | 12 |
| mse-wide | 6 / 18 | 0.7635 | 0.7916 | 12 |
| soft-tiny | 4 / 23 | 0.5393 | 0.6505 | 12 |

The [post hoc analysis](sensitivity.py) omits intervals 16 and 32 on both sides of each pair and recomputes P95 at rank 28 of 29. Reduced wins count paired ratios below one after removal. All 36 pairs still favor the window, with a smaller median advantage in each task. The primary estimates retain all measured intervals. This check cannot isolate the cost of cleanup or predict the tail over repeated 64-interval cycles.

These results cover continuing training on three small networks. They leave fresh fits, JAX comparisons, and policy quality to separate experiments. The measurements use the temporary test build. The [Rust API](../../../../../../../../../docs/design/learning.md#continue-training-on-resident-groups) now exposes grouped training. Compare [one fixed graph](../bound/README.md) and [the JAX control](../jax/README.md) separately.

## Check the Archive

Use Python 3.11 or later from the repository root. The [archive](../../../../../../../measurements/index.md#cubecl-optimizer) retains the process timings, numerical comparison records, and digests. Its uncompressed SHA-256 is `fbdce152fd2f446c089bb1d76f3140a5bd2a0962d754233f7e2d5cb9225b3887`.

```sh
study=crates/bench/compare/cubecl/optimizer-state/published/labelled/timing
python3 -BS "$study/review.py" --window --readme
python3 -BS "$study/window/sensitivity.py" --window --readme
```

## Collect New Measurements

Follow the [build and test instructions](../README.md#collect-new-measurements) on an idle A16. The archived [versions](versions.txt) use Rust 1.100.1 and Burn 0.22.1. Use the same shell and release worker with fresh directories. Pass `--window` to both controllers.

```sh
python3 -BS "$study/run.py" --window "$worker" "$base/window-raw"
python3 -BS "$study/review.py" --window --raw "$base/window-raw" \
    --directory "$base/window-check" --create
```
