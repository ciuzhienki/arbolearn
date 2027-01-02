# CUDA Graph Replay by Width on NVIDIA A16

Across four replay widths, the sum of graph kernel durations varied by less than 1% within each workload. The first `cuGraphLaunch` call took longer at each larger width in these traces. At width 32 one call submitted all 32 updates. At width 8 four calls each submitted eight updates.

The [paired Rust controls](../../controls/README.md) found lower P50 and P95 at width 8 in all 36 pairs against width 32. They used `ml3`, seeds 461 through 472, and no profiler. These traces used `ml4` and seed 41. Nsight Systems tracks individual graph nodes and can substantially perturb launch time. The traces cannot measure the cost of a launch without profiling or rank the four widths by throughput.

## First Graph

The [controller](../../windows.py) ran widths 8, 32, 4, and 16 in that order on each workload. Each width used a separate process and one capture after six warmup fits. The [capture boundary](../README.md#capture-boundary) excludes the prefix update and covers the next 32 updates. Both tables give times in microseconds.

* The Refreshes column counts direct GPU kernels before the first graph. First Start measures from entry into `cuProfilerStart` to the first such kernel. This interval includes time before any kernel runs. Work sums the direct kernel durations. Span includes gaps from the first refresh start through the last refresh end.
* To Graph measures from the end of the last initial refresh to the start of the first graph kernel. First API and All Graph APIs give the host duration of the first `cuGraphLaunch` and the sum across all launches. Host intervals can overlap device intervals. Adding the API durations to the GPU times would double count work.
* Start Offset equals the first graph kernel start minus the return time of the first launch API. At width 32 the traces put the first graph kernel before the host call returned in two cases. The signed offsets describe the profiler timestamps.

| Case | Width | Refreshes | First Start | Work | Span | To Graph | First API | All Graph APIs | Start Offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | 4 | 3 | 338.846 | 4.608 | 68.191 | 185.663 | 164.968 | 702.495 | 1.479 |
| ce-odd | 8 | 4 | 450.491 | 7.327 | 89.087 | 280.637 | 260.333 | 704.841 | 0.736 |
| ce-odd | 16 | 6 | 401.835 | 11.584 | 129.279 | 455.100 | 430.958 | 734.561 | 1.145 |
| ce-odd | 32 | 10 | 1089.308 | 19.807 | 194.046 | 829.560 | 803.297 | 803.297 | 0.026 |
| mse-wide | 4 | 3 | 390.121 | 5.792 | 62.272 | 193.470 | 170.228 | 730.160 | 1.985 |
| mse-wide | 8 | 4 | 472.666 | 8.192 | 75.200 | 278.941 | 257.038 | 704.258 | 1.332 |
| mse-wide | 16 | 6 | 679.576 | 13.856 | 99.136 | 466.971 | 440.024 | 740.118 | 0.919 |
| mse-wide | 32 | 10 | 693.110 | 24.576 | 229.502 | 1181.525 | 1150.732 | 1150.732 | -3.627 |
| soft-tiny | 4 | 3 | 331.462 | 4.672 | 103.039 | 160.702 | 136.903 | 573.493 | 1.418 |
| soft-tiny | 8 | 4 | 606.811 | 6.304 | 92.095 | 239.134 | 217.086 | 542.726 | 0.425 |
| soft-tiny | 16 | 6 | 557.139 | 11.264 | 118.303 | 410.428 | 386.736 | 603.459 | 0.266 |
| soft-tiny | 32 | 10 | 895.863 | 20.031 | 188.926 | 634.586 | 606.481 | 606.481 | -0.401 |

These recordings predate [binding immutable inputs](../../../../../../burn/src/_capture/groups/sequence.rs) for a single group. The [refresh code](../../../../../../burn/src/_cube/refresh.rs) copies up to eight tensors per kernel. At the time, each [group](../../../../../../burn/src/_capture/groups.rs) refreshed one schedule, four parameters, two Adam moments per parameter, and [two tensors per update](../../../../../../burn/src/supervised/replay.rs). Later groups also save the preceding loss vector. For these widths both the first and later refreshes require 3, 4, 6, or 10 kernels per launch. Width 32 therefore used more initial refreshes than width 8 but fewer overall (10 versus 16).

## Kernel Timeline

The controller grouped consecutive kernels by whether they carried a graph node identifier. Each direct group preceded a graph group on one ordered stream. The count and total duration of direct kernels matched the `refresh_kernel_` symbols in every capture. The Nodes column gives the kernel count per graph launch.

The Work columns sum kernel durations across groups of each kind. The Gaps columns sum the differences between group spans and work. The Between column adds the intervals from the end of one group to the start of the next, in both directions. These five time columns partition the interval from the first kernel start to the last kernel end. They exclude the tail of the final loss read. Host waits can overlap these intervals. A gap in kernel activity alone cannot establish device idleness.

| Case | Width | Launches | Nodes | Direct Work | Direct Gaps | Graph Work | Graph Gaps | Between |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ce-odd | 4 | 8 | 69 | 34.688 | 89.887 | 1081.909 | 41.312 | 678.362 |
| ce-odd | 8 | 4 | 137 | 27.039 | 88.128 | 1076.471 | 40.960 | 501.369 |
| ce-odd | 16 | 2 | 273 | 23.168 | 121.535 | 1079.510 | 41.087 | 557.051 |
| ce-odd | 32 | 1 | 545 | 19.807 | 174.239 | 1087.094 | 40.640 | 829.560 |
| mse-wide | 4 | 8 | 69 | 43.552 | 121.568 | 1424.241 | 40.288 | 753.305 |
| mse-wide | 8 | 4 | 137 | 32.192 | 76.192 | 1418.738 | 41.376 | 287.997 |
| mse-wide | 16 | 2 | 273 | 27.392 | 90.272 | 1426.163 | 41.216 | 471.003 |
| mse-wide | 32 | 1 | 545 | 24.576 | 204.926 | 1431.539 | 41.632 | 1181.525 |
| soft-tiny | 4 | 8 | 53 | 35.360 | 283.710 | 579.354 | 28.832 | 810.680 |
| soft-tiny | 8 | 4 | 105 | 24.576 | 205.054 | 576.922 | 28.800 | 687.962 |
| soft-tiny | 16 | 2 | 209 | 21.888 | 123.359 | 577.434 | 28.896 | 645.242 |
| soft-tiny | 32 | 1 | 417 | 20.031 | 168.895 | 582.331 | 29.023 | 634.586 |

For `soft-tiny` the first-to-last kernel interval was 1,435 microseconds at width 32 and 1,523 at width 8. The ordering differs from the independent elapsed times in the paired controls. Each capture returned 128 bytes of losses in total, with as many device-to-host copies as launches. The exports include one `cuCtxSynchronize` after `cuProfilerStop` in every case. Counting that call as a training wait would extend the capture boundary.

## Verify Offline

The [compressed archive](../../../../../measurements/index.md#supervised-profiling) stores a manifest followed by the original `windows.json` line. The manifest retains the worker file names and hashes without local paths. The SHA-256 digest of the decompressed archive is `5b48397775ac83ced57893fb37acaa9f84770be9c7a2878dabd1b211288f0e3b`.

The [reader](verify.py) checks the worker and profiler against the [earlier captures](../README.md), compares the [package list](../../archive/gpu/versions.txt), reconstructs API distributions, and verifies the timeline against the kernel and copy counts. All nine comparisons with width 8 recorded zero maximum difference in the 33 losses, final parameters, and held-out scores. The loss vectors and quality metrics agree with the earlier width 8 sequence. The archive retains grouped kernel intervals and summaries of dense outputs. It cannot recover individual node timestamps or independently compare the original tensors.

```sh
folder=crates/bench/compare/training/supervised
python3 -BS "$folder/profiling/windows/verify.py"
python3 -BS "$folder/profiling/windows/verify.py" --segments
```

The second command prints 45 launches as CSV. Times use nanoseconds relative to the first CUDA API event. The reader pairs launch calls and graph groups by order. Append `--raw "$directory"` to check `wins2/windows.json` against the original and the manifest against `out/win-worker8.sha256`, `out/versions.txt`, and `out/nsys8.txt`. Add `--create` to rebuild a missing archive.

For another capture use the [same build and environment](../README.md#collect-another-set) with a fresh output directory.

```sh
crates/bench/compare/.venv/bin/python3 -B "$folder/windows.py" "$worker" width-captures
```
