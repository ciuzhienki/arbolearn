# Where the GPU Waits Between Updates

**Grouping losses cut event synchronization calls from 222 to 6.** GPU gaps still covered 78% and 85% of the two grouped traces. These [profiles](../../../../crates/bench/measurements/samples.md) (`gaps.csv`) use [HW5](../../../../crates/bench/measurements/hardware.md) and two host CPUs. Each request trains Double DQN on 37 resident batches of 23 rows from lake, with 53 hidden units, seed 41, and a target copy every eight updates. The executable and workload fingerprints start with `ef62d20c2989` and `59244234d4b9`.

## Two Timelines

The [trace reader](../../../../crates/bench/compare/training/control_profile_trace.py) takes the union of kernels and transfers. Idle time covers gaps in that union. Host gaps separate CUDA API calls and can include CPU work, waiting, and GPU execution. Adding host and device times would count overlap twice.

The gradient graph returns a loss after each step in `gStep` and `gRef`. It returns all losses together in `gFit` and `gFitWarm`. The table divides each total in milliseconds by three requests, including gaps between requests. The CSV retains totals and prefixes names with `prof-`.

| Capture | GPU Span | Active | Idle | Host API | Host Gaps | Sampled SM MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eager` | 42.09 | 5.83 | 36.25 | 6.91 | 35.35 | n/a |
| `gStep` | 31.43 | 4.45 | 26.98 | 7.30 | 24.27 | n/a |
| `gFit` | 27.18 | 5.85 | 21.33 | 6.06 | 21.58 | n/a |
| `jFit` | 6.61 | 5.11 | 1.50 | 1.96 | 5.00 | n/a |
| `eagerWarm` | 53.00 | 4.93 | 48.07 | 7.25 | 45.95 | 720 |
| `gRef` | 32.86 | 5.62 | 27.24 | 6.80 | 29.83 | 630--690 |
| `gFitWarm` | 38.88 | 5.77 | 33.11 | 6.25 | 32.93 | 630 |
| `jWarm` | 7.26 | 2.09 | 5.17 | 2.59 | 5.19 | 1590 |
| `fixedWarm` | 3.31 | 2.01 | 1.30 | 2.94 | 0.65 | 1590 |

Even if every recorded CUDA call overlapped a GPU gap, at least **15.27 and 26.85 ms** of idle time per grouped request would remain outside the calls. Subtract `api_ms` from `idle_ms` and divide by `repeat`. Locating those intervals requires timestamps for the caller and the CUDA service thread.

Clock and warmup differences limit comparisons. In `jWarm`, one 10.24 ms gap accounts for 66% of GPU idle time. Only two clock samples cover that capture. Tracing individual nodes also changes execution. Use [paired measurements](README.md) for latency.

## What Grouping Changed

Both modes launched the gradient graph once per update and downloaded 111 separate losses totaling 444 bytes with no uploads. The grouped copies took about 0.06 ms per request on the device. The `event_sync` column counts `cuEventSynchronize` calls. A [follow-up on loss buffers](losses.md) reduced the number of transfers while preserving the byte count and waits.

The span decreased from `gStep` to `gFit` and increased from `gRef` to `gFitWarm`. Grouping also permits [score reuse](../replay.md) after target copies within a fit. Four opportunities per request saved two matrix products each. This explains the change from 999 to 975 matrix kernels across three requests. Set the target period longer than the fit to remove this difference.

Both grouped captures ran 1,665 kernels inside the graph and 1,243 or 1,244 outside. Target evaluation and Adam still run separately. Both JAX scans ran all 2,679 kernels in graphs with 114 graph launches. The [fixed fit](../replay.md#a-fixed-sequence-of-updates) used just three launches. It replays a predetermined sequence from the same initial state.

The [service thread and Adam experiments](dispatch.md) measured where host time went and whether grouping the remaining Adam launches helped.

## First Use and Memory

The first request after setup in `gFitFirst` recorded nine module calls and an 8 MiB allocation. Gaps longer than 500 µs between CUDA calls totaled 117.13 ms. Those gaps cannot identify compilation. Separate compiler logs show no new records during warmup or repeated training for eager Burn and JAX. CubeCL compiler logging interferes with graph capture, leaving the gradient path unmeasured here.

All warm captures recorded zero new device allocations at the driver. Five separate allocator snapshots from 14 through 26 grouped requests each showed 226,048 live bytes and 16 MiB reserved. Snapshots can miss temporary allocations.

## Reproduce

Set `bin` to the [public CUDA build](../../../../crates/bench/compare/cubecl/README.md#use-the-public-cuda-service-with-unmodified-dependencies) with `cube-lt`. Use Bash, Nsight Systems, and the JAX comparison environment. The [exporter](../../../../crates/bench/compare/training/control_gaps.py) checks that the inputs share a workload, executable, and worker configuration. Select matrix kernel fragments for the GPU under test.

```bash
set -eu
: "${bin:?Set bin to the CUDA example}"
bench=crates/bench/compare/training
out=$(mktemp -d)
capture_training() {
    local prefix="$out/prof-$1"
    shift
    python3 "$bench/control_profile.py" --program "$bin" --output "$prefix" \
        --workers 2 --task lake --method double --steps 37 --sync 8 \
        --batch 23 --hidden 53 --warmup 14 --repeat 3 "$@" > "$prefix.json"
}
capture_training gFit --engine gradient
capture_training gStep --engine gradient --boundary step
capture_training eager
capture_training jFit --jax
capture_training gMem --engine gradient --memory
capture_training burnRebuild --compilations
capture_training jaxRebuild --jax --compilations
capture_training gFitFirst --engine gradient --cold
capture_training gFitWarm --engine gradient --warmup 105 --sample-clocks
capture_training gRef --engine gradient --boundary step --warmup 105 --sample-clocks
capture_training eagerWarm --warmup 105 --sample-clocks
capture_training fixedWarm --engine graph --warmup 620 --sample-clocks
capture_training jWarm --jax --warmup 620 --sample-clocks
python3 "$bench/control_gaps.py" --gemm-symbol 'volta_sgemm_,gemmSN_' \
    "$out"/prof-{eager,gStep,gFit,jFit,eagerWarm,gRef,gFitWarm,jWarm}.json \
    "$out"/prof-{fixedWarm,gFitFirst,burnRebuild,jaxRebuild,gMem}.json > "$out/gaps.csv"
```
