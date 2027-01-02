# Fixed-Shape Host Prediction

The [protocol](protocol.md) compares ordinary host prediction, an eager fixed batch and the same fixed batch with a CUDA graph. It is a development test of one frozen Othello network.

## What Changed on HW4

**Only Winograd at both primary sizes recovered the graph switch within 32 additional predictions.** The worst estimates were 23 calls at one row and 32 at 32 rows. FMA needed 45 and 61. This misses the [predefined condition](protocol.md#decision-rule) for a general 32-call follow-up. All four primary cells qualify for a longer, fixed-shape test. Both 128-row controls missed the 10% time threshold.

Each row below covers 108 matched triplets. Times are microseconds per complete blocking prediction. The first three columns of times show means. The median compares direct with graph. The last two columns give separate figures against direct and fixed, in that order. A slowdown counts one paired prediction in which graph took longer. Payback uses the slowest recovery across the three processes, assuming constant savings after switching from a warm baseline.

| Mode | Rows | Direct | Fixed | Graph | Median Direct → Graph | Slowdowns | Payback Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FMA | 1 | 338.2 | 338.9 | 262.7 | 332.7 → 262.5 | 0 / 0 | 45 / 35 |
| FMA | 32 | 421.5 | 427.6 | 361.4 | 369.9 → 311.2 | 0 / 0 | 61 / 41 |
| Winograd | 1 | 353.4 | 350.7 | 197.6 | 335.3 → 198.9 | 0 / 0 | 23 / 18 |
| Winograd | 32 | 429.6 | 427.0 | 312.4 | 416.7 → 311.9 | 0 / 0 | 32 / 24 |
| FMA | 4 | 337.3 | 337.9 | 249.7 | 353.6 → 287.1 | 0 / 0 | 37 / 28 |
| FMA | 128 | 1260.4 | 1266.4 | 1228.3 | 1252.5 → 1223.5 | 3 / 1 | 171 / 102 |
| Winograd | 4 | 365.4 | 365.0 | 185.4 | 358.8 → 164.1 | 0 / 0 | 32 / 28 |
| Winograd | 128 | 791.7 | 793.1 | 715.4 | 823.1 → 766.4 | 0 / 0 | 65 / 37 |

The fixed eager path ranged from 0.77% faster to 1.45% slower than ordinary prediction. Holding its staging and addresses constant, graph replay reduced mean time by 15.5--43.7% in the four primary cells. Every primary comparison also improved p95. These are interleaved calls on one machine. A sequence of short or changing shapes can repeatedly pay setup costs. A complete tree search and uninterrupted replay blocks still need separate measurement.

The [process records](../../../../measurements/samples.md) (`processes.tsv`) put median model construction at 325.5 ms and the first direct call at 104.6 ms, including first use of shared resources. Switching to graph from warm direct cost a median 3.17 ms, or 2.29 ms from warm fixed. These sequential setup observations cannot rank independent cold starts. Across 2,592 timed and 72 dry calls the three paths agreed bit for bit within each shape and mode. The largest discrepancy on the independently checked forward scores was 8.64 × 10⁻⁷ or less.

## Cost and Coverage

One registered attempt ran on 2026-12-30 with logical CPU 10 for workers and 11 for the sampler. It took 19.71 s including collection and checks around the workers. The 24 serial workers used 18.045 s elapsed and 14.189 CPU seconds with peak host RSS 752,244 KiB. Their setup took 11.066 s, timed prediction took 1.309 s, and the remaining 5.670 s includes launch, I/O, checks, and teardown. The shared panel preparation and file write took 8.06 ms and 0.15 ms. The 109,890 charged rows represent 56,263,680 input bytes and 29,010,960 output bytes.

The board sampler returned 166 usable readings, 5--13 per worker, with gaps of 105--145 ms. The sandbox blocked the optional line-buffering helper for the sampler. The observed gaps show no long interruption. Workers used a separate environment. Board-wide observed peaks were 176 MiB, 17% utilization, 52.77 W and 1,665 MHz. These samples cover process startup and shutdown and can miss short bursts. No other compute process appeared in the endpoint checks.

## Reproduce

Use Python 3.11 or newer. The ordinary checks use the standard library, a private copy of the library sources, and no CUDA device. From the repository root run

```sh
d=crates/bench/compare/compute/parallel/hostgraph
python3 -BS "$d/test_hostgraph.py"
```

The original `compute-endplay` attachment contains the [frozen model and development roots](../endplay/training/README.md). Use its extracted `records/input` directory. The experiment generates features locally. The [build](build.py) copies the measured Burn sources, drops example targets, and adjusts relative dependency paths. The only change to the library code is a private test module declaration in the copy. The hook, original files, three test modules and registered executable have [separate fingerprints](../../../../measurements/samples.md) (`worker.json`). A rebuild can have different executable bytes.

To verify the [registered records](records.sha256) on a CPU after restoring both attachments, run

```sh
input=crates/bench/compare/compute/parallel/endplay/records/input
python3 -BS "$d/review.py" --records "$d/records" --input "$input"
```

Only `input/final.f32` and `input/development.txt` are needed from the other group. To check alternate extraction paths, point `--input` to that group's input directory and `--records` to the directory holding the 27 host graph files. The [reader](review.py) checks the registered raw bytes, verifies selected forward predictions independently, and regenerates the [processes](../../../../measurements/samples.md) (`processes.tsv`), [sensor coverage](../../../../measurements/samples.md) (`resources.tsv`), [pairs](../../../../measurements/samples.md) (`pairs.tsv`), and [decisions](../../../../measurements/samples.md) (`screen.tsv`). It can verify the archived score vectors and their consistency across restarts. The worker itself performed the comparison of every individual prediction before dropping redundant copies.

For a fresh run, use a Linux host with a prepared offline Cargo cache, CUDA, cuBLAS, cuDNN 9, Tracel LLVM 23.1.0-4, `nvidia-smi`, `taskset` and `stdbuf`. Put the LLVM bundle under `$XDG_DATA_HOME/tracel`. An existing `LLVM_SYS_231_PREFIX` must name that same bundle. Keep its spelling unchanged across builds to avoid invalidating dependent artifacts. Make CUDA libraries available to the dynamic loader. The build uses Rust release mode and the locked `cpu-fast,cuda-fast,resident` combination. `--check` runs the two synthetic device tests. Select two permitted logical CPUs on distinct physical cores and reserve the device before checking or collecting.

```sh
work=$(mktemp -d)
python3 -BS "$d/build.py" --work "$work/build" --check
python3 -BS "$d/collect.py" --worker "$work/build/host-test" \
  --cpu "$cpu" --sampler "$sampler" --input "$input" --records "$work/records" --fresh
python3 -BS "$d/review.py" --records "$work/records" --input "$input" --fresh --out "$work/tables"
```

## Collection Controls

Apply the [pre-collection amendment](amendment.md) with the protocol. Use a single reserved GPU. Check `nvidia-smi --query-compute-apps=pid --format=csv,noheader` before starting and after the collector exits. The collector repeats these checks and records counts only. Set `LD_LIBRARY_PATH` to absolute library directories containing `libcublas.so` and `libcudnn.so.9`. The registered files came from cuBLAS 13.8.0.4 and cuDNN 9.24.0.43. Keep `CUDA_VISIBLE_DEVICES` unset or set to `0`. Unset `CUDA_LAUNCH_BLOCKING`, `LD_PRELOAD`, `LD_AUDIT` and custom Rust compiler flags or wrappers. Workers receive the [fixed settings](runtime.py), home and loader directories, and the current job directory. Paths are omitted from records.

On an interrupted attempt, retain the output directory and inspect `status.json`. Confirm that the worker and sampler have exited before releasing the device. Terminate only surviving processes from that attempt. If an abrupt shutdown leaves a staging directory, remove only the private staged files after retaining diagnostics. A partial attempt never resumes. Give each fresh attempt its own directory and use `--fresh` for both collection and review.
