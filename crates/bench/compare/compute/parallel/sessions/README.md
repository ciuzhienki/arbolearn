# Consecutive Prediction Sessions

The [protocol](protocol.md) and [pre-collection amendment](amendment.md) test an entire switch from an already warm host predictor to a private fixed-shape graph cache. Earlier [host timings](../hostgraph/README.md) measured interleaved predictions. The [transport study](../transport/interface.md) used resident matrices, device layout conversion, and a separate upload path. Those routes stay outside this comparison.

## Results on HW4

**No single request count passed for every fixed shape and mode.** At 32 calls only Winograd with one row passed the closed-time rule. Its latency warning rules out recommending that switch for response time. At 128 calls three of the four fixed cells passed. FMA with 32 rows saved 5.8% against direct and lost one of six matched sessions. The earlier [switch estimate](../../../../measurements/samples.md) (`../hostgraph/screen.tsv`) suggested Winograd at 32 rows might recover the cost in 32 calls. In this measurement the mean saving was just 2.2% and two of six sessions lost to direct.

Each process ran one case after warming direct at both sizes. Every fixed case paid for its process's first graph capture. The alternating cases recorded two graphs in one process. The experiment does not estimate subsequent sessions in an already warmed graph service.

Times below are mean milliseconds for a full run, including switch and closing costs. For each comparison, the ratio divides the summed graph time by the summed baseline time. Each fixed cell has six matched processes. Each alternating cell has eight. A pass requires the [four checks](protocol.md#decision-before-collection) against both baselines. A warning means pooled p95 rose by more than 5% or more than 10% of paired requests lost by over 5% against either baseline.

| Mode | Rows | Calls | Direct | Eager | Graph | Graph / Direct | Graph / Eager | Pass | Warning |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| FMA | 1 | 32 | 9.86 | 10.88 | 9.63 | 0.977 | 0.885 | No | Yes |
| FMA | 32 | 32 | 16.60 | 17.64 | 17.53 | 1.056 | 0.994 | No | Yes |
| FMA | 1 | 128 | 41.78 | 43.26 | 35.41 | 0.848 | 0.819 | Yes | No |
| FMA | 32 | 128 | 62.26 | 62.84 | 58.62 | 0.942 | 0.933 | No | No |
| Winograd | 1 | 32 | 11.63 | 12.16 | 7.79 | 0.670 | 0.640 | Yes | Yes |
| Winograd | 32 | 32 | 13.25 | 13.85 | 12.95 | 0.978 | 0.935 | No | Yes |
| Winograd | 1 | 128 | 45.49 | 47.98 | 28.23 | 0.620 | 0.588 | Yes | No |
| Winograd | 32 | 128 | 49.81 | 50.64 | 34.98 | 0.702 | 0.691 | Yes | No |
| FMA | 1 ↔ 32 | 128 | 41.35 | 42.49 | 31.92 | 0.772 | 0.751 | Yes | No |
| Winograd | 1 ↔ 32 | 128 | 46.14 | 48.26 | 25.81 | 0.559 | 0.535 | Yes | No |

**A "No" in the warning column can hide a spike.** In a fixed 128-call session the first two requests account for just 1.56% of observations. FMA at one row raised no warning there, yet its worst capture request took 7.31 times as long as direct. The [closed times](../../../../measurements/samples.md) (`screen.tsv`) charge those delays. The [per-shape breakdown](../../../../measurements/samples.md) (`phases.tsv`) shows when they occurred. With just six or eight observations per startup phase and shape, the nearest-rank p95 is the observed maximum.

| Graph Requests over 5% Slower | Against Direct | Against Eager |
| --- | ---: | ---: |
| First use of a shape | 80 / 80 | 15 / 80 |
| Second use, including capture | 80 / 80 | 80 / 80 |
| Later requests | 7 / 5,728 | 58 / 5,728 |

All later losses above 5% were in FMA at 32 rows over 128 calls. In that cell graph took longer than eager on 93 of 756 later requests and lost over 5% on 58. Including startup, 65 of 768 lost over 5% against eager. The largest [paired ratios](../../../../measurements/samples.md) (`pairs.tsv`) were 14.00 against direct and 14.07 against eager at a Winograd capture with 32 rows over 32 calls. Both cost about 5.60 ms extra. The largest absolute increase against direct was 5.72 ms in FMA at 32 rows over 128 calls.

Compare matched routes within a case. [Their order](../../../../measurements/samples.md) (`blocks.tsv`) is balanced, but the workloads and clock histories differ across cases. The [prefixes](../../../../measurements/samples.md) (`prefixes.tsv`) exclude final cleanup. These ten screens reuse [HW4](../../../../measurements/hardware.md), one model, and 256 public roots. Repeated requests and restarts provide descriptive evidence only.

**Alternation rewarded keeping both shapes.** With one slot the worker reserved a new batch on every call and never reached capture. This took 74.93 ms for FMA and 90.98 ms for Winograd, respectively 81.2% and 97.2% slower than direct. Two slots added 1,110,024 bytes of device buffers for FMA and 5,826,056 bytes for Winograd above the warm direct storage of 1,074,944 and 4,022,784 bytes. These [logical sizes](../../../../measurements/samples.md) (`blocks.tsv`) exclude graph metadata, allocator pools, and library workspace outside the plans. Results cover strict alternation only. Real searches can encounter short last batches and many other sizes.

All scores agreed bit for bit for the same board, shape, and arithmetic mode. Independent forward checks on the selected panel rows differed by less than 8.1 × 10⁻⁷. The experiment measured predictions on already encoded boards. It gives no estimate of solver quality, tree work, or the speed of a full game request.

## Accounting

One registered attempt on 2026-12-30 took 55.14 seconds. The [64 workers](../../../../measurements/samples.md) (`resources.tsv`) took 49.584 seconds elapsed and 41.059 CPU seconds. Model construction and two startup calls per worker used 28.533 seconds, the 208 sessions 7.506 seconds, and other process costs 13.545 seconds. The median load, first one-row call and first 32-row call took 326.1, 107.3 and 3.43 ms. This sequence charges shared initialization to the earliest operation. Peak worker RSS was 744,300 KiB. The 327,360 total prediction rows represent 167,608,320 input bytes and 86,423,040 output bytes.

No other compute process appeared at the observed process boundaries. A competing job could start and finish between checks. The sandbox prevented the monitor's optional line-buffering library from loading. The [monitor](../../../../measurements/samples.md) (`monitor.tsv`) returned 494 usable readings with gaps of 104 to 169 ms. Each worker had 5 to 16 readings. The board peaked at 176 MiB, 24% utilization, 72.8 W and 1,875 MHz in these samples. Short sessions can fall entirely between readings.

## Reuse and Integration

The direct control uses the existing CPU-facing method on `CudaResidual`, including its full cache. The candidate reuses the private [batch implementation](../hostgraph/hostgraph.rs). The [linker script](link.py) injects a private binary entry point into a checked copy of the Burn source and reuses the release dependencies. It does not change the production crate.

For integration without a new public method, the existing `predict` implementation could own optional prepared storage inside its private cache. Store owned buffers and graphs there and borrow the model only for each call. Storing a batch that borrows its enclosing model would create a self-reference. Use the existing cache exclusion guard once per request. Preserve short and empty requests, ordinary eager behavior on cold or unsupported shapes, both arithmetic modes, CPU backends, and all training interfaces. Clear graph state with the cache and before model replacement or trainer reset. The measured caller knows the lifetime. An internal dispatch policy would need separate evidence for unknown lifetimes, pressure on memory, device failures, and the cost of a wrong prediction. An interrupted submission must complete or retire its resources before any later use.

## CPU Checks

From the project root with Python 3.11 or newer run

```sh
d=crates/bench/compare/compute/parallel/sessions
python3 -BS "$d/test_sessions.py"
```

The tests use a synthetic panel and simulated workers, require neither a device nor attachments, and never run Cargo. The [reader](check.py) needs the session records and two files from the extracted `compute-endplay` group. Supply its `records/input` folder containing `final.f32` and `development.txt`. The source snapshot must match [`hostgraph`](../../../../measurements/samples.md) (`../hostgraph/worker.json`).

```sh
input=crates/bench/compare/compute/parallel/endplay/records/input
python3 -BS "$d/check.py" --records "$d/records" --input "$input"
```

## Independent Repeat

Use the [`hostgraph` environment](../hostgraph/README.md#collection-controls) and the JSON compiler messages from an existing [locked CUDA endplay build](../endplay/build.py). Keep its dependency artifacts in place. The link step uses the release dependencies from that build and only invokes Rust tools. To generate such a log independently, use the endplay build with `--mode cuda` on the matching snapshot. Point `log` to its `build.jsonl`. Select CPU indices on separate physical cores and reserve the sole GPU before collection.

```sh
work=$(mktemp -d)
python3 -BS "$d/link.py" --release-log "$log" --work "$work/build" --check
python3 -BS "$d/execute.py" --work "$work/build" --input "$input" \
  --records "$work/records" --cpu "$cpu" --sensor "$sensor" --fresh
python3 -BS "$d/check.py" --input "$input" --records "$work/records" \
  --fresh --out "$work/tables"
```

Both the launcher and reader check the fresh label. Keep incomplete attempts for inspection and ensure that the worker and sampler have exited before releasing the device.
