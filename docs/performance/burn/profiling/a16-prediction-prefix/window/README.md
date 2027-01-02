# Partial Downloads on the A16

**Downloading only the live scores nearly halved median latency for one row of 1,024 outputs.** Burn's `narrow` reduced the pooled median from 88.02 to 44.12 µs. A request for 65 rows also saved about 43 µs because the last replay had one live row. The smaller heads showed no reliable improvement.

## What Changed

The [reproduction script](../../../../../../crates/bench/compare/cubecl/prediction-prefix/README.md#partial-downloads) starts from the [wide study](../wide/README.md) and reuses its models, requests, order, timing boundaries, and statistical method. This study uses a separate build. Every path uploads only live rows, computes all rows of the frozen graph, and uses the same public Burn transaction to return host scores. The comparison isolates the output path.

- Full downloads every score and discards stale rows before checking the live values.
- Narrow uses `Tensor::narrow` to keep only live rows before the transaction.
- Aligned keeps the shortest prefix for which the removed suffix is a multiple of the device alignment. It falls back to the full matrix when it cannot verify the layout.

All paths skip slicing on a full replay. For a row pitch of `p` bytes and alignment `a`, the smallest removable group has `g = a / gcd(a, p)` rows. Given capacity `n` and live rows `m`, aligned retains `m + (n - m) % g` rows. It uses the actual stride, which can exceed the logical row width.

## Latency and Throughput

The ten Rust checks and board smoke test passed. Each of 12 processes timed six orders of 203 requests for every path and shape. Every result matched all requested scores of the padded reference. The [per-process blocks](../../../../../../crates/bench/measurements/index.md#burn-a16-prediction-prefix) produce [60 paired comparisons](../../../../../../crates/bench/measurements/samples.md) (`paired.csv`). Each cell gives median and P95 ratios. Lower values favor the numerator.

| Model | Rows | Narrow / Full | Aligned / Full | Aligned / Narrow |
| --- | ---: | ---: | ---: | ---: |
| Odd | 1 | 1.005 / 1.015 | 1.006 / 1.022 | 1.001 / 1.001 |
| Odd | 16 | 1.026 / 1.007 | 1.024 / 1.004 | 1.001 / 0.993 |
| Odd | 17 | 1.000 / 0.985 | 1.003 / 1.006 | 1.000 / 1.008 |
| Odd | 18 | 1.009 / 1.008 | 1.005 / 1.004 | 0.997 / 0.997 |
| Wide | 1 | 0.503 / 0.532 | 0.501 / 0.527 | 0.999 / 0.993 |
| Wide | 64 | 1.000 / 1.006 | 1.001 / 1.008 | 1.000 / 0.997 |
| Wide | 65 | 0.820 / 0.827 | 0.820 / 0.825 | 1.000 / 0.996 |
| Board | 1 | 1.002 / 1.000 | 1.002 / 1.002 | 1.000 / 1.001 |
| Board | 16 | 1.001 / 1.002 | 1.000 / 0.999 | 0.998 / 0.997 |
| Board | 17 | 1.001 / 0.997 | 1.001 / 0.998 | 1.000 / 1.001 |

For both partial download paths, the family intervals on the wide model were below 1 for both metrics at 1 and 65 rows. All other intervals included 1. No slowdown passed the Holm test. The 16-row odd case still deserves attention. For a single discarded row, narrow increased the median by 2.6% and lost in ten of twelve pairs. The [pooled results](../../../../../../crates/bench/measurements/samples.md) (`pooled.csv`) put one-row throughput on the wide model at 11,361 live rows per second for full and 22,664 for narrow.

[Clock samples](../../../../../../crates/bench/measurements/index.md#burn-a16-prediction-prefix) showed 1,755 MHz in all 2,160 blocks. Two gaps exceeded 10 ms. Process 5 had a 16.828 ms gap for full at 65 wide rows. Process 11 had a 17.095 ms gap for narrow at one wide row. The main results retain both. Omitting each affected process from its case moved every ratio by less than 0.0024.

## Transfer Evidence

The nine [Nsight traces](../../../../../../crates/bench/measurements/samples.md) (`traces.csv`) contain 273 replays on one stream per run. Each replay had exactly one upload, the original graph kernels, and one download. None needed a separate slice kernel. Each byte count covers a complete trace. The last two columns give the mean download duration on partial replays alone, from `tail_dtoh_ns` divided by `tail_replays`.

| Panel | Row Pitch in Bytes | Full Download Bytes | Narrow Download Bytes | Full in Microseconds | Narrow in Microseconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Odd | 1,024 | 307,020 | 187,824 | 1.83 | 1.39 |
| Wide | 4,096 | 7,340,032 | 3,727,360 | 40.24 | 1.30 |
| Board | 512 | 120,064 | 63,784 | 1.28 | 1.48 |

On the wide model every partial replay needed one row. The physical download fell from 262,144 to 4,096 bytes per partial replay. Saving about 39 µs on that copy accounts for much of the observed 44 µs drop in host latency. The [queue evidence](../../../../../../crates/bench/measurements/samples.md) (`queue.csv`) includes one separate wait before graph launch per wide and board trace. The read statistics keep one wait per download. The latency runs used separate processes with profiling disabled.

All observed row pitches were multiples of the 512-byte alignment. The aligned and narrow paths therefore kept exactly the same rows. The arithmetic test also covers other pitches and alignments, but their GPU cost remains unmeasured. These results support testing the public view for large unused outputs. They provide no reason to specialize by model name or maintain a second read implementation for the layouts observed here.
