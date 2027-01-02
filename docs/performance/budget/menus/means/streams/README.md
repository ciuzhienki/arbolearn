# Exact Branch Means from Streams and Worker Shards

On one AArch64 CPU, reusing the sampled search accumulator reduced median paired latency by **30.6%** across 96 workloads. It was faster in 75 and slower in 21. In a second run, 20 of those slowdowns recurred. Both implementations returned the same rounded means in the [Rust probe](../../../../../../crates/bench/examples/branch_streams.rs) checks. An [independent rational replay](replay.py) also matched every output digest.

Build 70 allocates a 560-byte integer accumulator per player per branch up front. Build 75 keeps a repeated value or a two-word exact sum inline for a scalar. Each coordinate that outgrows this representation gets its own integer accumulator. Merging workers combines their totals before division. Both builds round each mean only when read.

## Where the Compact Representation Helps

Each row gives medians across equally weighted cells of the first run. Ratios compare 75 with 70. The last column gives the change in median process peak memory. Update, read and input categories describe different groupings of the same 96 cells.

| Group | Faster / Cells | Paired Latency | P95 Latency | Visits per Second | Peak Change (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 75 / 96 | 0.6938 | 0.6775 | 1.4410 | −2 |
| Single return | 21 / 32 | 0.7054 | 0.7018 | 1.4164 | −4 |
| Counted return | 22 / 32 | 0.6859 | 0.6587 | 1.4539 | 0 |
| Merge four returns | 32 / 32 | 0.5857 | 0.6103 | 1.8466 | −1 |
| Read once | 31 / 48 | 0.7951 | 0.7707 | 1.2576 | −4 |
| Read every update | 44 / 48 | 0.4449 | 0.4512 | 2.8184 | −1 |
| Constant | 24 / 24 | 0.1286 | 0.1370 | 7.8073 | −74 |
| Random signed | 22 / 24 | 0.2154 | 0.2277 | 4.6704 | −74 |
| Wide range | 14 / 24 | 0.9224 | 0.9406 | 1.0811 | 0 |
| Extreme | 15 / 24 | 0.8281 | 0.8238 | 1.2057 | 0 |

The [full table](../../../../../../crates/bench/measurements/samples.md) (`summary.csv`) preserves all regressions. Three examples illustrate how much the result depends on the workload.

- For 8,192 constant streams with four counted updates and a read after each, median batch time fell from 5.735 to 0.381 ms. Median peak memory fell from 7,806 to 2,184 KiB.
- For 17 signed streams with 127 counted updates and one final read, median time rose from 25.23 to 34.96 µs. Paired latency rose **39.0%** and **38.3%** in the two runs, losing all six pairs each time. Reading every update instead gave 344.57 → 61.97 µs in the first run. Faster reads can outweigh the extra work of maintaining compact totals. These end-to-end timings cannot isolate the cost of each instruction.
- Extreme values force promotion. With 17 streams, 127 counted updates and a final read, latency rose 21.8% and block P95 rose 70.5%. With 8,192 streams and four updates under the same settings, the median peak rose from 7,374 to 8,544 KiB. Process peaks include validation, allocator behavior, and other memory outside the accumulators.

## Rejected Follow-Up

The second run repeated 70 and 75 alongside candidate 79. The 75/70 latency ratio was 0.6959, with 76 faster cells. Candidate 79 routed promoted streams directly to integer updates, encouraged inlining of compact merges, separated promotion and used one fused residual for repeated values. Its paired latency relative to 75 was **1.0023** with 38 faster cells, 57 slower, and one tie. It helped the 17 × 127 extreme single-return workload with one final read (0.9070) but cost 25.8% for 257 constant streams with seven counted updates and one final read. The worst signed regression remained (1.0066 relative to 75). We kept 75. The archive includes the measurements for 79 only.

## Recompute or Rerun

From the parent `means/` directory use Python 3.10 or later with its standard library.

```sh
python3 -B streams/check.py
python3 -B -m streams.replay
```

The [checker](check.py) validates launch order, visit and snapshot counts, output agreement, and every row of the summary. It expands the [archive](../../../../../../crates/bench/measurements/index.md#budget-menu-means) of 2,880 processes back into both original CSVs and checks their SHA-256 hashes. Each process retains all five timed blocks in nanoseconds, in order. Run with `--write` to regenerate the summary. Replay uses exact fractions of the binary inputs, rounding once per snapshot. The Rust probe also checks selected prefixes against `Branch::from_returns` outside timing.

To compare source versions, use two disposable copies of the project. In the baseline copy only, apply the [integer baseline patch](../../../../../../crates/bench/compare/sampled/branch-integer.patch) with `patch --batch --fuzz=0 -p1 < crates/bench/compare/sampled/branch-integer.patch`. The patch restores the three files that changed in build 75. In each project root build the probe and reproduce the largest slowdown with these commands.

```sh
cargo build --locked --offline --release -p arbolearn-bench --example branch_streams
taskset -c 0 nice -n 12 target/release/examples/branch_streams counted final signed 17 127 2 5
```

- Each archive row gives the arguments in the order `mode read case streams updates repeats`, followed by a fixed block count of five. Each panel starts with Python's `random.Random(221275)`. For each of six rounds, shuffle the current list of cells, then shuffle the current build order for each cell. The checker specifies both initial lists. Run one process at a time.
- A batch constructs, updates, reads, and drops all streams. A merge includes constructing and dropping a four-return shard. The seed is `0x5354524d`. Only 16 distinct streams and up to 64 updates are generated, then cycled. Counted updates repeat the same return one to seven times, restarting the count pattern at the tape boundary.
- Discard three warmup blocks. Each timed block repeats the batch `max(1, 5000 // (streams * updates))` times. Divide by repeats for per-batch time. Take each process median, then the median of six paired ratios for latency. Throughput divides visits per batch by each build's median of process medians. P95 uses the 29th smallest of 30 block averages per build and cell. This estimates the tail of block averages. Linux `VmHWM` covers the entire process.

The timings cover scalar CPU streams on one host. The synthetic repetitions provide no independent policy or training observations.
