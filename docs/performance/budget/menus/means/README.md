# When Rounding Changes the Next Search Allocation

The incremental mean in build 53 disagreed with the correctly rounded mean in **31,873 of 146,160 slots**. Builds 57 and 70 matched every slot. In sequential halving, 2,112 of the 24,395 places awarded by build 53 went to proposals **strictly below** the correct cutoff. All 2,112 came from synthetic cancellation cases. These measurements cover allocation and mean estimation. They do not establish an improvement in game scores or training.

The median paired latency rose **16.6%** from 53 to 70 across 75 CPU workloads. The [complete table](../../../../../crates/bench/measurements/samples.md) (`summary.csv`) reports each workload, including cases where extra work bought no change in the final answer. [Raw measurements](../../../../../crates/bench/measurements/index.md#budget-menu-means) retain every process and timed block.

The [streaming branch comparison](streams/README.md) measures a separate use of the same exact totals. It covers counted returns and merging worker results, including long streams where the compact representation costs more.

## How Order Affects a Decision

Take eight unit returns followed by eight zeros. The incremental update `mean += (x - mean) / count` gives 0.5. Reverse those returns and it gives the next representable number below 0.5. With two proposals, the first pass now favors one proposal over its equally good alternative. In two of three roots the selected survivor differed from the seeded tie break. After halving, the two slots had different visit counts. An equal-count comparison at the end missed both changes.

The [independent replay](oracle.py) reconstructs the return tapes, initial tie permutation, and retained sets. It compares the incremental fold with exact rational sums of the input binary floats followed by one rounding of the mean. The replay matches every recorded count, maximum error and 64-bit output digest. For each root, `changed_survivors` counts proposals kept only by the incremental ranking. Of 2,117 replacements, five involved a tie at the correct cutoff and the rest fell strictly below it (`below_cut`).

| Halving Case | Slots × Rounds × Roots | Changed Survivors | Below Cutoff |
| --- | --- | ---: | ---: |
| Binary | 2 × 16 × 3 | 2 | 0 |
| Signed | 127 × 5 × 2 | 1 | 0 |
| Range | 2 × 16 × 3 | 2 | 0 |
| Range | 33 × 16 × 8 | 64 | 64 |
| Range | 8,192 × 4 × 1 | 2,048 | 2,048 |

Adjacent slots receive the same multiset in reverse order. An order flip means unequal final means for a pair with equal visit counts. It need not change the winning action. The denominator can change because halving allocates another pass to survivors. Each workload contributes its deterministic checks once, regardless of the timing repetitions. The maximum absolute error in build 53 reached 1.261 × 10¹¹⁷ for 33 slots and 16 rounds in the range case. The largest distance in representable steps was 10,958,525,246,257,870,226 across zero. The two signed zeros count as equal.

| Search | Incorrect Means in 53 | Broken Ties in 53 | Broken Ties in 70 |
| --- | ---: | ---: | ---: |
| Tree | 8,671 / 48,720 | 6,604 / 24,325 | 0 / 24,325 |
| Halving | 14,531 / 48,720 | 3,554 / 19,787 | 0 / 24,011 |
| Sweep | 8,671 / 48,720 | 6,604 / 24,325 | 0 / 24,325 |
| All | 31,873 / 146,160 | 16,762 / 68,437 | 0 / 72,661 |

## Time and Memory

Each ratio compares 70 with 53. Lower latency and higher throughput are better. Each group reports the median of its workload results with equal weight per workload. The final column gives the change in median process peak memory. The search rows and the return rows are two views of the same panel.

| Group | Cells | Paired Latency | P95 Latency | Visits per Second | Peak Change (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 75 | 1.1660 | 1.1652 | 0.8554 | +4 |
| Tree | 25 | 1.1442 | 1.1410 | 0.8740 | +4 |
| Halving | 25 | 1.1400 | 1.1311 | 0.8753 | 0 |
| Sweep | 25 | 1.5274 | 1.5652 | 0.6543 | +4 |
| Fixed | 15 | 1.0221 | 1.0219 | 0.9755 | 0 |
| Binary | 15 | 1.1533 | 1.1467 | 0.8663 | 0 |
| Signed | 15 | 1.1830 | 1.1663 | 0.8447 | +4 |
| Range | 15 | 1.8063 | 1.7860 | 0.5547 | +28 |
| Near | 15 | 1.1660 | 1.1681 | 0.8554 | +4 |

Build 70 was faster in 8 cells at the paired median and 9 at P95. Two cases show why the group medians alone give an incomplete picture.

- **Largest slowdown.** The range sweep with 127 slots, five rounds, and two roots took 18.30 → 84.07 µs per batch. Paired latency rose to 4.582× and P95 went from 18.85 to 85.57 µs. Throughput fell from 69.39 to 15.11 million visits/s. Both builds returned all final means correctly here. Intermediate cancellation still requires extra precision in the exact accumulator.
- **Largest memory peak.** Halving on 8,192 range slots took 2.96 → 6.84 ms. Median process peaks rose from 2,856 to 7,712 KiB and the highest individual peak from 4,424 to 8,412 KiB. The incremental baseline got every final mean wrong in this cell. Once the two inline words cannot represent a sum, the exact path can allocate a 560-byte accumulator for that slot.

Build 57 already used compact exact totals. The paired latency ratio of 70 to 57 was 0.9995 across all cells and 0.9832 on sweeps. An earlier pilot with a small intermediate buffer (60) helped some cancellation workloads but added cost elsewhere. The sweep change from 62 reuses the selected slot and publishes each mean on its last visit when no elimination is pending. The panel compares complete builds. It cannot attribute small differences to a single change.

## Recompute the Panel

From this directory, run the following commands with Python 3.10 or newer. They use only the standard library.

```sh
python3 -B check.py
python3 -B -m unittest -v test_means.py
```

The [checker](check.py) validates all 2,025 process rows, their launch order, the numerical replay and a pinned checksum of the compact archive. It checks the summary byte for byte. To rebuild the summary use `python3 -B check.py --write`. A positional argument accepts the original long CSV with one row per block. The archive packs six timings per process as `ns0` through `ns5`. The original file had 12,150 data rows and SHA-256 `d05c5cab89f0c8236bf955a7c090f5fdb9dfb26b3622eb79ed34649d55302c30`.

The [Rust probe](../../../../../crates/bench/examples/sampled_means.rs) runs a complete depth-one search with terminal rewards. Each slot gets the requested number of samples. Halving gives the best half, rounded up, one additional pass over their tapes. Tree and sweep both use the full fixed menu. The generator uses seed `0x524f4f54` and up to 16 distinct pairs of tapes, repeated across wide menus. Root seeds start at 71,000. The five cases cover constants, binary rewards, signed continuous rewards, large opposing powers of two interleaved with smaller rewards, and a constant with a final perturbation of 10⁻¹².

The AArch64 CPU run used Rust 1.100.1. This example reproduces one invocation from the project root with a current build.

```sh
cargo build --locked --offline --release -p arbolearn-bench --example sampled_means
nice -n 12 taskset -c 0 target/release/examples/sampled_means sweep range 127 5 24 2 6
```

For each of nine rounds, Python's `random.Random(121773)` shuffles the existing list of cells, then shuffles the current build order for each cell. The checker reproduces that sequence. Each process verifies results before and after timing. It discards three warmup blocks and times six blocks including output disposal. `repeats` is the larger of one and the integer quotient of 31,000 for sweeps or 14,000 otherwise by `slots × rounds × roots`.

- Divide each block duration by its repeat count. The reported median is the median of nine process medians. Paired latency takes the median of the nine within-round ratios. `faster_rounds` counts strictly faster pairs.
- P95 uses the 52nd smallest of 54 block averages per build and cell. Its ratio compares those two quantiles. It measures block averages, so it cannot describe the tail of individual calls.
- Throughput divides visits per batch, including extra halving visits, by median batch time. `mvisits_s` uses millions of visits per second. Linux `VmHWM` covers the entire process, including setup and validation. Both median and maximum peaks are retained. Repeated timings of the same roots provide no additional independent policy samples.

Only the measured binaries have exact identifiers. Incomplete historical source snapshots limit reproduction to checking archived measurements and replaying the numerical workload.

| Build | Executable SHA-256 |
| --- | --- |
| 53 | `f6fb4f2e98ac8b78e0cb5865930ffd340207a4cc5a436aca7273eae13fce2687` |
| 57 | `dc6b5ccc32f3b830e6556f521fac38192b01566ed5af8b596cd714d5556173e7` |
| 70 | `77e1ce680ca4441440dab9635bc8df697c8c6e03789b02c777a10fc408d7e655` |
