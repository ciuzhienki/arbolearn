# Comparing Unvisited Actions in CPU Search

**Keep the full comparison.** On [HW4](../../../../../crates/bench/measurements/hardware.md), comparing only the first unvisited action with the highest prior made five-action searches with 255 roots and 64 visits **6.9% to 9.4% slower at P50**. Both fresh process groups showed a slowdown under both root policies. The experiment compared native Rust builds only.

The [CPU selector](../../../../../crates/device/src/kernel/tracking.rs) assigns every unvisited edge the same completed Q and zero visits. They share an exponential. Even if two deficits round to the same value, the larger prior wins, then the earlier slot. The [rejected patch](unseen-leader.patch) tracked this slot while filling in Q. It summed every weight in the original order, skipped the other unvisited slots at the final division and comparison, and kept the full scan for rows that restored tiny weights. The shortcut adds work to find the leading prior. The timings measure the net cost of the change.

## Paired Results

A and C ran the same control binary in separate processes. B used the patch. Each cell gives the median paired P50 / P95 ratio across 12 blocks. Lower favors the numerator. Cases with the `root-` prefix used the interior rule at the root. All others used sequential halving with up to 16 candidates. The interior rule was tracking except in the UCT and PUCT controls. Binary inputs also bypassed the changed code.

| Case | Roots × Visits | Actions | B/A | B/C | C/A |
| --- | ---: | ---: | ---: | ---: | ---: |
| `multi` | 255 × 64 | 5 | 1.0861 / 1.0775 | 1.0686 / 1.0507 | 0.9883 / 1.0329 |
| `root-multi` | 255 × 64 | 5 | 1.0880 / 1.0625 | 1.0944 / 1.0774 | 0.9923 / 0.9902 |
| `small` | 255 × 8 | 5 | 1.0014 / 0.9992 | 1.0079 / 0.9805 | 0.9870 / 1.0540 |
| `root-small` | 255 × 8 | 5 | 1.0577 / 1.0573 | 1.0513 / 1.0064 | 1.0151 / 1.0635 |
| `wide` | 131 × 32 | 17 | 0.9890 / 1.0336 | 0.9951 / 1.0052 | 1.0009 / 1.0010 |
| `root-wide` | 131 × 32 | 17 | 1.0041 / 1.0161 | 1.0330 / 1.0293 | 0.9783 / 0.9892 |
| `root-uct` | 255 × 64 | 5 | 0.9986 / 1.0305 | 1.0045 / 1.0170 | 1.0023 / 1.0116 |
| `puct` | 255 × 64 | 5 | 0.9966 / 0.9931 | 0.9991 / 1.0169 | 0.9935 / 0.9636 |
| `single` | 1 × 16 | 2 | 1.0012 / 0.9797 | 1.0159 / 0.9731 | 0.9860 / 1.0016 |
| `forest` | 65 × 32 | 2 | 1.0001 / 1.0036 | 1.0002 / 0.9959 | 1.0016 / 1.0003 |
| `parallel` | 1,024 × 32 | 2 | 1.0058 / 1.0125 | 1.0015 / 1.0084 | 1.0076 / 0.9986 |

On `multi`, B/A at P50 moved from 1.0946 to 1.0585 after restart. On `root-multi`, B was slower than both controls in all 12 blocks at P50. The small apparent win on `wide` changed direction across groups, with B/A at 1.0123 and 0.9847. Tail variation could be much larger. On `small`, C/A at P95 went from 1.4383 to 1.0302. Blocks shared process state within each group. Two groups support screening only.

## Verification and Replay

Run `python3 -BS docs/performance/regression/cpu-search/unvisited/replay.py` from the repository root with Python 3.10 or later. The [replay](replay.py) verifies the SHA-256 digests of the patch and the decompressed [8,316 call durations](../../../../../crates/bench/measurements/index.md#regression-cpu-search), checks run order and output digests, and recomputes [results.csv](../../../../../crates/bench/measurements/samples.md). Add `--csv` to print the table. Groups 0 and 1 report each restart separately. The `all` rows combine their blocks. The columns in nanoseconds give medians of block quantiles for each process.

On 27 December 2026 UTC we compiled the candidate and then the control at the same paths with Rust 1.100.1 on Linux x86-64, edition 2024, optimization level 3, one code generation unit, and no debug information. We enabled `rl` and `search` in the core and `vector-tanh` in the device crate. A Python 3.15.3 driver pinned the workers to logical CPU 8 at nice 12 and ran one at a time. Each group started fresh workers for each case. After an initial call and five warmups, each worker timed 21 calls per block. Each group ran all six orders of A, C, and B. The second group rotated the case order by one. We took the 11th and 20th durations in ascending order in each block and divided each by its paired control before taking the median.

The binary cases used [the scalar model inputs](../../../../../crates/device/bench/affine.py). We used [the random model](../../../../../crates/device/bench/affine_wide.py) with seed 20261227 for the other cases. Five actions used five features. Seventeen actions used eleven features. We built models with `Recurrent::from_affine` before timing `search_columns` with one worker, f64 trees, standardized Q, zero noise, and a depth limit of 24. UCT used 2.0. PUCT used 1.25 and a first-play reduction of 0.2.

Every timed call matched its first result byte for byte across all six columns. We compared those bytes outside the timer across workers and recorded the digest for each case. Separately, 67 kernel tests passed and 604 paired searches over 27,536 roots matched across both tree precisions. The [manifest](../../../../../crates/bench/measurements/samples.md) (`manifest.json`) records workload, source, binary, driver, and output fingerprints. The archive omits the binaries, temporary drivers, and full output arrays. Statistical replay requires only the archived files.
