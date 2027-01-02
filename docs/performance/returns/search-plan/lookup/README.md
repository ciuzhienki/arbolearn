# How Much Does a Conditional Return Lookup Cost?

The [sparse lookup](../../../../../src/rl/returns/_adaptive.rs) took less time than the full scan at the paired median in all 12 cases. **Skipping the suffix sum helped most when many depths had no stopping mass.** For uniformly weighted horizons up to 128 and queries from 1 to 128, the shortcut cut median paired lookup time by 68.0% compared with always summing the suffix. For horizons up to two it added 7.5%.

This single-process comparison measures lookup and accumulation on synthetic inputs. Search generates its own depth distribution and also pays for model calls, allocation and backups. The timings cannot establish a change in search throughput or policy quality.

## Compare the Four Calls

- O scans all nominal horizons in increasing order. C repeats the same function to measure timing variation.
- S returns zero at or beyond the limit. Below it, the next slot after `floor(log2(depth))` starts the suffix, even for an irregular last horizon. S sums that suffix in the original order.
- N adds the shortcut. Without positive mass at the queried depth, continuation is one if any later mass is positive and zero otherwise. Search from the end. A positive last weight needs one check. Trailing zeros can still require scanning the whole suffix.

Each row covers 24 blocks of four calls to the timing loop. O gives the median nanoseconds per lookup. The ratio columns give medians of within-block time ratios. Lower is faster for the numerator. Wins count blocks with N strictly faster than O. The last column gives the largest single ratio. N lost twice on shallow queries and once on inactive tails.

| Case | O ns | C/O | S/O | N/O | N/S | Wins | Largest N/O |
|---|---:|---:|---:|---:|---:|---:|---:|
| `one` | 3.53 | 1.003 | 0.497 | 0.498 | 1.001 | 24 | 0.985 |
| `two` | 10.07 | 0.993 | 0.613 | 0.661 | 1.075 | 24 | 0.726 |
| `four` | 15.48 | 0.995 | 0.484 | 0.488 | 1.005 | 24 | 0.586 |
| `seven` | 17.14 | 0.993 | 0.577 | 0.320 | 0.560 | 24 | 0.388 |
| `thirteen` | 18.20 | 0.998 | 0.618 | 0.444 | 0.717 | 24 | 0.996 |
| `shallow` | 24.30 | 1.002 | 0.583 | 0.594 | 1.015 | 22 | 1.074 |
| `mixed` | 21.43 | 1.000 | 0.629 | 0.328 | 0.521 | 24 | 0.521 |
| `interior` | 20.43 | 0.996 | 0.592 | 0.190 | 0.320 | 24 | 0.552 |
| `inactive` | 22.49 | 1.002 | 0.665 | 0.672 | 1.010 | 23 | 1.641 |
| `terminal` | 20.60 | 1.015 | 0.585 | 0.177 | 0.300 | 24 | 0.497 |
| `huge` | 126.55 | 0.989 | 0.458 | 0.072 | 0.156 | 24 | 0.102 |
| `huge_inactive` | 128.28 | 0.995 | 0.515 | 0.545 | 1.062 | 24 | 0.824 |

Horizon candidates double from one and include the exact limit. Positive candidates share mass equally in these cases. Each query range starts at one.

- The first five cases use the named limit as the query ceiling. All candidates are positive except in `seven`, where only the endpoints carry mass.
- The next five use limit 128. Both `shallow` and `interior` have all candidates active and query through 4 and 128 respectively. The `mixed` case has mass at 1, 8 and 64 and queries through 16. The `inactive` case has positive mass and queries through 8. Only horizon 128 has mass in `terminal`, with queries through 128.
- The last two repeat `interior` and `inactive` with the nominal limit raised to `usize::MAX`. The large inactive tail illustrates the cost of searching through zeros.

## Check the Recorded Run

One thread on [HW4](../../../../../crates/bench/measurements/hardware.md) used Rust 1.100.1 with optimization level 3, CPU affinity 8 and 9, and nice value 13. Each sample reuses the same 4,096 depths for 64 passes. Repeated blocks share one process, inputs and compiler layout. They do not represent independent machines or search episodes.

The [archive](../../../../../crates/bench/measurements/index.md#returns-lookup) packs four elapsed times in execution order into each of 288 rows. The checker restores all 1,152 records, verifies their original SHA-256 digest and compares the table above with recomputed paired medians. Run from the repository root with Python's standard library. The [replay instructions](../../../../../crates/bench/compare/budget/return_plan/lookup/README.md) cover fresh measurements and the separate bitwise check.

```sh
python3 -BS crates/bench/compare/budget/return_plan/lookup/check.py docs/performance/returns/search-plan/lookup
```
