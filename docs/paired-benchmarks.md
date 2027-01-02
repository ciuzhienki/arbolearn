# Paired CPU Benchmarks

Run `mise run test:study` on synthetic inputs with Python 3.11 or newer. For the published results, [import the Othello attachment](../crates/bench/measurements/README.md#import-and-use-records-offline). It contains [five observation files and the full report](../crates/bench/measurements/index.md#othello). The report, `study.json`, includes individual rounds and wide-root measurements.

`mise run review:study` recomputes the report and checks both tables below. To check the report or the file digests separately, use the last two commands. Each command restores the files in a temporary directory.

```sh
mise run review:study
python3 -BS scripts/measurements.py run --group othello -- python3 -BS bench/compare/python/report.py --check
python3 -BS scripts/measurements.py run --group othello -- python3 -BS bench/compare/python/public_copy.py
```

The [manifest](../crates/bench/measurements/samples.md) (`../bench/compare/data/build.json`) identifies the compiler and dependencies and gives digests for the source, the lock file, and a second solver run. Uncommitted edits mean the base commit alone cannot identify the build. Each host file gives the executable digests. The manifest's `observations_sha256` field identifies the **public copies**.

## Check the Public Copies

The [provenance record](../crates/bench/measurements/samples.md) (`../bench/compare/data/provenance.json`) lists separate SHA-256 digests for nine original files and nine public files. The [copy script](../crates/bench/compare/python/public_copy.py) checks all nine public digests, including the historical comparison. The [comparison runner](../scripts/bench/compare) keeps new runs separate under `archives/lab/othello/`.

Each run saves inputs, records, a summary, and `build.txt` with binary and lock file digests. In each record, `dirty` describes library edits and the `+dirty` suffix on `harness` indicates benchmark edits. Digests cannot reconstruct local edits. Use a clean checkout for published results.

The copies keep every duration, seed, decision, and score, plus CPU families and numeric kernel versions. They omit clock times, CPU affinity lists, resource limits, and cumulative counters. The script reports pressure changes between the first and last readings and regenerates the report. The audit and [HW6](../crates/bench/measurements/hardware.md) files match the originals byte for byte.

With access to the private originals, use a new output directory to check both sets of digests and reproduce the conversion. The public files alone cannot verify the omitted metadata.

```sh
python3 -BS crates/bench/compare/python/public_copy.py --original private-data --output public-data
python3 -BS crates/bench/compare/python/report.py --check --dir public-data
```

## Complete Games

On December 19, 2026, three workers played 1,536 timed games on each of two shared hosts. The [ARM64 observations](../crates/bench/measurements/index.md#othello) show no increase in throttled periods, time under throttling, memory high events, or out-of-memory kills. The [x86-64 observations](../crates/bench/measurements/index.md#othello) show `null` for pressure because these counters were unavailable. Neither measurement reserves physical cores.

The [runner](../crates/bench/compare/python/trials.py) uses two cycles of a balanced Latin square. Eight configurations each appear twice in every slot and each ordered pair of configurations occurs twice in adjacent slots within a round. No timings were discarded. Each of the 16 rounds starts with 12 random four-ply openings shared across the configurations. The first seed is 20261219, increasing by 10000 per round. Search seeds use this base plus the game index. Repeated openings are possible.

Each configuration runs in a fresh process with one extra warmup game. The clock then covers worker startup, all 12 games, and joining the workers. Opening generation and final aggregation are outside it. A forced move bypasses search. The cap is 800 visits per decision and each evaluation uses one random rollout. The [adapters](../crates/bench/compare/src/adapters.rs) share a bitboard engine. Arbolearn and `zxqfl` sample directly from legal-move masks. [The `mctrust` adapter](../crates/bench/compare/src/adapters/mctrust.rs) uses the library's own uniform rollout, which allocates a move vector at each step. The timing includes this cost. Its contribution to the difference in rates is unknown. Move selection and paths through the games can differ. Counted decisions and p50 and p95 search latencies help interpret the end-to-end throughput.

| Configuration | ARM Games per Second | X86 Games per Second | ARM Paired Ratio | X86 Paired Ratio |
| --- | ---: | ---: | ---: | ---: |
| Halving and tracking | 18.98 | 10.96 | 0.826 | 0.804 |
| PUCT | 21.38 | 12.68 | 0.938 | 0.927 |
| UCT | 22.68 | 13.25 | 0.992 | 0.971 |
| `zxqfl` 0.3.0 | 22.96 | 13.61 | 1.000 | 1.000 |
| `mctrust` 0.4.3 | 16.42 | 10.60 | 0.715 | 0.781 |
| Halving with reuse | 25.12 | 14.62 | 1.327 | 1.339 |
| PUCT with reuse | 43.89 | 26.43 | 2.075 | 2.092 |
| UCT with reuse | 27.60 | 16.19 | 1.218 | 1.222 |

Fresh searches use `zxqfl` as the reference. Each reuse row uses its own fresh rule. Divide the rates within each round, then take the median of the ratios. With reuse both players share a graph and inherited visits count toward the cap. This can reduce new evaluations and change moves. We did not grade strength with reuse. The two columns of absolute speed describe these hosts under their respective loads. Compare ratios within a host.

The fourth and thirteenth sorted UCT ratios were 0.983 and 1.010 on ARM, 0.949 and 0.987 on x86. The ARM result supports near parity for this workload. For independent, identically distributed continuous observations, these ranks cover the population median with probability `1 - 2 × (1 + 16 + 120 + 560) / 65536`, about 97.9%. Load drift and consecutive blocks can violate the [assumptions](https://www.stat.umn.edu/geyer/5601/examp/sign.html). The [archived report](../crates/bench/measurements/index.md#othello) includes the spread for each configuration. One session per host cannot establish a stable hardware ranking.

## Endgames

The [1,600 histories and decisions](../crates/bench/measurements/index.md#othello) come from fresh random play down to 11 empty squares with generation seed 20261219. The [solver](../crates/bench/compare/src/positions.rs) retains positions with at least two distinct win, draw, or loss values. All equally good best moves count. This selects positions where the move matters and changes the difficulty relative to the older 14-empty table. The 64, 256 and 1,024 visit runs share these positions. Treat the position as the paired unit.

ARM64 and x86-64 independently produced identical histories, values and 24,000 choices across five Rust configurations. The [OpenSpiel adapter](../crates/bench/compare/python/openspiel_bench.py) uses C++ `MCTSBot` with UCT, one rollout, and solving enabled. On x86 it replayed every move, checked the root legal action sets and made 4,800 additional choices. Starting at position zero, an [independent minimax implementation](../crates/bench/compare/python/check_oracle.py) used OpenSpiel transitions and terminal returns on every 25th position. All [481 action values](../crates/bench/measurements/index.md#othello) in that sample matched. The other positions share one solver implementation.

The table counts how often each rule chose an optimal move across the 1,600 positions.

| Configuration | 64 Visits | 256 Visits | 1,024 Visits |
| --- | ---: | ---: | ---: |
| Halving and tracking | 1,171 | 1,318 | 1,364 |
| PUCT | 1,170 | 1,324 | 1,432 |
| UCT | 1,191 | 1,344 | 1,403 |
| `zxqfl` 0.3.0 | 1,210 | 1,355 | 1,430 |
| `mctrust` 0.4.3 | 1,195 | 1,362 | 1,423 |
| OpenSpiel | 1,209 | 1,343 | 1,408 |

At 1,024 visits PUCT alone was correct on 84 positions and OpenSpiel alone on 60, a 1.5 percentage point advantage for PUCT. The [Wilson intervals](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/propconf.htm) describe individual rates. They do not quantify the paired difference. With several rules and budgets, one seed per position, and unequal time per visit, these data cannot establish superiority at equal wall time.

We added exploratory two-sided [exact McNemar tests](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html) after seeing the results. For each rule and budget, under equal marginal success probabilities and independent positions, the number of one-sided successes conditional on the total disagreements has a binomial distribution with probability one half. We double the smaller inclusive tail and cap at one. [Holm adjustment](https://stat.ethz.ch/R-manual/R-devel/library/stats/help/p.adjust.html) covers all 15 comparisons with OpenSpiel. PUCT at 1,024 visits has raw p = 0.0549 and adjusted p = 0.7137. Only the deficit of the default halving configuration at 1,024 visits falls below 0.05 after adjustment, with 1,364 versus 1,408 hits, a difference of −2.75 percentage points and adjusted p = 0.0360. These are exploratory findings on one position distribution.

## Other Workloads

The [wide-root diagnostic](../crates/bench/compare/examples/wide.rs) logs action generation calls and peak extra live heap at one zero-payoff root. At width 65,536 and 64 visits on ARM, the sampled engine requested 6,764 bytes and generated 64 moves. Progressive widening requested 1,220 bytes and generated eight. The graph requested 1,390,840 bytes and enumerated the root twice, including the evaluation. Each result describes this action representation and allocator accounting. Unseen actions could contain the only winning move.

The [strategy file](../crates/bench/measurements/index.md#othello) stores every seed's score for Kuhn poker, two matrix games and Goofspiel, plus a separate structural inspection of OpenSpiel Nim. See [the policy definitions](design/sampled.md#policy-quality-across-seeds). The 95% margins use 1.96 standard errors across seeds on each fixed game. See [earlier HW6 aggregates](../crates/bench/measurements/samples.md) (`../bench/compare/data/l4.json`) from [the neural experiment](performance.md#neural-search-on-hw6). No new GPU measurement enters the CPU trials.

## Reproduce the Study

Use the same checkout for both builds. The benchmark crate has its own dependency resolution. Keep the same lock file across both builds and compare the package list against the manifest. The original environment used Rust 1.100.1, cargo-zigbuild 0.24.0 and Zig 0.16.0. Install the Rust ARM64 target and prepare Python 3.12 with OpenSpiel 2.0.2 and NumPy 2.5.5 for the local stage.

```sh
cargo build --locked --release --manifest-path crates/bench/compare/Cargo.toml --bin arbolearn-compare --example wide --example sampled
cargo zigbuild --locked --release --manifest-path crates/bench/compare/Cargo.toml --target aarch64-unknown-linux-gnu.2.31 --bin arbolearn-compare --example wide
```

In a private directory on a trusted ARM64 Linux host, place the release binaries `arbolearn-compare` and `examples/wide` from `crates/bench/compare/target/aarch64-unknown-linux-gnu/release` beside [trials.py](../crates/bench/compare/python/trials.py) and [reproduce.py](../crates/bench/compare/python/reproduce.py). The ARM stage needs only Python 3.11 or newer and the two binaries.

```sh
python3 reproduce.py arm64 arm-results
```

Transfer the two JSON files in `arm-results` back to the x86-64 machine. Run from the repository root with the prepared Python interpreter. Output goes to a new directory. Both hosts should use the current runner. New trials collect the public format directly. The optional `--arm-model` and `--x86-model` labels appear verbatim in the report. Use only public CPU models.

```sh
python3 crates/bench/compare/python/reproduce.py local results --arm-data arm-results
python3 crates/bench/compare/python/report.py --dir results --check
```

The [snapshot check](../crates/bench/compare/python/snapshot.py) requires the two Rust panels to agree byte for byte after dropping the extra OpenSpiel observations and x86 metadata. The build check records SHA-256 digests of the local executables. Check these against the binaries used for each run, including the copy transferred to the second host. Investigate differences before publishing. The [report generator](../crates/bench/compare/python/report.py) keeps all rounds and validates configuration order, seeds, paired actions, audit labels, and timings. New timings and some OpenSpiel policy samples can vary across runs.
