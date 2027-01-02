# Backing Up a Packet

The [backup algorithm](../design/details/routing.md#backup) recomputes the sum of the visited children in a fixed order. Repeating that scan for every result in a packet costs up to $O(rw)$ at a root with $w$ touched edges and $r$ results. If the root has no incoming edge and the search has no proof bounds, all paths can update their counts before a single scan. The root then costs $O(r+w)$. Descendants still receive each update in order.

These CPU measurements use synthetic workloads to separate the root scan from evaluator cost. A wide root with one visit for each move is particularly sensitive to this change. A deeper search with few root moves can spend most of its time elsewhere.

## Immediate Results

The [packet probe](../../src/search/_backup/_packet_tests.rs) prepares a graph, resets its statistics, and assigns one visit to each root edge. Each sample times a reset and one step. No evaluator runs during the measurement.

- A terminal child finishes the visit immediately.
- A chance root assigns uniform probabilities to terminal outcomes.
- A cached child contributes the value of its earlier evaluation.
- In the shared case, four distinct moves lead to each cached child.

The earlier version refreshed the root for each queued result and searched a vector for visits already absorbed by an edge. The combined version also switches to a hash table after 16 distinct edges need this accounting. Both versions produced the same visit counts, node counts, and root value bits in every sample.

We compiled both with Rust 1.100.1 in release mode and pinned the runs to one CPU. After a warm-up for each build, eight pairs alternated which build ran first. The table reports median microseconds per reset and step. The column headings give the packet width. Each cell shows the earlier and combined times.

| Case | 16 | 128 | 1024 | 4096 |
| --- | ---: | ---: | ---: | ---: |
| Terminal | 2.81 → 2.19 | 43.7 → 13.6 | 1924 → 111 | 29903 → 492 |
| Chance root | 3.12 → 1.51 | 122.6 → 12.1 | 7496 → 103 | 117581 → 439 |
| Cached | 2.30 → 1.91 | 49.3 → 16.9 | 2290 → 144 | 35734 → 656 |
| Shared | 2.79 → 1.91 | 84.1 → 17.3 | 4295 → 142 | 69033 → 579 |

These measurements isolate the first change to immediate results, before adding grouped delivery to the drivers. The chance row gains the most because a full refresh constructs the list of valued outcomes and renormalizes its probability mass.

## Evaluator Replies

The [reply probe](../../src/search/_backup/_packet_tests/_batch_tests.rs) opens one request for each child of an unshared decision root. Every reply lists one move. Each repetition copies that pending search before starting the timer. It then delivers the same rows in reverse request order, either in a loop of `resolve` calls or in one `resolve_batch` call. Both paths check the visit count and the final root value after timing.

Median times in microseconds on one pinned CPU, Rust 1.100.1, after a warm-up for each method and eight pairs alternating the order.

| Replies | Individual | Batch |
| ---: | ---: | ---: |
| 2 | 0.183 | 0.191 |
| 16 | 1.219 | 0.871 |
| 128 | 26.225 | 5.603 |
| 1024 | 1308.229 | 43.909 |
| 4096 | 20898.060 | 177.107 |

A batch validates every row and checks token uniqueness before it changes the tree. That overhead can outweigh the saved scan with just two rows. A bit per path slot handles dense batches. A sparse subset of a large search uses a hash table for high slots to keep temporary space proportional to the number of replies. [Batch errors](../design/runtime.md#batch-replies) leave all the rows open, independent of width.

## Complete Searches

The [integration probe](../../crates/bench/runner/tests/packets.rs) times the public `lockstep` driver on 80 fresh trees with seeds 0 through 79, 1024 visits each, and uniform priors. It computes a fingerprint of the node counts, values, move statistics, training targets, and principal variations after timing. Both builds returned identical fingerprints for each workload and packet size. Compare fingerprints only within a compiler version.

The table gives median milliseconds per 81,920 visits for the same paired protocol. The earlier version refreshed the root separately after each result. The later version combined eligible immediate results and evaluator replies. Both builds use the library as a dependency, without its internal test switches.

| Game | 1 | 8 | 32 |
| --- | ---: | ---: | ---: |
| Othello | 144.24 → 137.65 | 76.70 → 73.66 | 63.07 → 61.41 |
| Dice | 50.43 → 52.63 | 39.95 → 38.36 | 31.04 → 30.96 |
| Rewards and chance | 312.80 → 312.17 | 219.43 → 226.95 | 179.18 → 191.37 |

The Othello root has just four moves. Dice uses chance nodes and the last game also enables proof bounds, which require a separate refresh after each reply. End-to-end differences were much smaller than in the isolated probes and several reversed in repeat runs. A library test build with extra routing switches measured 66.46 → 72.30 ms for Othello at 32 in a separate run. Use the integration probe when assessing an application build.

## Skip Repeated Selection in a One-Step Model

A model with a horizon of one transition has a fixed return for each evaluated action. During sequential halving, the next complete rounds visit all survivors equally. After each survivor has a fresh visit, `ModelSearch::serial_packet` gives the number of visits that can finish before the next score comparison matters. Recompute it after each step or reply. The [quota calculation](../../src/search/_root/_quota.rs) stops at the current phase limit. Partial rounds and admission decisions still use the live scores.

The model planner uses this hint for serial schedules. It keeps one visit per step during inference, with pending replies, at greater depth, or with early stopping. The general driver retains its pause points. Use one visit per step to observe every intermediate score.

The [probe](../../src/search/model/_tests/_rounds.rs) compares the complete request sequences, visits, and final results. It times search after initialization with a small synthetic model on one [HW1](../../crates/bench/measurements/hardware.md) core. Discard one warm pair, then alternate order for 48 pairs. Times are microseconds. The packet count includes the first model requests.

| Actions | Visits | Packets | Serial Median | Grouped Median | Serial P95 | Grouped P95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 64 | 12 | 17.38 | 8.52 | 18.36 | 9.36 |
| 16 | 256 | 23 | 84.00 | 23.14 | 97.44 | 24.28 |
| 16 | 2,048 | 23 | 590.80 | 23.28 | 609.52 | 25.40 |
| 32 | 8,191 | 24 | 2,335.93 | 26.18 | 2,362.65 | 27.92 |

The number of model evaluations stays fixed. If inference dominates, the time saved on cached visits can be a small fraction of total runtime.

```sh
cargo test --release --lib -- time_fixed_rounds --ignored --nocapture --test-threads=1
```

## Caching the Mean

The [node](../../src/search/_store.rs) stores the mean after each refresh. This allows [backup](../../src/search/_backup/_mean.rs) to represent a finite estimate even when the visit sum would overflow. To isolate the division cost on ordinary inputs, a control build of the same code stored the total before division and applied the reciprocal of the count on every read. Both builds used the same summation order, Rust 1.100.1, release mode, and one pinned CPU. After one warm-up pair, ten pairs alternated the order of the two builds. Every fingerprint matched its control.

The entries are median paired speed ratios, time dividing on read over time dividing on refresh. Values above one favor caching.

| Game | 1 | 8 | 32 |
| --- | ---: | ---: | ---: |
| Othello | 0.989 | 0.951 | 1.037 |
| Dice | 1.006 | 0.977 | 1.025 |
| Rewards and chance | 0.983 | 1.088 | 1.053 |

Caching won all ten pairs in the rewards and chance workload at eight. It won three of ten in Othello at eight. The primary benefit is representing the estimate across a wider range of utilities. The timings depend on the number of reads between refreshes.

## Reproduce

Run each probe with a release build and a single test thread. For comparable samples, keep the CPU, compiler, and flags fixed. The first command measures the implementation in the checkout. The second compares individual and batch calls on the same build. The last includes routing and evaluation.

```sh
cargo test --release --lib -- --ignored --nocapture --test-threads=1 cost_of_immediate_packets
cargo test --release --lib -- --ignored --nocapture --test-threads=1 cost_of_reply_batches
cargo test --release -p arbolearn-bench --test packets -- --ignored --nocapture --test-threads=1 cost_of_lockstep_packets
```
