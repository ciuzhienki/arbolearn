# Othello Performance

Use the [paired regression checks](performance/regression.md) to compare latency, throughput, memory and complete outputs across Rust revisions or against JAX.

Start with the [paired ARM64 and x86-64 trials](paired-benchmarks.md) for the current full-game and endgame results. The earlier [multi-core self-play measurements](#multi-core-self-play) cover 8 and 16 workers. For a batch of independent decisions with a model, see [neural search on HW6](#neural-search-on-hw6). The two workloads use different evaluators, game implementations, and positions. See the separate [information-set and wide-action comparisons](design/sampled.md#short-comparisons) for Kuhn poker, simultaneous play, and Nim. The [paired design checks](design-evidence.md) measure decision quality and evaluation cost across 4,400 solved positions. The [allocation probe](design/sampled.md#isolating-one-wide-decision) counts requested heap bytes for a single decision.

The [residual network study](performance/residual.md) compares Rust and JAX on the same weights and inputs. It also measures how changing the training positions affects the quality of search on held-out endgames. See [the planner comparison](performance/planners.md) for separate measurements of Rust, JAX, and Mctx on finite tables. The [comparison with RLax](performance/returns.md) measures the cost of backing up recorded trajectories on CPU and CUDA.

Compare [host callbacks](performance/recurrent.md) with compiled dynamics and [V-trace](performance/vtrace.md) with RLax from both per-step predictions and search evidence. The measurements separate fresh inputs from data already on a device.

The [continuous control study](performance/budget/continuous.md) compares the widening tree with MCTS.jl and diagnoses losses as the number of candidates grows. The [job scheduler](performance/budget/dispatch.md) measures what the actor learns and accounts for every visited Q when larger trees choose a worse job. The [chance experiment](performance/budget/chance.md) isolates a reversal with exact predictions. The [packet measurements](performance/packets.md) cover many results at one wide root. The [root target study](performance/targets.md) measures repeated policy calculations and off-policy returns after a search.

For move generation, graph keys, and full searches with uniform rollouts, see the [Othello board measurements](performance/othello.md).

See [learning experiments](performance/learning.md) for control and self-play, and [standard benchmarks](performance/standard.md) for reference environments, parallel training, and device search.

## Where Other Libraries Led

The [historical comparison](../crates/bench/measurements/samples.md) (`../bench/compare/data/benchmarks.json`) measures `97f5a51`. At 10,000 visits, tracking with a random playout reached 39,326 visits per second. The `mcts` crate by `zxqfl` reached 143,803 and `mctrust` reached 107,643. With constant evaluation the three rates were 155,395, 497,526 and 484,550. Peak growth per budgeted visit was 330, 479, and 152 bytes respectively. At 1024 visits, tracking found an optimal move on 64.1 % of solved positions, compared with 83.5 % for `zxqfl`, 83.2 % for OpenSpiel and 82.7 % for `mctrust`.

The checkout already used the [standardized transform](open-questions.md#tracking-under-noisy-values) and had added UCT. The paired measurements below start from that later code. The published numbers above describe the historical gaps.

## Follow-up on ARM64 and HW6

The [follow-up measurements](../archives/research/experiments-followup.md) use the working tree. They are separate from the historical comparison. We kept the game, positions and visit budget fixed within each comparison.

### CPU Routing

The [three-worker protocol](paired-benchmarks.md#complete-games) repeated 1,536 timed ARM64 games, 800 visits per decision, before the UCT change below. Fresh searches reached median rates of 18.93 games/s with halving and tracking, 21.26 with PUCT and 22.52 with UCT. The `zxqfl` reference reached 22.97 and `mctrust` 16.26. With reuse the three rates were 24.93, 43.67 and 27.20. Reuse spends inherited visits and can change moves. We did not compare strength with reuse.

The simpler UCT reference spends less work on a decision than a graph with keys, bounds, and policy tracking. To isolate one cost, we changed [single-visit UCT](../src/search/_route/_index.rs). An untouched action has infinite priority. When a shared bound rules out overflow and every touched edge has visits, we can choose the first untouched edge without scoring previous moves. Masks, pending visits, reset slots and distinct bounds still use the existing selection logic. [Halving](../src/search/_root.rs) can also skip scoring when a packet divides into complete rounds at equal counts before the next elimination.

We alternated the two UCT builds in 12 pairs of 18 games per build with three workers. Median throughput rose from 22.48 to 22.83 games/s. The median paired gain was 1.44%, with 11 faster pairs. Counts of decisions, forced moves, and draws matched. At the time of this UCT trial, we also re-solved 1,600 endgames at 11 empties and checked the [published choices](../crates/bench/measurements/index.md#othello) for five rules at 64, 256 and 1,024 visits. All 24,000 choices matched in that trial, including 4,800 from UCT. The [later replay](#live-reports-and-uneven-batches) used a different source revision. The paired speedup measures the UCT change alone.

### Live Reports and Uneven Batches

The [throughput probes](../src/search/_throughput.rs) compare `63ae5fc` with per-edge counts of outstanding root visits, a simpler ranking of completed candidates, a driver that removes finished searches from its active list, and direct routing of single visits including halving roots. These measurements include the [shared survivor ordering](../src/search/_root/_quota.rs) and sparse reads of training targets. Both release builds used the same probes in one four-CPU container with Rust 1.100.1. We pinned the test thread to one logical CPU and alternated which build ran first. We report the medians of eight runs per build.

Each live report calls `played_action()` on a halving root after every fourth request has returned. Counting unfinished visits by scanning the paths for each candidate took time proportional to both the number of candidates and the number of pending paths. Indexing by the touched edge's slot makes each lookup constant time. With the standardized transform, no mask, and no bounds, a candidate with a completed visit can win without computing values for the unvisited actions.

| Candidates | Pending | Before (`ns/report`) | After (`ns/report`) |
| ---: | ---: | ---: | ---: |
| 64 | 48 | 5,421 | 767 |
| 256 | 192 | 73,657 | 3,042 |
| 1,024 | 768 | 1,575,445 | 11,618 |

In each of eight Othello batches, 511 of 512 trees finished after root evaluation and one spent 4,096 visits in packets of one. Median throughput went from 212,657 to 806,027 visits/s. This workload isolates the overhead of repeatedly checking finished trees. Halving at 4,096 actions gained 27% with a report after every visit and 21% without reports. Single-tree PUCT rose from 728,077 to 829,363 visits/s (14%). Wide PUCT with early stopping gained 22%. Othello self-play in packets of one gained 5%. An independent release executable gave a similar gain with packets of one but lost 2% with packets of eight. The gain depends on the workload and batch size.

For training we read both the policy and its value 1,024 times after a 1,024-visit search over 4,096 actions. Separate calls to `improved_policy()` and `policy_value()` went from 339,117 to 28,023 nanoseconds per pair. Untouched actions now share one exponential. The value calculation skips unrelated statistics. For sparse roots it gathers the known returns directly from the occupied slots and sorts them into action order before summing to preserve rounding. A single call to `training_targets()` took 19,070 nanoseconds per pair by sharing the policy calculation.

```sh
cargo test --release --lib -- throughput --ignored --nocapture --test-threads=1
```

We also [replayed the solved endgames](verification.md#comparing-every-move) against `63ae5fc`. The complete outputs matched byte for byte across 1,600 positions, five Rust adapters, and three budgets (24,000 moves). Both differed from the earlier [published study](paired-benchmarks.md) on 457 moves. That study identifies its own measured source snapshot. Its choices and estimates remain unchanged.

### Partial Halving Packets

The [halving comparison](performance/regression/roots.md#partial-halving-packets) measures a single packet from a fresh root through terminal backup. With 4,096 candidates and 256 visits, the median paired speedup was about 30× on both CPUs. Small x86-64 cases varied widely.

### Reading a Retained Root

The [readout probes](performance/regression/roots.md#reading-a-retained-root) compare training targets, reports, and audits on sparse and dense roots. Reading known returns in stored edge order preserves rounding.

### Reading One Edge

The [lookup comparison](performance/regression/roots.md#reading-one-edge) measures iteration, lookup by action and direct access by stored position on a 4,096-action root.

### Reusing a Graph after a Move

The [move probe](../src/search/_store/_reuse_tests.rs) measures 96 calls to `advance` on Othello, four lines of 24 moves each. Each search used a uniform evaluator, sequential halving with 1,024 visits and a packet of four. The timer includes freeing the previous graph. It excludes the search, selecting the action, and starting the next search.

The builds differed only in [graph compaction](../src/search/_store/_reuse.rs). The first filled new blocks before copying one slot at a time. The second counted space during breadth-first traversal and appended occupied slices directly. We used Rust 1.100.1 in one four-CPU container, pinned the tests to one logical CPU, and alternated the order for eight pairs after warm-up. Move fingerprints, source counts, and retained counts matched in every pair.

| Statistics | Source Nodes | Retained Nodes | Before | After | Time Saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reset | 96,575 | 32,078 | 3.788 | 2.865 | 24% |
| Keep | 127,814 | 37,229 | 3.940 | 3.607 | 8% |
| Extend | 94,163 | 27,357 | 2.497 | 2.120 | 15% |

Times are medians in milliseconds for the complete set of 96 moves. The change sped up compaction in all eight pairs for each reuse policy. Its effect on a full game also depends on the search and evaluator costs.

A second probe retained a uniform root with 8,192 legal actions and one terminal child for every third action. The combined capacities of the copied nodes, bounds, actions, slot table, edge arrays, and relocation order fell from 557,152 to 513,504 bytes on the test platform. With rewards and variance enabled, including both extra arrays, the capacities fell from 753,760 to 666,464 bytes. These totals exclude the old store, allocator overhead, and the temporary map from old to new indices. They do not measure peak memory. Wide-root timings varied with the process and order of allocation, so use the capacity figures when comparing layouts.

```sh
cargo test --release --lib -- reuse_cost_of --ignored --nocapture --test-threads=1
```

### Copying a Search

The [snapshot probe](../src/search/_route/_deep_tests.rs) clones and immediately drops a search. We compared copying every routing frame against [keeping the buffers with the original search](design/runtime.md#code-shape). Both copies include the complete graph and any outstanding requests.

| Search | Nodes | Pending | Before (`µs/copy`) | After (`µs/copy`) |
| --- | ---: | ---: | ---: | ---: |
| Chance path awaiting evaluation | 4,097 | 1 | 259.29 | 33.85 |
| Chance path ending at a terminal | 16,385 | 0 | 1,013.80 | 100.42 |
| Othello, 512 visits | 494 | 0 | 4.09 | 3.42 |
| Root with 4,096 actions, 1,024 visits | 129 | 0 | 7.20 | 5.84 |

The table gives median times on one pinned CPU in a container with Rust 1.100.1. After a warmup pair we alternated the order of eight pairs. Each sample made 96 copies of a chance path or 1,024 copies of a game search. Copying fewer buffers saved time in all eight pairs for each case. A copy that resumes routing pays to allocate its own buffers on demand. These timings exclude that first step.

```sh
cargo test --release --lib -- cost_of_search_snapshot --ignored --nocapture --test-threads=1
```

### Allocating a Packet

The [allocation probe](../src/alloc/_waterfill/_cost.rs) times the greedy allocator on its own. We compared the previous binary heap with the [two-edge split and tournament](design/details/water-filling.md#ties-and-the-exact-algorithm). Each call starts with zero counts. The offsets `p` rotate with the call number. The two scores are `p - t` and `p / (1 + t)` after assigning `t` units to an edge.

| Score | Edges | Units | Before (`ns/call`) | After (`ns/call`) |
| --- | ---: | ---: | ---: | ---: |
| Deficit | 2 | 16 | 161.38 | 20.92 |
| Deficit | 2 | 1,024 | 8,682.06 | 36.91 |
| Deficit | 3 | 32 | 401.27 | 218.94 |
| Deficit | 12 | 32 | 704.97 | 342.43 |
| Inverse count | 64 | 128 | 5,090.67 | 4,404.00 |
| Inverse count | 512 | 1,024 | 55,755.06 | 34,857.99 |

We compiled the loop with Rust 1.100.1 at optimization level 3, pinned it to one logical CPU in a container, and alternated the builds in eight pairs after a warm-up. The median fell for all 84 combinations of six widths, seven packet sizes, and two rules. We checked the totals and a rotating sample of edge counts on every run. Separate unit tests compare full allocations against one visit at a time.

The tournament uses two entries per candidate including the unused slot at index zero. On this 64-bit platform each entry takes 16 bytes. At 512 candidates the tree uses 16 KiB of entries, up from 8 KiB for a full binary heap. The buffer can retain extra capacity. Single visits and two-edge splits need no tree. Whole searches also pay for selection, transitions, and backup.

```sh
cargo test --release --lib -- allocation_cost_by_width --ignored --nocapture --test-threads=1
```

### Group Size and Parallel Search

The [parallel driver](design/runtime.md#independent-groups) hands consecutive groups of trees to idle workers. We ran 256 independent Othello searches from the opening with a uniform evaluator and packets of one. We alternated the interior rule and halving with three candidates at the root. Both workloads spent 98,304 visits. The first gave every tree 384 visits. The second gave the first 64 trees 1,536 visits each and the rest only a root evaluation.

| Workers | Trees per Group | Even Budgets | Concentrated Budgets |
| ---: | ---: | ---: | ---: |
| 1 | 256 | 156.34 | 146.51 |
| 1 | 8 | 98.50 | 113.54 |
| 2 | 8 | 74.66 | 86.09 |
| 4 | 1 | 47.97 | 42.04 |
| 4 | 8 | 49.32 | 51.84 |
| 4 | 32 | 47.18 | 85.42 |
| 4 | 64 | 51.80 | 156.10 |

Times are medians in milliseconds from seven runs in a four-CPU container with Rust 1.100.1. The first row uses ordinary `lockstep`. The [probe](../src/search/_driving/_parallel.rs) rotates the order of the seven configurations and times the driver including thread startup and joining. Outside the timer it checks the action statistics and recommendation at every root against the first configuration.

With eight trees per group, four workers took half the time of one worker on even budgets. With 64 trees per group, all the expensive decisions in the second workload went to one worker. Smaller groups let the workers share that work. This evaluator has little cost per call. Measure the tradeoff again for a network that benefits from larger batches.

```sh
cargo test --release --lib -- compare_parallel_group_sizes --ignored --nocapture
```

### Evaluators with Different Latencies

We ran [two evaluator threads](../src/search/_driving/_ready.rs) on one Othello tree with a uniform policy, lateral spill, packets of four, and 512 visits after the root evaluation. Each worker slept once per batch to simulate a delay before producing the same evaluation. The table shows medians over eight alternating pairs after warm-up in a four-CPU container with Rust 1.100.1. All times are in milliseconds and include starting and joining the threads.

| Requested Delay per Batch | Submission Order | Completion Order | Rows per Worker in Completion Order |
| --- | ---: | ---: | ---: |
| 1 and 1 | 74.45 | 73.72 | 260 and 252 |
| 3 and 0.25 | 209.89 | 111.57 | 132 and 380 |

Submission order divided the 512 rows evenly in both cases. Completion order let the faster evaluator handle more work. The operating system can extend each sleep. These are synthetic delays. They measure scheduling and say nothing about playing strength or the speed of a particular accelerator.

```sh
cargo test --release --lib -- compare_threaded_completion_orders --ignored --nocapture
```

### Single Visits in Go

We compared [the same profiler](../crates/bench/go/src/bin/profile.rs) on `63ae5fc` and the [single-visit route](design/details/routing.md#single-visits) using Rust 1.100.1 in release mode. We alternated the order of six pairs on one logical CPU in a container. Each run used [the same seeded 19 by 19 positions](verification.md#go-measurements) with 4,096 visits per position. The table gives median search times in microseconds per request after subtracting evaluation time.

The index runs use the same rule at every decision.

| Plies | Priors | PUCT Before | PUCT After | UCT Before | UCT After |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Flat | 6.95 | 4.90 | 4.70 | 4.40 |
| 0 | Sharp | 14.10 | 12.90 | 15.40 | 15.25 |
| 120 | Flat | 5.85 | 4.35 | 4.40 | 3.90 |
| 120 | Sharp | 11.50 | 10.70 | 9.85 | 9.20 |
| 250 | Flat | 5.90 | 4.95 | 3.90 | 3.65 |
| 250 | Sharp | 8.80 | 7.65 | 6.35 | 5.95 |

The other runs use sequential halving at the root and the indicated rule below it.

| Plies | Priors | Tracking Before | Tracking After | Regularized Before | Regularized After |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Flat | 7.00 | 6.45 | 5.15 | 4.45 |
| 0 | Sharp | 14.40 | 13.55 | 34.55 | 29.30 |
| 120 | Flat | 5.85 | 5.05 | 5.85 | 5.00 |
| 120 | Sharp | 13.10 | 11.55 | 28.90 | 23.55 |
| 250 | Flat | 7.10 | 5.60 | 7.25 | 5.50 |
| 250 | Sharp | 10.60 | 8.15 | 28.55 | 21.05 |

All 24 result fingerprints and reported path checks matched throughout. The original runs averaged between 2.9 and 15.5 state copies per request. With the new route, the average was between 1.0 and 1.3. Shared children, rejected paths, and other fallbacks can still require extra copies. The profiler rounds individual timings to 0.1 microsecond, so small differences are uncertain.

### Checking Root Moves in Go

A [read-only path check](../crates/bench/go/src/go.rs) can inspect the resulting board hash without copying the board, applying the move, or building a history node for each candidate. We compared the same game with the default check that tries the move on a copy. The [paired test](../crates/bench/go/src/bin/profile/_root_checks.rs) alternates the order of ten trials per implementation after warm-up. Each trial builds and drops 128 searches on one logical CPU in a container with Rust 1.100.1. The times below are medians in microseconds per root, before evaluation.

| Plies | Listed Moves | Replay | Read-Only Check |
| ---: | ---: | ---: | ---: |
| 0 | 362 | 49.07 | 13.78 |
| 120 | 242 | 85.48 | 55.75 |
| 250 | 112 | 66.90 | 51.42 |

Both measured implementations walk the history for superko. The [current rules](https://github.com/ciuzhienki/go-game/tree/19507aec38feab8e72d8f3966377d7c0b8d568ea) also check the stones on a hash match. The figures describe the earlier code. To repeat the measurement and check each listed move, run `cargo test --release --manifest-path crates/bench/go/Cargo.toml --bin profile root_check -- --include-ignored --nocapture --test-threads=1`.

### Ordered Root Actions

The [paired constructor test](../src/search/_root/_action_tests.rs) creates a rules-based search, starts the search, and resolves the root with uniform priors. The game lists `u32` actions in descending order. The evaluator either keeps that order or supplies the permutation `i × 499 mod n`. The last case also excludes every even action. We used Rust 1.100.1 in release mode on one logical CPU in a container and alternated the order of eight trials per constructor after warm-up.

| Actions | Evaluator | `new` (`ns/root`) | `new_ordered` (`ns/root`) |
| ---: | --- | ---: | ---: |
| 128 | Shuffled | 1,529 | 1,511 |
| 256 | Shuffled | 3,460 | 2,982 |
| 1,024 | Shuffled | 33,814 | 11,851 |
| 1,024 | Shuffled with exclusions | 85,551 | 31,909 |
| 8,192 | Same order | 38,067 | 38,032 |
| 8,192 | Shuffled | 2,095,463 | 110,118 |
| 8,192 | Shuffled with exclusions | 4,855,132 | 315,704 |

The medians include the cost of checking legality and building the root. Both constructors take the same direct path when the orders match. Above 128 actions, the ordered constructor can sort copies for the set comparison. It also sorts and deduplicates long exclusion lists once. Tied priors keep the order supplied by the evaluator.

```sh
cargo test --release --lib -- root_action_cost --ignored --nocapture
```

### Duplicate Checks for Learned Models

The [constructor benchmark](../src/search/model/_validation.rs) builds and drops an entire `ModelSearch` with uniform priors over `u32` actions. In one four-CPU container with Rust 1.100.1 we alternated the two constructors and took the median of five trials per constructor. The sorted lists contain consecutive integers. The shuffled lists use the permutation `i × 499 mod n`. Both keep the input order among tied priors.

| Actions | Input Order | `new` (`ns/root`) | `new_ordered` (`ns/root`) |
| ---: | --- | ---: | ---: |
| 8 | Shuffled | 324 | 316 |
| 64 | Shuffled | 3,788 | 1,072 |
| 1,024 | Shuffled | 736,906 | 17,328 |
| 8,192 | Shuffled | 46,385,793 | 161,804 |
| 8,192 | Sorted | 46,890,765 | 53,084 |

These measurements cover validation and construction only. Neural inference and search can dominate the time per decision. Use `cargo test --release --lib prediction_validation_cost -- --ignored --nocapture` to compare both paths.

### Proof Pruning at Wide Roots

The [ARM64 proof trials](../archives/research/experiments-halving-proofs.md#paired-timings) compare the search before and after the [halving fix](design-evidence.md#halving-with-proofs). The root now checks for a proof in one pass and skips a second check when the previous packet drained with unchanged bounds. Each wide trial times four UCT decisions. Every visited action loses immediately, leaving two unknown alternatives. The table gives median elapsed times and median paired speedups over six rotations.

| Visits per Decision | Before (`ms`) | After (`ms`) | Speedup |
|---:|---:|---:|---:|
| 128 | 3.26 | 1.63 | 2.02× |
| 512 | 72.69 | 23.75 | 3.06× |
| 1,024 | 437.87 | 97.11 | 4.51× |

The [8,192 Othello searches](../archives/research/experiments-halving-proofs.md#decisions) made 42 more optimal choices, evaluated 0.86% more states and took 1.3% longer by median paired time. Without proofs, Othello self-play throughput rose 0.5% and single-tree PUCT throughput fell 1.3%. The large speedups above apply to wide roots with frequent proofs.

### Device Backup

On [HW6](../crates/bench/measurements/hardware.md) we compared two versions of the [deterministic backup](../research/jax/arbolearn_jax/_backup.py) and `mctx`. Every active path has a first edge. Updating it before entering the loop saves one batch-wide termination check per visit. We rotated the three runs on identical Pgx midgames and keys, warmed each twice, and synchronized outputs. Both versions of our search chose identical actions. The table gives median milliseconds per batch.

| Evaluator | Trees × Visits | Samples per Build | Before | After | `mctx` |
|---|---:|---:|---:|---:|---:|
| Constant | 8 × 8 | 20 | 4.137 | 3.964 | 4.017 |
| Random playout | 8 × 8 | 10 | 128.613 | 127.716 | 126.569 |
| Constant | 128 × 128 | 10 | 71.069 | 68.036 | 86.949 |

The change saved 4.2--4.3% with constant evaluation. At 8 × 8 a playout makes each batch over 30 times as expensive and our median still trails `mctx` by 0.9%. The timing includes evaluation. No individual kernel accounts for that gap on this evidence.

In a separate [neural run](design-evidence.md#training-on-search-policies) using one fitted teacher, batch 128 and 128 visits, ten timed batches gave 873.74 decisions/s here and 620.13 for `mctx`. The two policies hit 174 and 170 optimal moves on the same 256 roots. Compiler temporary-storage estimates were 22,062,912 and 40,772,584 bytes. These estimates exclude other device allocations. Both implementations use JAX and differ in search policy and representation.

Use the [Rust planner](performance/rust-jax.md) first for supported models. The [JAX reference](../research/jax/README.md) keeps compiled JAX transitions available for experiments. The [expanded comparison with Rust](design/accelerator.md#check-against-rust) matched all 5,760 cases on each device. The HW6 results compare two JAX searches and cannot attribute the small rollout gap to the framework. Keep the graph, proofs, and history-sensitive rules in Rust.

### Halving Schedule on HW6

The [phase schedule](design/accelerator.md#execution-and-limits) stores the visit and new width for each elimination. A separate HW6 run alternated the dense and compact schedules for 20 measured pairs after two warm-ups. We synchronized and compared every result field using a constant evaluator. The table gives median milliseconds per batch.

| Trees × Visits | Cap | Dense | Compact |
|---|---:|---:|---:|
| 8 × 8 | 16 | 4.275 | 4.288 |
| 128 × 128 | 16 | 70.802 | 70.893 |
| 64 × 256 | 42 | 128.610 | 128.067 |
| 128 × 128 | 1 | 68.784 | 67.558 |

All outputs matched. The [samples and compiler estimates](../archives/research/experiments-adaptive.md#jax-phase-schedule) show no consistent throughput or temporary memory advantage. Retain the compact table for its smaller static size as budgets grow.

## Multi-Core Self-Play

The [self-play harness](../crates/bench/compare/src/selfplay.rs) runs independent Othello games to completion on [HW4](../crates/bench/measurements/hardware.md) (8 cores, 16 hardware threads). Each release build plays the same 64 seeded four-ply openings per run, with one random playout per evaluation and an 800-visit budget per decision. Forced moves bypass search. The table uses a fresh search for each decision, including both players. The programs play different moves, so the number of decisions varies.

We rotated library order over five runs and alternated which worker count ran first. Each cell is the median of the corresponding run statistics. Throughput includes thread creation, playing moves and joining the workers. The p95 covers individual searches across all workers. This measures concurrent games. It says little about parallelizing one position.

| Search | Games per Second, 8 Workers | `p95` `ms` | Games per Second, 16 Workers | `p95` `ms` | Decisions per Second, 16 Workers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tracking | 27.43 | 7.99 | 36.30 | 12.65 | 1,930 |
| PUCT | 34.63 | 6.91 | 42.18 | 10.91 | 2,252 |
| UCT | 36.09 | 6.69 | 45.76 | 10.37 | 2,440 |
| `mctrust` | 29.01 | 8.06 | 34.00 | 14.02 | 1,842 |
| `zxqfl` | 38.46 | 6.41 | 49.86 | 9.82 | 2,685 |

UCT gained 27 % in games per second going from 8 to 16 workers, with 55 % higher p95 latency. At 16 workers it trailed `zxqfl` by 8 %. For a latency-sensitive application, measure at physical core count as well as at full concurrency.

In a separate comparison against `e570b87`, we alternated the builds in five pairs at 16 workers using the same harness. Median games per second rose from 27.79 to 33.71 for tracking (+21 %), 28.22 to 38.65 for PUCT (+37 %) and 32.04 to 43.28 for UCT (+35 %). Decision counts matched across revisions for each rule. Host load and clock speed vary across experiments.

### Reusing the Graph

With `--reuse`, both sides share one graph. [Advancing the root](design/runtime.md) keeps reachable nodes. `Statistics::Extend` counts inherited visits toward 800, so the search can make fewer new evaluations and choose different moves. These timings include advancing the graph. Forced moves also advance it, outside the decision timer. The following five-pair comparison at 16 workers measures that change in workload. Playing strength with reuse was not measured.

| Search | Fresh Games per Second | Reuse Games per Second | Fresh `p95` `ms` | Reuse `p95` `ms` |
| --- | ---: | ---: | ---: | ---: |
| Tracking | 36.70 | 48.89 | 12.55 | 9.63 |
| PUCT | 41.59 | 82.73 | 11.10 | 6.66 |
| UCT | 45.23 | 54.77 | 10.39 | 8.34 |

```sh
cargo build --release --manifest-path crates/bench/compare/Cargo.toml
crates/bench/compare/target/release/arbolearn-compare selfplay mcts-uct 16 64 800
crates/bench/compare/target/release/arbolearn-compare selfplay mcts-uct 16 64 800 --reuse
```

The harness keeps the historical IDs `mcts`, `mcts-puct`, and `mcts-uct` for Arbolearn. The external adapters `mctrust` and `mcts-zxqfl` support fresh searches only. The last three arguments give workers, games, and visits.

## Neural Search on HW6

The [archived measurements](../crates/bench/measurements/samples.md) (`../bench/compare/data/l4.json`) use the original name `mcts_jax` for the package now called `arbolearn_jax`.

The [neural benchmark](design/accelerator.md#compare-with-a-trained-network) runs two policies on the same HW6 with JAX 0.12.1, Pgx 2.6.0 and `mctx` 0.0.71. Each search uses the same fitted 64-channel network with two residual blocks. Both use 16 candidates and zero Gumbel noise. This project's default tracking and standardized transform differ from the Gumbel MuZero policy in `mctx`.

The [solver](../crates/bench/compare/src/positions.rs) generates 1000 Othello positions with 14 empty squares and differing move values. We trained on the first 744 positions and scored the last 256. Each of 139 Adam updates used 32 policy targets and 32 child value targets sampled from 6643 legal continuations. A move counts as optimal if its exact win, draw or loss value is best among the legal moves. The network alone got 170 of 256 right on HW6.

Each line covers five passes through the same 256 decisions. We alternated execution order by batch and synchronized every result. Decisions/s divides total decisions by total wall time. Latencies are for one whole batch. Warmup, training, and compilation are excluded. The timed calls include root inference, game steps, leaf inference, tree search, and action selection. The score counts each position once. Both players made legal moves and repeated their choices consistently.

| Batch | Visits | Timed Batches | Search | Decisions per Second | `p50` `ms` | `p95` `ms` | Optimal / 256 | Temp MiB |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | 128 | 40 | `arbolearn_jax` | 266.90 | 117.54 | 137.21 | 178 | 6.0 |
| 32 | 128 | 40 | `mctx` | 216.37 | 146.98 | 161.49 | 178 | 10.2 |
| 128 | 128 | 10 | `arbolearn_jax` | 870.74 | 144.70 | 158.48 | 178 | 21.0 |
| 128 | 128 | 10 | `mctx` | 611.75 | 208.52 | 213.99 | 178 | 38.9 |
| 256 | 128 | 5 | `arbolearn_jax` | 1,358.13 | 190.53 | 196.28 | 178 | 41.1 |
| 256 | 128 | 5 | `mctx` | 806.80 | 315.78 | 326.12 | 178 | 77.2 |
| 256 | 800 | 5 | `arbolearn_jax` | 188.33 | 1,350.77 | 1,420.17 | 189 | 186.1 |
| 256 | 800 | 5 | `mctx` | 10.17 | 25,135.53 | 25,216.88 | 187 | 475.5 |

At 128 visits the throughput ratio grew from 1.23 at batch 32 to 1.68 at batch 256. With five or ten batches, the nearest-rank p95 is just the slowest batch. Temp MiB is the compiler's temporary storage estimate, excluding inputs, outputs, and runtime overhead. The CUDA timer warned during training. We used an independent synchronized wall timer after warmup for search.

The unusually large ratio at 800 visits is specific to this workload. The [`mctx` simulation loop](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/search.py) can follow visited edges up to the simulation budget even after a zero discount. This backend caches terminal utilities. As a check, we gave **both** implementations a depth limit of 30, enough for the remaining 14 placements and passes. In a separate three-pair run at batch 256, throughput was 200.78 and 10.37 decisions/s respectively. The gap persisted. That check used a fresh fit with the same seeds and slightly different training losses. The optimal counts were 182 and 183. We have not isolated the cause of the timing gap.

### Rust Trees with Neural Evaluation

The [Rust host comparison](performance/host.md) uses the same HW6 for both arrangements. With 128 trees and 128 visits, the Rust driver reached 356 decisions per second with one visit per packet and 738 with four. With one visit, it matched every action and visit count of `arbolearn_jax` on 256 held-out positions.

### Using One Fit at Three Depths

We compared `63ae5fc` and the working tree on single HW6 with the same training protocol. One new fit served both revisions and all three depth settings. The network alone chose 170 optimal actions on the 256 held-out Othello positions. We verified that none of the held-out observations occurred among the training roots.

Each revision ran ten synchronized batches of 128 decisions at each depth, with 128 visits per decision. We alternated the order and checked every selected move with the [paired option](design/accelerator.md#compare-with-a-trained-network). Both revisions made the same choices in all five passes. The CUDA timer warned during training. We measured search with a separate wall timer after compilation and warmup.

| Depth | Before (Decisions per Second) | After (Decisions per Second) | Before (`p50` `ms`) | After (`p50` `ms`) | Before (Temp Bytes) | After (Temp Bytes) | Optimal / 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,802 | 12,640 | 26.63 | 10.18 | 22,067,768 | 7,563,968 | 177 |
| 2 | 1,249 | 1,442 | 102.11 | 89.24 | 22,067,256 | 9,885,008 | 180 |
| Unrestricted | 874 | 878 | 145.38 | 145.26 | 22,066,744 | 22,099,776 | 178 |

The depth limit changes the decision problem. The speed comparison pairs revisions **at the same depth**. The unrestricted times are close. Compiler estimates of temporary storage exclude the model parameters, inputs, outputs, and runtime overhead. The [synthetic comparison](#short-search-horizons) isolates more of the routing cost.

### Why Train the Value Head on Children?

The solver discards positions with all moves tied. In particular it discards every position where the mover must lose. The training roots contained 691 wins, 53 draws, and no losses. Our initial root-only fit got 164 optimal actions with just the network, 146 with tracking and 96 with `mctx` at 128 visits. Training the value head on children introduced losses from the next player's perspective. We reused the test set while investigating this effect. The scores are exploratory, and a two-move gap at 800 visits gives little evidence about relative playing strength.

### Midgame Evaluators on HW6

The [paired midgame test](design/accelerator.md#compare-with-mctx) cycles through 20 positions with 40 empty squares. With one random playout to the end per evaluation, 128 trees at 128 visits took a median 1,673 ms for `arbolearn_jax` and 2,040 ms for `mctx` (9,796 and 8,033 visits/s over three pairs). An earlier rollout at 256 trees and 800 visits exceeded the original combined runner's six-minute limit. Constant evaluation at that larger size completed in 431 and 5,888 ms respectively (475,523 and 34,785 visits/s over five pairs). These evaluators have different costs and use different positions from the neural benchmark.

## Single-Core Regression Checks

The [Rust harness](../crates/bench/compare/src/main.rs) ran release builds of `e570b87` and the working tree with Rust 1.100.1 on one logical CPU of HW4 under Linux. Each cell is the median of seven interleaved runs, reversing the order on alternate runs. The [adapters](../crates/bench/compare/src/adapters.rs) have different exploration rules, transposition policies, and stopping conditions. Rates count budgeted visits, so they measure the cost of requesting the same budget. The two external crates expose no equivalent batch in this harness.

The first three throughput columns are single-tree visits per second on 20 midgames with 40 empty squares. A rollout means one random playout. The batch column measures aggregate rollout throughput for 256 trees at 800 visits each. The final column uses the mean increase in Linux `VmHWM` per budgeted visit across five fresh processes at 10,000 visits. This includes allocation overhead and varies with the host.

| Search | Rollout 800 | Rollout 10,000 | Constant 10,000 | Batch | Bytes per Visit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tracking before | 100,887 | 73,509 | 225,879 | 69,758 | 300 |
| Tracking after | 121,193 | 93,477 | 411,445 | 88,626 | 204 |
| PUCT before | 86,873 | 91,726 | 224,216 | 69,350 | 288 |
| PUCT after | 137,094 | 130,806 | 495,013 | 104,910 | 198 |
| UCT before | 112,813 | 106,741 | 234,232 | 88,210 | 275 |
| UCT after | 141,885 | 141,434 | 502,501 | 124,159 | 197 |
| `mctrust` 0.4.3 | 108,696 | 100,445 | 455,996 | N/A | 152 |
| `zxqfl` 0.3.0 | 146,242 | 143,101 | 469,596 | N/A | 479 |

With constant evaluation, the UCT and PUCT medians exceeded both external medians. With a rollout, UCT finished within 3 % of `zxqfl` at both budgets. Tracking gained 27 % at 10,000 visits and still trailed both external crates. Peak growth fell by 28 % to 32 % across the three rules. `mctrust` retained the lowest peak growth. Clock speed and other activity vary across runs, so small differences should be treated as ties.

The CPU changes [share open bounds](design/graph.md#layout), store each full key once, skip redundant sibling value recomputation and specialize allocation when a single visit has a simple choice. The public API, defaults, and crate dependencies are unchanged.

### Memory at Other Budgets

For each extra budget we ran the harness's `memory` command on the first five midgames, one fresh process per position. The table shows the median of three five-position averages in bytes per budgeted visit. At 800 visits, process and allocator overhead make this estimate particularly noisy. The number of unique nodes, the growth of the arenas and the first use of distinct bounds can all affect peak memory.

| Visits | Tracking, Old / New | PUCT, Old / New | UCT, Old / New | `mctrust` | `zxqfl` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 800 | 482 / 434 | 480 / 434 | 465 / 416 | 360 | 674 |
| 50,000 | 261 / 171 | 249 / 150 | 232 / 142 | 149 | 474 |
| 100,000 | 254 / 188 | 247 / 148 | 228 / 141 | 148 | 474 |

At the two larger budgets, PUCT and UCT had similar or lower peak growth than `mctrust`. Tracking still used more memory than `mctrust` at each budget.

### Other Workloads

On the same CPU, the [internal tests](../src/search/_throughput.rs) gained 19 % for Othello self-play and 26 % for single-visit PUCT. With 4096 actions, sequential halving gained 34 %, halving with a live report on every visit gained 20 % and PUCT with early stopping gained 10 %. These are median throughput changes over seven alternating pairs with matching visit counts.

The [19 × 19 Go profile](../crates/bench/go/src/bin/profile.rs) subtracts evaluator time. It covers three game stages, flat and sharp priors, and one tree or 256 trees. We compared five alternating pairs per case, with and without progressive widening. Request counts, reported depths, copies, and path checks matched. Across 24 cases, the median of the per-case time ratios (after / before) was 0.91. Three cases with sharp priors were 1 % to 4 % slower by this measure. We repeated these three cases in isolation for seven pairs, timing each twice per process. The ratios were 0.998 and 0.966 for the batch after 250 plies with widening off and on, and 0.956 for the single tree after 120 plies with widening on. We found no consistent slowdown.

## Accuracy

The [position generator](../crates/bench/compare/src/positions.rs) solves 1000 positions with 14 empty squares. The counts below give optimal moves with a random playout per evaluation. In a separate cross-check of the three unmodified policies at all three budgets, the played actions, node counts and fingerprints of the root visits, values, improved policies, proof lengths and principal variations matched the baseline in all 9000 searches.

| Search | 64 Visits | 256 Visits | 1024 Visits |
| --- | ---: | ---: | ---: |
| Tracking | 649 | 752 | 808 |
| PUCT | 676 | 758 | 827 |
| PUCT with lower bound | 687 | 783 | 833 |
| UCT | 653 | 788 | 832 |
| UCT with lower bound | 610 | 768 | 831 |
| `mctrust` | 665 | 786 | 827 |
| `zxqfl` | 682 | 781 | 835 |

For a uniform rollout evaluator, try UCT at every decision as described in the [search guide](design/search-guide.md#choose-the-allocation-rule). With PUCT, `config.lower_bound = Some(LowerBound::default())` is worth testing. At 256 visits the bound alone hit 33 positions and the visit leader alone hit eight (two-sided sign test, `p = 0.000112`). With UCT those counts were six and 26. These are exploratory comparisons across several settings. The option also incurs variance tracking. It stays off by default.

The [ARM64 replay](../archives/research/experiments-followup.md#comparison-probes) reproduced all six lower-bound hit counts. It also helps explain the historical tracking gap. At 1,024 visits with one playout per leaf, reducing the Gumbel scale from 0.1 to 0.03 raised accuracy from 64.1% to 82.3% and root entropy from 0.38 to 0.48. Under sharp static priors the same change reduced accuracy from 82.9% to 81.0%. Keep the standardized transform as the general default. It does not require either Gumbel scaling constant.

The [budget-derived confidence penalty](design-evidence.md#confidence-penalties-and-index-rules) matched or exceeded the hit count of the fixed penalty on the six PUCT comparisons. Gains over the fixed rule were at most two moves per thousand. Both remain optional.

## Device Search

The [JAX benchmark](design/accelerator.md#compare-with-mctx) used JAX 0.12.1, Pgx 2.6.0 and `mctx` 0.0.71. We timed 800 visits per tree with the same Pgx states on the **CPU** backend, pinned to one logical CPU. Both players returned only their actions. The medians below exclude compilation and include synchronization, with seven runs for constant evaluation and five for rollouts. A batch of one uses the first midgame. A batch of 20 uses the whole set. Temporary bytes are compiler estimates for the whole batch. They exclude inputs, outputs, and runtime overhead. The RSS measurements above include different costs.

| Trees | Evaluator | `arbolearn_jax`, Visits per Second | `mctx`, Visits per Second | `arbolearn_jax`, Temp Bytes | `mctx`, Temp Bytes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Constant | 41,080 | 71,878 | 714,568 | 1,592,088 |
| 1 | Rollout | 2,757 | 3,274 | 719,632 | 1,594,272 |
| 20 | Constant | 99,808 | 3,238 | 14,228,176 | 39,056,264 |
| 20 | Rollout | 5,534 | 611 | 14,248,664 | 39,058,656 |

On this CPU, `mctx` led on one tree and `arbolearn_jax` led on the batch. The policies differ. The Rust harness also uses a different Othello implementation. See the [HW6 measurements](#neural-search-on-hw6) for GPU results. We have no TPU timings.

We also alternated the packaged backend with the earlier standalone example in one process. For 20 trees with constant evaluation, returning all root results took 18 % less time in the median of seven paired runs. The new result includes completed Q vectors and a policy value. Temporary storage fell from 15,438,048 to 14,218,136 bytes. For action-only rollout searches on the same batch, the median time ratio over five pairs was 0.98. The new layout stores the legal mask in the sign of each prior and keeps vector sums at the root. Chance trees use a separate backup and were outside these timings.

The [cross-backend check](design/accelerator.md#check-against-rust) compared JAX with Rust over 5,760 searches on a CPU and another 5,760 on HW6. The 48 three-player starting states include cycles, terminal roots, and forced actions. We used 24 fixed-budget configurations and 36 mixed-budget configurations. We ran each configuration with all legal actions and repeated it with root exclusions. These cover chance handling, both transforms, halving, and all three interior rules. Moves and visit vectors matched exactly in double precision. Root values, policy targets, improved policies, and completed action values agreed within 0.000002.

In an earlier correctness check, we compared the standalone example with one Rust visit per step on trees without keys or bounds. We checked 1280 take-away cases and 800 three-player cases with rewards, discounts, and masked actions. All chosen actions and root visit vectors matched. In single precision, one three-player case differed in root value by about 0.00055. With double-precision values, all three-player values and policies agreed within an absolute tolerance of 0.00002. The [device tests](../examples/accelerator/test_search.py) keep representative cases.

### Short Search Horizons

The [synthetic benchmark](../crates/bench/compare/python/horizon_bench.py) compares `63ae5fc` and the working tree on 128 independent rows, with 256 single-precision state elements per row. We used JAX 0.12.1 on HW6. Both builds returned all root results. Each time is the median of seven synchronized calls after compilation and warm-up, alternating which build ran first. Temporary bytes are compiler estimates for the batch. They exclude inputs, outputs, and runtime overhead.

| Actions | Candidates | Depth | Visits | Before (`ms`) | After (`ms`) | Temp Bytes Before | Temp Bytes After |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65 | 16 | 1 | 800 | 85.833 | 1.255 | 162,720,472 | 285,824 |
| 65 | 4 | 2 | 800 | 131.408 | 68.466 | 162,717,912 | 2,552,304 |
| 65 | 16 | 2 | 800 | 130.362 | 69.828 | 162,719,960 | 7,417,584 |
| 4 | 3 | 2 with chance | 512 | 92.114 | 48.625 | 72,454,624 | 940,024 |
| 4 | 3 | 3 with chance | 512 | 121.847 | 93.280 | 72,454,624 | 3,418,104 |
| 4 | 2 | 2 | 512 | 74.855 | 35.692 | 72,126,152 | 618,208 |
| 65 | 16 | Unrestricted | 128 | 23.336 | 22.721 | 26,469,592 | 26,502,624 |

On a three-CPU container with 64-bit support enabled, the [one-transition shortcut](design/accelerator.md#one-transition) reduced the first case from 440.101 to 6.477 ms. At two transitions the 65-action case with four candidates fell from 754.402 to 428.634 ms. With 16 candidates, the time fell from 769.335 to 632.054 ms and temporary storage fell from 162,834,640 to 7,239,112 bytes. Ranking candidates tied on visits now avoids completing all missing values at each step. The unrestricted control took 119.391 and 105.711 ms and used 33,288 extra temporary bytes. These runs use cheap synthetic inference. The gains depend on how often the search revisits a fixed horizon.

In this paired run, all result fields matched exactly on both devices. On an earlier HW6 run the maximum difference over unvisited return vectors was 0.0000000596. The benchmark checks those vectors within one single-precision epsilon and requires exact equality everywhere else. The [horizon tests](../examples/accelerator/test_horizon.py) also compare unvisited vectors against a separate double-precision calculation.

To repeat the paired run, use an environment with JAX installed and the five reference files from revision `63ae5fc` in the `tests` package. For the CPU comparison, replace `JAX_PLATFORMS=cuda` with `JAX_PLATFORMS=cpu JAX_ENABLE_X64=1`. To measure just the checkout, omit `--paired` and the baseline directory.

```sh
python3 -EsB scripts/data fetch --package tests
work=$(mktemp -d)
python3 -EsB scripts/data extract --package tests "$work/inputs"
PYTHONPATH="research/jax:$work/inputs/bench/measurements/history" JAX_PLATFORMS=cuda python crates/bench/compare/python/horizon_bench.py --paired
```

A later CPU check with 64-bit support repeated the seven cases at 128 and two rows under JAX 0.12.1 and 0.12.2. Decisions and visit counts agreed in all 1,820 row comparisons. Strict equality of floating-point fields did not carry over. At 128 rows both versions differed by up to 5.97 × 10⁻⁸ for unvisited Q and for root values. In the two chance cases on 0.12.2, even visited Q differed by up to 4.48 × 10⁻⁸. The largest improved-policy gap was 8.95 × 10⁻⁷. These are observed maxima rounded up. To inspect each field, use the CPU command above with `--diagnose --batch 128` and then with `--diagnose --batch 2`. The diagnostic checks actions and visits and omits timing. The timed comparison retains its original requirements.

### Different Visit Counts in One Batch

The [variable budgets](design/accelerator.md#vary-visits-per-position) benchmark uses the same device, 128 rows, and seven synchronized calls per column after warm-up. The fixed column uses a single scalar budget. The other columns use **one shared executable per row of the table**. Full and half assign the same count to every position. Mixed repeats zero, half, full, half. Empty assigns zero everywhere. Times are medians in milliseconds.

| Workload | Budget | Fixed | Full | Half | Mixed | Empty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One transition, 16 candidates | 800 | 1.033 | 1.170 | 1.189 | 1.301 | 0.630 |
| Two transitions, four candidates | 800 | 69.629 | 79.676 | 40.290 | 79.183 | 0.749 |
| Two transitions with chance, three candidates | 512 | 50.041 | 56.779 | 28.875 | 56.872 | 0.802 |
| No depth limit, 16 candidates | 128 | 23.788 | 25.491 | 11.931 | 25.758 | 0.658 |

Half and mixed request the same total visits. For two transitions, half needs only half as many iterations. Mixed waits for its busiest row. One transition already skips full rounds and performs about the same work at both budgets. The fixed path saves the cost of checking and scheduling each row separately. The benchmark compares all six outputs of full against fixed, then every mixed row against the corresponding uniform run.

```sh
PYTHONPATH=research/jax JAX_PLATFORMS=cuda python crates/bench/compare/python/horizon_bench.py --row-budgets
```

## Reproduction

Run the [comparison script](../scripts/bench/compare) on Linux with Rust 1.91 or newer, Git and `taskset`. Python peers require `uv`, Python 3.12 and access to the pinned dependencies. The default selection runs on CPU. Add `-l mctx-gpu -p timing` to measure the GPU peer separately. Use `-s` for scratch measurements. Reuse the same positions for both builds and alternate the order. Omit `-c` to measure the checkout. Add `-c e570b87` if you have the baseline revision locally. The paired confidence probe generates and solves the endgames unless given a directory of saved positions.

```sh
mise run bench:compare -- -s -k 2 -l mcts -l mcts-puct -l mcts-uct -l mctrust -l mcts-zxqfl
cargo test --release --manifest-path crates/bench/compare/Cargo.toml confidence_on_endgames -- --ignored --nocapture
```

To reuse `archives/lab/othello/positions/endgames-14.json`, prefix the test command with `PROBE_DIR="$PWD/archives/lab/othello/positions"`. See [verification](verification.md#performance) for the independent wide-action and Go workloads.
