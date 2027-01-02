# Othello Board and Search Costs

The [comparison harness](../../crates/bench/compare/src/othello.rs) and the Burn and device examples use the [same adapter](../../crates/bench/compare/src/othello/adapter.rs) to the [independent rules and solver](https://github.com/ciuzhienki/othello/tree/41726606f81fde0d0e995d2f7d831f5c10954d53). The links to the original board, selector, key, and solver below identify the implementations measured here. The standalone historical workers still compile those files directly. The times here isolate changes within the tracking adapter. The [historical comparison](../../crates/bench/measurements/samples.md) (`../../bench/compare/data/benchmarks.json`) stays tied to its recorded builds.

## Method

The [board probe](../../crates/bench/compare/src/probe/board.rs) plays uniform random games with seed 2031. It uses the first 8,192 positions for the mask, list, move, and key checks. It keeps positions with at least two legal moves at 44 and 11 empty squares for the rollouts and searches. Finishing the last game fixes the random stream for rollouts.

Run the current probe on one idle core.

```sh
cargo test --release --locked --manifest-path crates/bench/compare/Cargo.toml \
  cost_of_board_and_search -- --ignored --nocapture --test-threads=1
```

The comparison used one pinned CPU and Rust 1.100.1 at optimization level 3. Both adapters linked the same search library. After one warm-up per adapter, eight pairs alternated which ran first. The table gives median **milliseconds for the entire row**. Each new median was lower, with the same direction in all eight pairs. Absolute times depend on the CPU.

| Operation | Empty Squares | Calls | Earlier | Current |
|---|---:|---:|---:|---:|
| Legal placement mask | Mixed | 516,096 | 13.24 | 8.73 |
| List legal moves | Mixed | 516,096 | 25.33 | 22.18 |
| Play the recorded move | Mixed | 516,096 | 20.93 | 13.47 |
| Graph key | Mixed | 1,548,288 | 14.57 | 5.86 |
| Uniform rollout | 44 | 2,048 | 8.97 | 5.49 |
| Search at 64 visits | 44 | 64 | 23.39 | 15.75 |
| Search at 512 visits | 44 | 16 | 49.48 | 35.01 |
| Uniform rollout | 11 | 8,192 | 9.51 | 5.85 |
| Search at 64 visits | 11 | 64 | 8.55 | 6.78 |
| Search at 512 visits | 11 | 16 | 19.82 | 18.45 |

Each search starts fresh with seed `167 + i` for zero-based position `i`, uniform priors, one rollout per leaf, one visit per step, and no root noise. The effect is largest when much of a search goes into playing out long games. The signatures of legal masks, legal lists, moves, rollout results, and chosen actions matched. Key encodings differ by design and are excluded from those signatures.

## Changes and Checks

- [Move generation](../../crates/bench/compare/src/othello/board.rs) extends opposing runs in pairs and masks the two boundary files once. A 4 KiB table of directional rays identifies the captured discs from a chosen square. A [coordinate scan](../../crates/bench/compare/src/othello/checks.rs) checks placements and captures, including all 26,244 patterns across a rank, a file, and the two full diagonals.
- [Random play](../../crates/bench/compare/src/othello/select.rs) selects the same ordinal in ascending square order without building a move list. Byte counts locate the rank, then a 2 KiB table selects the square. A pass consumes one random word too. The [rollout check](../../crates/bench/compare/src/othello/state.rs) compares every move and the final random stream with a list implementation over 128 games.
- [Graph identity](../../crates/bench/compare/src/othello/state.rs) keeps 56 bits of each disc plane. On the first rank each square has three states. The eight base-three digits fit in 13 bits because `3^8 = 6,561`. The last three bits encode the player and consecutive passes. This replaces a mixed hash with an exact encoding for disjoint planes and legal flags. Tests cover all 39,366 first-rank and flag combinations and all 112 remaining bit locations.

The full Rust panel produced identical output before and after the board changes. It covers [1,600 solved positions](../../crates/bench/measurements/index.md#othello), five Rust rules, and three budgets.

## Exact Endgame Solver

The [solver](../../crates/bench/compare/src/othello/solver.rs) scores each legal action as a win, draw, or loss for the current player. It preserves square order. These are exact outcomes under best play, so two winning moves can finish with different disc counts.

- A final placement can be evaluated by counting flips. If nobody can play the square, the game finishes with a vacant cell. A forced pass changes which player gets the last move.
- With six to sixteen empty squares the solver tries children with fewer replies first, counting corner replies twice. Each child carries its legal mask into the next call. Other depths iterate all moves directly.
- From eight empty squares the root allocates a table with up to 8,192 entries of 24 bytes each. All root actions share it. At positions with four or more empty squares and a legal placement, both relative disc planes must match to reuse a bound. A placement resets the pass count. Each cutoff tightens one side of the interval, and an exact result fixes both. A [two-slot test](../../crates/bench/compare/src/othello/solver_tests.rs) checks collisions and narrow windows against exhaustive minimax.

The [solver probe](../../crates/bench/compare/src/probe/board.rs) takes the first positions with at least two legal moves from random games with seed 1903. It keeps positions even when all moves have the same result. Time includes evaluating every legal move, and excludes generating the positions.

```sh
cargo test --release --locked --manifest-path crates/bench/compare/Cargo.toml \
  cost_of_exact_solving -- --ignored --nocapture --test-threads=1
```

Median milliseconds for the whole sample on one pinned CPU, Rust 1.100.1 at optimization level 3, after one warm-up and eight alternating pairs. The earlier solver used the same bitboard operations. It sorted by generating reply masks during comparisons, searched the final passes recursively, and stored no bounds between branches. All signatures matched.

| Empty Squares | Positions | Earlier | Current |
|---:|---:|---:|---:|
| 7 | 2,048 | 48.37 | 21.57 |
| 9 | 1,024 | 201.85 | 50.59 |
| 11 | 640 | 704.91 | 166.76 |
| 13 | 128 | 909.51 | 176.83 |
| 14 | 64 | 1,283.05 | 237.54 |

The [published panel](../../crates/bench/measurements/index.md#othello) contains 11,838 legal moves across 1,600 positions. The [Rust tests](../../crates/bench/compare/src/othello/solver_tests.rs) compare every legal action in small endgames with exhaustive minimax. An [independent OpenSpiel check](../paired-benchmarks.md#endgames) verified 481 action values in the panel.

## Generating a Panel

The [sampler](../../crates/bench/compare/src/positions.rs) retains the first positions **by input index** where the exact values differ. Workers claim consecutive indices from a counter. Once enough positions qualify they finish all outstanding indices and sort the successful ones. This keeps slower positions in their original place. One worker takes a sequential path. The `panel` command uses its requested worker limit for both generation and search.

The earlier implementation spawned workers repeatedly in batches of eight candidates per worker. It built a legal list for each random move. We compared both generators using the new solver on four pinned CPUs with seed 20261219. Median milliseconds include generation, filtering, and JSON serialization over eight pairs after one warm-up. The serialized positions matched in every pair.

| Empty Squares | Retained Positions | Earlier | Current |
|---:|---:|---:|---:|
| 10 | 8 | 1.45 | 1.20 |
| 11 | 80 | 19.43 | 12.31 |
| 11 | 512 | 128.24 | 75.51 |
| 14 | 40 | 118.93 | 85.48 |

## Run Independent Trees

The [native runner](../../crates/device/examples/othello.rs) uses `arbolearn_device::Recurrent` with [one Rust transition function](../../crates/device/examples/othello/model.rs) for CPU and CUDA. The default 65 slots are the board squares in row order and a pass. Each prediction holds values in Black and White coordinates. A playout draws an integer rank among legal squares. The stream depends on the seed, row and visit, so changing the worker count preserves each draw.

```sh
cargo run --release --manifest-path crates/bench/compare/Cargo.toml -- positions target/midgames 0
cargo build --release --manifest-path crates/device/Cargo.toml --example othello
runner=crates/device/target/release/examples/othello
"$runner" target/midgames --batch 128 --budget 128 --workers 4 --rollout --repeat 7
python3 -S crates/bench/compare/python/device_bench.py timing cpu target/midgames \
  --backend native --runner "$runner" --batch 128 --budget 128 --workers 4 --rollout --repeat 7
```

For a GPU build, add `--features cuda` to the build command and replace `--workers 4` with `--cuda 0` on the binary. In the Python command use `gpu` and omit `--workers 4`. Both commands accept `--transform gumbel` to use the range of completed values. The default estimates the scale from prediction errors. Both use a shortlist of at most 16 and zero root noise.

Twenty positions with 40 empty squares repeat in order for larger batches. Omit `--rollout` for a zero estimate at live leaves. Terminal leaves always report the outcome. A full board, elimination or two consecutive passes ends play as in Pgx. Use `--two-passes` to keep forced passes after a full board or elimination.

Use `--compact` on either native command to rank the legal placements at each node in ascending square order. If the player must pass, slot zero is the pass. The width is the largest number of empty squares across the starting boards, with a minimum of one. No play can increase that number. The test panel therefore needs 40 slots. Both timers include converting the chosen ranks back to board squares. The warm-up checks them against the ordinary 65-slot CPU search. This encoding depends on the local board. To train a network with fixed action IDs, map any policy labels back to squares too.

The native runner warms each case once. It compares the returned actions with a full CPU report and checks the visit count in each reference tree. Timed calls check legality after the timer stops. Each call uses a fresh seed. The first timer measures search and the transfer of actions to the host after preparing the model. The second starts before root evaluation, packing, and any GPU upload. Both exclude reading the histories. With `--memory` the CPU reports storage for retained trees. CUDA reports allocated tree and state buffers. Neither measures peak memory.

### Measure the Cost of Action Slots

Use `--compare-slots` in place of `--compact` to time both layouts. The runner alternates the order and compares every action on each seed. In the example below replace `--workers 4` with `--cuda 0` for the CUDA build. Omit `--rollout` to measure constant estimates.

```sh
"$runner" target/midgames --batch 1024 --budget 64 --workers 4 \
  --rollout --compare-slots --memory --repeat 10
```

Median milliseconds per batch **including setup** on an Arm server and [HW5](../../crates/bench/measurements/hardware.md). Each cell shows 65 slots followed by 40. Both used Rust 1.100.1 in release mode with the standard transform and Pgx termination. The runner checked the warm-up and all ten pairs for every row. The actions matched throughout.

| Roots × Visits | Leaf Estimate | Arm, One Worker | Arm, Four Workers | HW5 |
|---|---|---:|---:|---:|
| 20 × 800 | Constant | 61.02 → 39.25 | 22.60 → 14.64 | 672.44 → 354.88 |
| 20 × 800 | Playout | 114.53 → 83.19 | 41.61 → 30.42 | 1,262.67 → 682.90 |
| 128 × 128 | Constant | 42.86 → 28.67 | 18.71 → 13.44 | 78.97 → 43.07 |
| 128 × 128 | Playout | 79.98 → 63.13 | 32.58 → 26.49 | 135.64 → 73.71 |
| 1,024 × 64 | Constant | 141.91 → 95.35 | 59.55 → 38.57 | 42.35 → 23.70 |
| 1,024 × 64 | Playout | 283.52 → 227.93 | 104.67 → 82.79 | 74.72 → 41.65 |
| 2,048 × 32 | Constant | 127.96 → 85.38 | 52.00 → 37.62 | 35.42 → 18.50 |
| 2,048 × 32 | Playout | 255.99 → 211.27 | 96.09 → 80.17 | 46.14 → 31.41 |

At 128 × 128, HW5 tree and cached state buffers fell from 14,860,800 to 9,907,200 bytes. Each node saves one four-byte link and one eight-byte prior per omitted slot. The cost of recovering a square from its rank was smaller than the saving from scanning and storing fewer slots. HW5 assigns one thread per tree for this model. At just 20 roots, even the single CPU worker finished sooner. More roots allow the GPU to work on more games at once.

An earlier run with separate processes gave 44.83 ms for 65 slots and 47.67 ms for 40 at 1,024 × 64 with constant estimates. The slowdown did not recur in any of the ten alternating pairs. The two independent medians alone do not identify its cause.

### Compare Actions Returned to the Host

Run [the Python driver](../../crates/bench/compare/python/device_bench.py) on the same midgames with the [JAX comparison packages](../design/accelerator.md#compare-with-mctx). For example, omit `--rollout` for the constant evaluator.

```sh
python3 crates/bench/compare/python/device_bench.py timing gpu target/midgames \
  --batch 1024 --budget 64 --rollout --repeat 7 --memory
```

These are warm median milliseconds on the same HW5. Each timer ends when actions reach the host. The Rust column repeats the 40-slot measurements above, including host root evaluation, packing, uploads, and action decoding. JAX 0.11.1 starts with Pgx states and the random key on the device. The driver alternates `arbolearn_jax` and `mctx` for seven measured pairs after a warm-up. Use the `to host` line in its output.

| Roots × Visits | Leaf Estimate | Rust CUDA | `arbolearn_jax` | `mctx` |
|---|---|---:|---:|---:|
| 20 × 800 | Constant | 354.88 | 514.37 | 1,052.86 |
| 20 × 800 | Playout | 682.90 | 11,298.61 | 14,748.71 |
| 128 × 128 | Constant | 43.07 | 74.09 | 145.22 |
| 128 × 128 | Playout | 73.71 | 1,729.67 | 1,992.57 |
| 1,024 × 64 | Constant | 23.70 | 55.35 | 153.99 |
| 1,024 × 64 | Playout | 41.65 | 775.47 | 1,188.35 |
| 2,048 × 32 | Constant | 18.50 | 53.54 | 74.75 |
| 2,048 × 32 | Playout | 31.41 | 512.30 | 591.05 |

For constant estimates at 20 × 800 and 128 × 128, `arbolearn_jax` was faster than the 65-slot Rust search. Changing just the native slot layout reversed both comparisons. For the 20-root batch, the four-worker Arm run above finished in 14.64 ms with constant values and 30.42 ms with playouts. HW5 had only 20 independent trees to process at once.

The benchmarks check legal actions and match the positions, visit budgets, and termination rule. The Rust search uses double precision and local action ranks. Both Pgx runs use single precision and 65 slots. The sampling streams differ across languages and `mctx` uses a different policy. Treat these timings as costs for this workload. For numerical agreement use [the search reference](../design/accelerator.md#check-against-rust). The compiler estimate of temporary memory for JAX and the tree buffers reported by Rust cover different allocations.

### Keep Board Indices at the Model Boundary

The [board model](../../crates/device/examples/othello/model.rs) keeps two `u64` bitboards and one tag per state. That uses 24 bytes in place of the previous 40. The [recurrent kernel](../../crates/device/src/kernel/model/slots.rs) keeps the original action order. If legal actions occupy at most half the row it can reuse unused prior slots for the reverse mapping, which is needed only on expansion. Root outputs and callback cache keys keep the model's original indices. [Shifted-action tests](../../crates/device/tests/callback/span.rs) compare both paths to a table under tracking, UCT and PUCT, including chance nodes, legal zero priors, and incomplete trees.

This panel repeats the same 20 midgames to fill 128 rows, each with 128 visits. Both timers return legal actions to the host. Rust includes setup. The first number is warm median latency, the second is nearest-rank P95 in milliseconds. The CPU is one [HW9](../../crates/bench/measurements/hardware.md) core. Both JAX runs use 0.12.2, Pgx 2.6.0 and Mctx 0.0.71. CPU runs use 61 Rust and 41 Python trials. HW5 uses 53 Rust and 65 Python trials.

| Device | Estimate | Rust 65 | Rust 40 | `arbolearn_jax` | `mctx` |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU | Constant | 20.00 / 21.69 | 14.12 / 15.82 | 72.05 / 119.90 | 672.37 / 879.65 |
| CPU | Playout | 53.28 / 80.02 | 47.83 / 72.61 | 2,338.64 / 2,746.57 | 4,300.21 / 4,781.45 |
| HW5 | Constant | 29.93 / 30.94 | 24.19 / 25.03 | 80.81 / 114.13 | 151.72 / 180.86 |
| HW5 | Playout | 57.84 / 59.98 | 51.59 / 53.81 | 1,573.37 / 3,005.06 | 1,790.87 / 3,177.57 |

HW5 table uses the first packed run. A second run after the previous binary measured 29.83 / 41.80 and 57.99 / 60.52 ms with 65 slots. The intervening binary with just prefix pruning took 84.04 / 86.36 and 207.27 / 213.68 ms. Each pair of layouts returned the same actions on every seed. Rust and JAX use different random streams, so the cross-language playout comparison covers latency and legality only.

For the CPU, 24 alternating rounds of three trials per binary reduced the median 65-slot time from 26.67 to 19.43 ms with constant leaves and 61.34 to 51.50 ms with playouts. With 40 slots the legal actions already form a prefix. The corresponding times were 14.09 to 14.04 ms and 45.97 to 46.02 ms. HW5 tree plus cached states occupied 14,596,608 and 9,643,008 bytes respectively for 65 and 40 slots. JAX reports a temporary storage estimate from its compiler. These quantities cover different buffers.

```sh
cargo run --release --locked --manifest-path crates/device/Cargo.toml --example othello -- \
  target/midgames --batch 128 --budget 128 --memory --compare-slots --repeat 61
python3 crates/bench/compare/python/device_bench.py timing cpu target/midgames \
  --batch 128 --budget 128 --memory --repeat 41
```

For the second estimate append `--rollout` to each command. For CUDA pass `--features cuda` to Cargo and `--cuda 0` to the executable, and use `gpu` in the Python command.

### Check the Same Playouts

HW5 and the CPU originally disagreed on one action at 128 roots and 128 visits. The first split in that tree was at visit 33 of row 124, counting rows from zero. The trees had used the same transitions and outcomes until then. CUDA could fuse the multiplication of a value gap and its scale with the addition of log prior. Separate rounding left a tie. That changed a survivor and sent the same stream of subsequent samples down a different branch.

The first fix rounded the scaled gap before adding log prior. At that revision every expanded parent, slot and leaf outcome agreed for seeds 0 through 2 at 128 × 128 and seeds 0 and 1 at 1,024 × 64.

The [current standardized ranking](../../crates/device/src/kernel/halving.rs) applies a fused multiply-add to the stored Q and base. It checks rounded ties before using edge order. In the [single-tree regression](../../crates/device/examples/othello/checks.rs), the earlier separately rounded, leader-relative formula tied seven scores with Q near −1/3. The current rule keeps slots 2, 3, 45, 46, and 50 at the first cut. CPU and A16 CUDA agree on all 65 visit counts and select 46. Slots 45 and 46 each have 43 visits, with CPU returns totaling −8 and −6. This test checks the root result. Other models can still produce different decisions near a tie, especially with different prediction precision.
