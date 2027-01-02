# Reusing Projections When Replay Changes

**On Late, preserving the usable prefix covered 372 of 384 updates.** Keep the first-row check experimental. Checking the first input for repetition before indexing did little more there. Across six workloads the check never reached the required speed advantage over a policy chosen on separate data. It caused a material slowdown on the workload with distinct inputs inside each batch and repeated inputs across batches.

The [earlier study](../repetition/README.md) measured early abandonment and complete reuse. Here each fit uses twelve blocks of 32 Double DQN updates on FrozenLake. Each feature table holds at most one batch of distinct inputs. Call the original CPU training path **Cursor**. **Block** tries to index 32 updates and abandons the whole table on overflow. **Short** tries groups of eight. **Prefix** keeps the complete updates before a miss, takes the missed update through Cursor, and tries again. **Guard** adds one test before starting a prefix. If the first current input never repeats among the remaining current rows, it uses Cursor for one update and tries again.

## Paired Fit Times

Each entry is the median of 72 paired ratios of reference time to Guard time with simultaneous sign intervals in brackets. A ratio above one favors Guard. The [registered rule](protocol.md) requires both limits, both panel medians, and both order medians above 1.05 for a material advantage. The confidence family covers 24 method comparisons and six repeat controls at a combined error bound below 5%, assuming independent signs around common medians. The [selection](../../../../measurements/samples.md) (`selection.tsv`) used six development and six validation seeds to choose one reference per workload before either blind panel.

| Workload | Selected | Cursor / Guard | Block / Guard | Short / Guard | Prefix / Guard |
|---|---|---|---|---|---|
| Focus | Prefix | 1.271 [1.262, 1.277] | 0.996 [0.990, 1.007] | 1.008 [1.000, 1.017] | 0.998 [0.992, 1.005] |
| Small | Cursor | 0.993 [0.989, 0.998] | 1.001 [0.993, 1.009] | 1.018 [1.008, 1.028] | 1.097 [1.091, 1.102] |
| Late | Prefix | 1.249 [1.239, 1.258] | 1.333 [1.323, 1.338] | 1.086 [1.082, 1.091] | 1.000 [0.991, 1.008] |
| Switch | Short | 1.157 [1.141, 1.169] | 1.095 [1.077, 1.110] | 1.034 [1.028, 1.036] | 1.062 [1.052, 1.070] |
| Unique | Block | 0.993 [0.988, 1.000] | 0.938 [0.930, 0.945] | 0.953 [0.947, 0.964] | 0.940 [0.933, 0.945] |
| Burst | Cursor | 0.986 [0.981, 0.991] | 0.994 [0.989, 1.000] | 1.022 [1.018, 1.027] | 1.001 [0.995, 1.007] |

The [full comparison](../../../../measurements/samples.md) (`summary.tsv`) places five of the six selected comparisons inside the practical band from 20/21 to 1.05. Unique lost against the selected Block reference and against Prefix. The Short comparison there remained unresolved. Guard and Prefix differ only in the first-row test. Their comparison favors Guard on Small and Switch, favors Prefix on Unique, and remains inside the practical band elsewhere.

## What Changed the Cost?

Three workloads retain the sampled observations. **Focus** shifts which states supply the 22 training rows every eight updates. All 11 live features can fit despite the changing frequencies. Guard and the selected Prefix reference took median times of 9.85 and 9.81 ms. **Small** uses ten rows and omits a different state on each update. Guard always bypassed the index. Prefix incurred a median of 248 overflows. At 7.83 ms, Guard stayed close to the 7.78 ms Cursor.

**Unique** exposes the main failure. It uses each live state exactly once per update. The first row has no duplicate within that update, but the same 11 features occur again on every update and on live successors. Guard skipped all 384 updates. Block indexed them all. The estimated forward multiply count was 25.68 million for Guard and 11.40 million for Block. Guard took longer in 71 of 72 blind pairs. In its [worst case](../../../../measurements/samples.md) (`cases.tsv`) against Block, panel B trial 6, training took 8.53 ms versus 7.68 ms.

Individual method times below are separate medians. The registered paired comparisons concern Guard and the repeat control. In particular, we have no paired interval for Prefix against Block. Their relative costs can reverse. On Small, the two medians were 8.56 and 7.84 ms, respectively. On Burst they were 12.89 and 12.84 ms.

Three stress tests change one input coordinate while preserving the underlying transitions, rewards, and legal actions.

- **Late** introduces a twenty-third feature on the very last lookup of each block. Block discarded every lookup and then recomputed all projections. Prefix retained 31 updates per block. Median total times for Block, Short, Prefix, and Guard were 13.52, 11.06, 10.15, and 10.17 ms. Both Prefix and Guard spent about 0.88 ms on lookup and preparation of projection tables.
- **Switch** mixes repeated and distinct observations in both directions. Guard cut the median number of table attempts from 130 to 12 relative to Prefix. Median lookup time fell from 1.28 to 0.64 ms. The median forward multiply counts stayed close at 24.21 million for Prefix and 24.27 million for Guard. Guard took longer than Short on three of 72 draws. Aggregate times cannot separate the two directions of change.
- **Burst** changes every feature at each update while retaining two current rows per state. Guard always attempted the index and filled it in two updates. The third overflowed. It kept 264 updates, reducing forward multiplies from 51.38 to 38.45 million. With 120 misses and 137 target refreshes per fit, Guard took 12.88 ms against Cursor at 12.70 ms. An additional [synthetic test](reuse.rs) covers a match followed by overflow in the very first update. That case has no separate timing estimate.

## Accounting and Limits

The [cost table](../../../../measurements/samples.md) (`costs.tsv`) covers packing, grouping, lookup, checks, training, target changes, final export, and destruction. The lookup timer includes the guard and scratch allocation. More segments also incur more clock calls. The table reports separate medians, so the columns need not add to the total. Peak active projection payload reached 30,688 bytes, including absolute offsets and excluding transient hash storage and spare capacity. Estimating forward multiplies omits gradient work, Adam, memory movement, and all table operations.

The [panel totals](../../../../measurements/samples.md) (`checks.tsv`) cover 84 independent seed processes. Measured training included 3,528 fits with 1,354,752 updates. An equal number of warmup fits preceded measurement. The four panel timers totaled 125.47 seconds including process launches, warming, and per-process checks. Measured fits totaled 37.22 seconds. Of these, interrupted fits accounted for 5.21 seconds across all panels. Development and validation took 17.87 seconds on the panel clocks, including 5.31 seconds of measured fits. Training the four policy candidates for selection accounted for 3.05 seconds of those 5.31. The fit clocks exclude shared input generation, row selection, initial weights, comparisons after training, file operations, and independent verification.

No blind Guard fit took more than 1.25 times its comparator. The [repeat controls](../../../../measurements/samples.md) (`controls.tsv`) met all median, order, and resolution checks. The `quiet` column records these checks. It permits median inference even on Unique, where a single Cursor versus repeated Cursor spike of 1.408 separately rules out deployment. Relative order changed the control medians by up to 1.5%. The timing design balanced preceding arms and positions. Host drift and a fixed code layout can still affect the comparison.

All fits agreed within each workload and seed on every loss, online and target weights, optimizer state, exported models, and greedy decisions. Guard completed 1,512 in-memory restarts, rebuilding its projection table after resuming. This checks the existing CPU cursor within a process. Shared numerical kernels can still have common errors. The [independent sampler](model.py) verified packed replay bytes and work counts for every seed. Separate tests compared activations, gradients, and targets through the final miss. The two blind panels vary samples and initializations on one task with fixed dynamics.

Measurements used one pinned Linux AArch64 CPU ([HW1](../../../../measurements/hardware.md)), one training thread, Python 3.14.4, Rust 1.101.0, Cargo 1.101.0, cargo-zigbuild 0.24.0, and Zig 0.17.1 at release optimization level 3. The governor was unavailable at every check. The maximum observed one-minute load was 1.03 rounded up and CPU pressure reached 2.47%. Both Arm and x86-64 passed the five synthetic Rust cases. Performance claims apply only to the Arm run.

A useful next test would compare the first row with inputs from the preceding update. That check alone can fail on Small. The first state can repeat across updates, yet a live successor can introduce the omitted eleventh state immediately and overflow the table. Measure the cost of checking successor coverage and test both directions of change separately. See [reproduction instructions](reproduce.md) for source checks, the archived comparison, and independent training.
