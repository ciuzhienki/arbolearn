# Sharing Rollout Suffixes During Sequential Halving

**Both native tasks passed the CPU screen at both budgets.** On a slippery cliff, sharing the future after an exact meeting saved about half the simulated steps. On a frozen lake it saved about 44%. The gain depended on common random inputs. With separate streams, the complete method took about 19% to 22% longer than serial execution. Against an executor that already advances by depth, the increase was about 6% to 8%. Each percentage uses the median paired time ratio.

Keep this as an experimental execution option for simulators that can certify equivalent futures. The two static grids expose all changing environment state through the cell and random stream. The trait cannot certify that a new simulator does so. Hidden inventory or a moving obstacle would invalidate the current equality check. The existing [sampled root](../../../../../../src/sampled/_schedule/halving/batch.rs) already accepts the complete results. Search defaults, policy targets, and public interfaces stay unchanged.

## Independent Validation

The [protocol](protocol.md) required a development saving of at least 10% at both budgets in at least one task. Both qualified in 16 x86-64 blocks. The [selection](../../../../measurements/samples.md) (`selection.json`) fixed their action tables before opening 96 fresh AArch64 blocks. These are new random draws on two known tasks. The 96 snapshots per task included 17 distinct cliff cells and six lake cells.

Each root tries all four first actions, retains two, and submits 32 or 129 complete episodes. Plain runs one trajectory at a time. Wave advances each group by depth. Join uses the same order as Wave and reuses complete suffixes. [Paired block medians](../../../../measurements/samples.md) (`contrast.tsv`) use the median of five warm times per executor. Intervals use sorted positions 34 and 63, with endpoints rounded outwards here. A ratio below one favors Join.

| Task | Budget | Steps Saved | Join / Plain | Join / Wave |
| --- | --- | --- | --- | --- |
| Cliff | 32 | 50.24% [47.55, 53.26] | 0.560 [0.532, 0.590] | 0.577 [0.548, 0.606] |
| Cliff | 129 | 49.50% [46.42, 52.16] | 0.568 [0.542, 0.598] | 0.588 [0.562, 0.611] |
| Lake | 32 | 44.07% [41.25, 47.16] | 0.643 [0.600, 0.674] | 0.637 [0.598, 0.660] |
| Lake | 129 | 44.58% [41.06, 47.41] | 0.629 [0.603, 0.665] | 0.624 [0.597, 0.656] |

The 12 intervals have simultaneous coverage of at least 95% for independent blocks with a common median per contrast. Timing intervals are conditional diagnostics because load can persist across blocks. Every lower saving bound exceeded 20%. Both upper time ratios were below 0.90 in every cell. Pooling steps across blocks gives savings of 48.92% and 48.30% on Cliff and 44.44% and 43.56% on Lake. [Median decision latency](../../../../measurements/samples.md) (`work.tsv`) fell from 216 to 121 microseconds and from 888 to 499 on Cliff. It fell from 74 to 47 and from 306 to 189 on Lake. Ratios of summed decision times to Plain were 0.574 and 0.580 on Cliff, 0.637 and 0.639 on Lake. Each sum uses one median per decision.

## Evidence and Failures

All three executions agreed on all 384 validation decisions and every one of their 30,912 logical episodes. The [worker](main.rs) checked each return, failure mask, number of start visits, final cell, end flag, length, and all four final generator words. It also checked the entire `Finalists` result and the bit patterns of every mean and probability. At budget 129 the lone extra episode counts in the observed mean. The paired estimator compares survivors over their 48 shared draws. The largest [absolute correction](../../../../measurements/samples.md) (`evidence.tsv`) was 2.98 on Cliff and 0.018 on Lake. Ignoring the correction would have changed four and ten choices respectively. This last comparison is descriptive.

The [risk table](../../../../measurements/samples.md) (`risk.tsv`) separates initial equal coverage from all visits. Extra visits depend on survival. Counts include correlated arms and overlapping draws across budgets. The two budgets together incurred 1,432 falls in the cliff simulations. All occurred on the first transition. The [frozen controller](../../../../measurements/samples.md) (`actors.json`) chooses north above the ten cliff tiles and west at the reset cell, excluding a later fall. A separate [fixture](tests.rs) forces repeated falls with a different policy. Lake had 3,715 hole entries and 1,642 timeouts. These are logical outcomes. Reusing their computation changed no safety evidence.

Budget zero labels a control outside halving. It keeps all four arms throughout, so these time ratios apply to that schedule. None of its 6,144 episodes shared a suffix. Join took 1.192 and 1.218 times as long as Plain on Cliff and Lake. Against Wave the ratios were 1.063 and 1.077. Independent noise should bypass matching.

## Why Sharing Helps

For each draw, count the distinct active state, action, and generator tuples at each depth. The [independent interpreter](oracle.py) reconstructs these sets, including the exact quantile boundaries for slips. The [native executor](grid.rs) instead links equivalent live lanes. It subtracts a representative's incurred reward and start visits and later adds the complete totals. Two exclusive OR operations cancel that representative's earlier failure bits. Later failures occupy disjoint bits. Links always point to earlier lanes.

A shared suffix forces identical lengths, final cells, end flags, and final random streams. The [endpoint bound](summary.py) counts one distinct first step per arm and at least one copy of each remaining length per distinct ending. The approximate ceilings for aggregate savings are 53.0% and 52.5% for Cliff and 49.9% and 49.0% for Lake. Join captured 89% to 92% of this ceiling. It saved 56% to 61% before elimination and 32% to 37% afterwards. The longest path within each draw was unchanged. The equivalent lane count describes parallel work available at each depth. No GPU speedup follows.

Here the simulator supports exact cloning. Every match uses a complete state, a fixed controller without memory, an aligned horizon, and matching random streams. In another model a visible observation can omit hidden state. A controller can retain its own history. The current implementation relies on integral rewards, bounded totals, and at most 256 failure bits per trajectory. The validation falls did not exercise a second mask word. Floating point offsets can alter rounding. Keep separate evaluations whenever full equality is unknown.

## Reproduction

The [ledger](../../../../measurements/samples.md) (`runs.tsv`) charges 48,253,089 validation transitions including training, snapshots, controls, and all timing passes. Independent reconstruction adds 3,075,474 steps. It starts from the stored controller tables. Native reruns also train the controllers. The collector records child peak memory, which includes memory inherited at process startup. Development and validation timings belong to separate processors.

Use the frozen Linux checkout, Rust, and standard-library Python 3.11 or later. The [build record](../../../../measurements/samples.md) (`freeze.json`) includes both compiler recipes. The linker for the measured AArch64 worker used Zig. Native replay needs no cross compiler.

```bash
q=crates/bench/compare/compute/parallel/rejoin
python3 -BS "$q/test_rejoin.py"
mkdir -p archives/lab
d=$(mktemp -d "$PWD/archives/lab/rejoin-repeat.XXXXXXXX")
python3 -BS "$q/build.py" --work "$d" --check
python3 -BS "$q/review.py" --records "$d/replay" --repeat "$d/worker"
```

Native x86-64 replay reproduced both [decision digests](../../../../measurements/samples.md) (`decisions.json`), including the AArch64 results. It does not reproduce timings. To verify the complete measurement archive run `python3 -BS "$q/review.py" --records DIR` with the four extracted files. This checks every trajectory, the timing summaries, and the [file hashes](records.sha256). Missing data fails the check.
