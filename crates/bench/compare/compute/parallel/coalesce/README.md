# Reusing Shared Rollout Suffixes

**Merging identical rollout suffixes reduced CPU latency while preserving all eight action costs and shortfall counts on this task.** Prefer complete reuse for the next test. Stopping saved a little more work and lost absolute evidence. This is an execution result for one simulator with common random inputs. It does not change the default search or establish a GPU benefit.

## Validation

The [protocol](protocol.md) opened validation after complete reuse saved more than 10% of development transitions. Validation used 128 fresh independent blocks in the same task. Each block paired two widths, two shock rates, and two equivalent ticket layouts. All five methods agreed on every first action in 1,024 comparisons. The [independent replay](audit.py) reconstructed 20,480 scenarios, reusing storage helpers for random draws, feedback, and scoring. It checked every arm, event count, and group size against the traces.

The [paired results](../../../../measurements/samples.md) (`contrast.tsv`) give medians of block ratios. Each ratio uses sums over the four rate and layout conditions. The last column divides sums of all decision times, using each decision's median of five trials. These descriptive ratios also use Plain as denominator. Intervals cover 16 quantities simultaneously under independent blocks. The order statistic positions are 47 and 82 after sorting each quantity. Timings are descriptive because machine load can persist across blocks.

| Width | Executor | Transitions Saved | Time Ratio | Aggregate |
| --- | --- | --- | --- | --- |
| 8 | Scan | 43.83% [43.06, 44.26] | 0.759 [0.737, 0.791] | 0.781 |
| 8 | Dense | 43.83% [43.06, 44.26] | 0.606 [0.589, 0.628] | 0.624 |
| 8 | ScanStop | 45.18% [44.07, 45.79] | 0.728 [0.706, 0.757] | 0.746 |
| 8 | DenseStop | 45.18% [44.07, 45.79] | 0.586 [0.569, 0.609] | 0.605 |
| 32 | Scan | 43.88% [43.19, 44.42] | 0.785 [0.771, 0.813] | 0.802 |
| 32 | Dense | 43.88% [43.19, 44.42] | 0.617 [0.602, 0.635] | 0.629 |
| 32 | ScanStop | 45.30% [44.52, 45.87] | 0.753 [0.736, 0.776] | 0.767 |
| 32 | DenseStop | 45.30% [44.52, 45.87] | 0.589 [0.577, 0.617] | 0.610 |

All passed both screens against scalar Plain. Plain runs one trajectory at a time. Reuse advances by depth, so this comparison includes the change in order. Dense has the lower measured ratio among the two complete designs. There is no separate test between them. Median decision latency went from 36.80 to 21.95 microseconds at width eight and from 148.53 to 89.66 at width 32. These are warm wall times on one [HW4](../../../../measurements/hardware.md) thread with the power saving governor. Times exclude private ticket mapping setup and communication. Depending on rate and width, Plain slowed about 11% to 19% from development to validation.

The [total work](../../../../measurements/samples.md) (`work.tsv`) reduction for complete reuse was 42.75% and 42.77% across all decisions. It processed 450,209 and 1,800,396 transitions. Stopping at a common suffix affected 2,117 of 4,096 scenarios and 8,357 of 16,384. Most of its savings came late. It added about 1.4 percentage points to aggregate savings. DenseStop's time saving against Dense was about 3% without an interval. Zero in `break_even_ns` means no observed net overhead. The [longest dependency](../../../../measurements/samples.md) (`depth.tsv`) still averaged almost 24 rounds. At width 32 the mean active rows for Dense fell from 256 to about 51 by the last step. These are potential batch sizes. The worker runs scenarios serially.

The [exact policy scores](../../../../measurements/samples.md) (`quality.tsv`) apply to the identical first decisions under a common continuation. Even with exact execution, the worst expected regret reached 142.15 at width eight. Sharing a simulated failure across several arms can lower the number of physical events while preserving logical counts. The layouts share roots. No safety or equal-time quality gain follows.

## Why the Costs Agree

Fix a scenario and a depth. Two arms with the same complete state, the same deterministic feedback, and the same remaining random inputs under the same model must have the same future. Write Aᵢ and Aⱼ for their incurred costs, F for that future, and Yᵢ and Yⱼ for their complete costs. Then `Yᵢ = Yⱼ + (Aᵢ − Aⱼ)`. This also holds for the number of hours with a shortfall. Store the offset when i joins j. Each link points to a lower slot, so resolving offsets in increasing order gives every complete result. The [executor](roll.rs) uses integer arithmetic within range.

Scan checks the representatives in order. Dense indexes the 512 possible states at a fixed hour by charge, previous output, and weather. A tag contains scenario and depth. Its largest index is 768 before shifting three bits. Indexing assumes charge 0 to 31, output 0 to 7, and binary weather. The eight arms share the same hour at each depth. A fresh table per decision keeps model versions and ticket mappings apart. The first actions differ, so the previous output prevents immediate merging. Later identical actions can bring charges together at a clamp. Without bounds, `x′ = x + action + noise` with equal future actions and shared noise preserves every initial difference. Lookup then costs time with no reuse. They share more than [one prediction](../sharing/README.md) because the remaining inputs also agree.

## Where Stopping Works

With one surviving group, the remaining cost is a common shift across the eight costs in this scenario. Under equal allocation and the same weights for every arm, summing these shifts over scenarios gives another common shift. This preserves every action difference and the first minimizer. Use complete results whenever absolute values or risks are needed. Stopped rows have the same type as full rows here. Never submit them as full evidence. With costs `[0, 10]` for one arm and `[1, 11]` for another, omitting ten from both second entries preserves differences but erases both variances. A shared future shortfall can erase a difference in whether any occurred. Neither technique creates independent observations.

The [boundary tests](test_coalesce.py) show why the key must include the future random stream, chance order, hidden history affecting rewards, and distribution version. Different discounts can give the same residual different coefficients. Nonlinear objectives also matter. For two actions with respective scenario costs `[0, 2]` and `[1, 0]`, minimizing the worst cost picks the second action. Adding ten to both actions in the first scenario reverses that decision, while the mean still favors the second. Floating-point rounding can break equality near a tie even with equal discounts.

## Existing Interface

The [library](../../../../../../src/sampled/_schedule/halving/batch.rs) already accepts batches of returns. A Rust test uses `HalvingRequest::scenario_seeds` at one root with 32 scenarios and all eight finalists. It covers Dense without elimination. It submits one reward per action and seed through `HalvingRoot::submit`. Full reuse preserves the entire result in that fixture. The stopped comparison checks the chosen action only. It cannot supply unchanged training labels. The benchmark measures the [storage](../storage/README.md) executors directly. Keep reuse in the simulator pending tests with elimination and a depth-ordered baseline.

## Distribution Access and Cost

The [offline reference](../../../../measurements/samples.md) (`exact.tsv`) knows the distribution. A cold query with a cache of reachable states averaged 24,118 weighted branches and about 684 microseconds. Building all 512 root rows for a fixed initial hour and rate cost 98,304 branches and about 1.5 milliseconds. [Amortization estimates](../../../../measurements/samples.md) (`amortize.tsv`) put the time crossover against Dense at 64 or 65 such roots for width eight and 16 for width 32. This assumes warm shuffled lookups including selection, the same continuation, and no model changes. Balanced demand over four hours and both rates needs roughly eight times as many queries. Estimated laws cost extra calibration. These are time crossovers only. `roots_steps` compares weighted branches to simulator calls. The floating point calculation agreed with exact expected costs to within `1e-8`. It does not produce the sampled trajectories or risk evidence.

The [run ledger](../../../../measurements/samples.md) (`runs.tsv`) charges 76,930,272 online steps and 41,763,840 reference branches for validation including repeats. Independent Python reconstruction cost 3,932,160 more transitions. One pass of the exact integer scorer evaluates 786,432 branches across all states and both rates. The dense index occupies 1,024 bytes beyond the 256-byte group structure. Both designs also use a 96-byte scenario tape and 264-byte result rows. These component sizes exclude stack and verification buffers. The validation worker reported a peak of 2,492 KiB. The child process high water mark also includes memory inherited before program startup.

## Reproduction

Use a Linux checkout matching the frozen sources. The Python tests use only the standard library and no records.

```bash
p=crates/bench/compare/compute/parallel/coalesce
python3 -BS "$p/test_coalesce.py"
mkdir -p archives/lab
d=$(mktemp -d "$PWD/archives/lab/coalesce-repeat.XXXXXXXX")
python3 -BS "$p/build.py" --work "$d"
python3 -BS "$p/review.py" --records "$d/replay" --repeat "$d/worker"
```

Add `--check` to the build for Rust tests and linting. The measured build reused the existing search library for random number generation. The standalone build uses `rustc` directly. A repeat cannot reproduce timing claims. It checks deterministic decisions, trajectory totals, work counts, offline reference values, and summaries independent of timing. For archive verification run `python3 -BS "$p/review.py" --records DIR` with the extracted records. This additionally checks the stored timings and hashes. Missing data fails this check.
