# Reproducing a Skill Decision With Fewer Rollouts

The [previous study](../option-work/) changed the validation draws to save work. This [protocol](protocol.md) fixes the draws, counts, and tie order. The bounded procedure returned the same controller as a complete call to [Skills::discover_validated](../../../../src/rl/options/_skills/_validation.rs) on all **512 fits**. It saved **34.58% of validation steps**. It also reproduced a harmful choice.

## Results

The [first](../../../../crates/bench/measurements/index.md#general-option-certificates) and [second](../../../../crates/bench/measurements/index.md#general-option-certificates) panels each cover 32 new training seeds per task. Of 512 fits, 65 produced no skill, 232 produced one, and 215 produced two distinct proposals. Each nonempty fit used 256 paired starts. U plays uniform primitives. O uses the ordinary split. K excludes entrances from closed walks when it detects junctions. O and K get separate halves when both compete. The largest mean gain wins, with ties going to U, then O, then K.

| Procedure | CSV Prefix | Rollouts | Physical Steps | Saved |
| --- | --- | ---: | ---: | ---: |
| Complete paired evaluation | `full` | 228,864 | 7,052,637 | 0% |
| Skip candidates with no legal start | `skip` | 194,448 | 5,676,384 | 19.51% |
| Bound pairs before either rollout | `pair` | 215,222 | 6,629,706 | 6.00% |
| Bound pairs and skip when U reveals no start | `early` | 181,559 | 5,281,365 | 25.12% |
| Run U first and bound each gain | `known` | 180,370 | 5,978,756 | 15.23% |
| Run U first and fix gains with no start at zero | `cert` | 145,602 | 4,613,967 | 34.58% |
| Reveal candidates in reverse order within each sample | `reverse` | 145,934 | 4,615,131 | 34.56% |

The [Rust experiment](../../../../crates/bench/compare/options/selection/settled/mod.rs) ran `cert` first and froze its choice. It then ran `full` from scratch. The [audit](../../../../crates/bench/compare/options/selection/settled/audit.rs) checked all bounds, replayed the other schedules, and matched every winner. The table charges only requested rollouts for each schedule. The experiment paid for both live runs plus the common teacher. Step counts omit the cost of fitting, monitoring, tracking intervals, and scoring. No runtime speedup follows from these counts.

| Task | Full Steps | Saved by Skip | Saved by Cert | Fits Where Cert Cost More Than Early |
| --- | ---: | ---: | ---: | ---: |
| Standard slippery lake | 617,433 | 3.88% | 70.35% | 0 |
| Large slippery lake | 965,098 | 47.15% | 48.10% | 0 |
| Open corridor | 1,765,763 | 6.68% | 29.13% | 21 |
| Middle hazard | 1,417,535 | 17.63% | 26.84% | 12 |
| Dry cliff | 0 | n/a | n/a | 0 |
| Slippery cliff | 2,095,399 | 25.26% | 26.29% | 17 |
| Hidden key | 92,915 | 0% | 49.13% | 0 |
| Harvest | 98,494 | 0% | 49.39% | 0 |

Totals weight each physical step equally. The first panel saved 35.59% and the second saved 33.56%. Running U first pays even for starts that a pair bound could eliminate. On the slippery cliff it cost 1,423 more steps than `early`. On the large lake 15,559 of 16,128 starts never offered the skill. Both short tasks always offered one immediately, so all their savings came from the bounds.

### Policy Quality

All schedules improved exact expected discounted return J over U on 426 fits, tied on 85 and lost on one. On **slippery cliff 854**, K beat U by 0.654658 on its 128 held-out pairs. Its actual J was −354.855963 against −353.179953 for U. Both methods chose K, spending 20,096 steps for `cert` and 32,768 for `full`. The certificate proves the fixed sample winner only. Independent evaluation remains necessary.

## Reusing the Two Shortcuts

**When all gains are required**, run the fallback and call `candidate.offer` on every decision with its current mask. Omit the final observation after the episode or step limit. Before the first possible start, the controllers must share reset, actions, dynamics, and stopping rules. The [rollout](../../../../examples/options/adapt.rs) indexes policy draws by primitive time and uses a separate dynamics stream. Under these conditions no offer implies identical trajectories. The audit compared all actions, transitions, and dynamics RNG states in these pairs.

Inside the validation callback, use the [baseline monitor](../../../../crates/bench/compare/options/selection/settled/mod.rs) with the single preferred skill and the original paired seeds.

```rust
for (&seed, gain) in seeds.iter().zip(gains) {
    let visit = baseline(task, &empty, candidate, seed)?;
    *gain = if visit.entry.is_none() {
        0.
    } else {
        rollout(task, candidate, Some(id), seed)?.value - visit.fallback.value
    };
}
```

Keep each known zero in the mean. Dropping three zeros from [0, 0, 0, 1] reverses its ranking against [0.5]. Checking only at reset misses 18,064 late opportunities here. Even without an offer, changing the seed can change the return.

**When only the choice matters**, freeze the menu and cases. The [work comparison](../../../../crates/bench/compare/options/selection/work.rs) fits `[fallback, original, route]` once with `Skills::discovery_menu`. It skips empty proposals when assigning cases. A separate full run with `Skills::discover_validated` checks the resulting winner. For a hard rollout range [l, h] and observed fallback u, declare [l − u, h − u] per case, or [0, 0] for a proved duplicate. Include every reward, bootstrap, and rounding allowance in the range. The [selection loop](../../../../crates/bench/compare/options/selection/settled/decide.rs) puts a fixed zero row first in [BoundedReturns](../../../../src/root/_samples/bounded.rs) and reveals at most one uncertain gain per contender per round. Its callback indexes candidates from zero. The returned slot counts U as zero.

Keep each result paired with its declared interval. If batches finish out of order, buffer the results or reorder cases and intervals together before starting. The regression tests show how swapping a zero and a positive gain can falsely certify U. Never fill missing gains with guessed values or train on them. The original callback requires every gain. Reinvesting the savings in extra validation draws also changes the decision problem.

## Reproduce

The [checker](../../../../crates/bench/compare/options/selection/settled/check.py) verifies the grid, recorded means against choices, work identities, and [summary](../../../../crates/bench/measurements/samples.md) (`summary.csv`). Each row stores the [command maps](../option-selection/), returns for U, O, and K, full sample gains, decision, no start count (`absent`), later first starts (`late`), U steps (`baseline`), and rollout and step counts by schedule. A missing candidate has an all-`x` map and zero gain. Summary counts use tolerance 1e-10 times one plus the magnitude of U's return. No cross-task average mixes reward units.

The [independent dynamics](../../../../crates/bench/compare/options/selection/report.py) matched every J within 1.9e-11. Propagating uniform action probabilities until the first legal start also predicts 34,451.8 skipped calls and 1,378,620 saved steps from the maps alone. The zero shortcut skipped 34,416 calls and 1,376,253 steps. Only the Rust rerun checks individual draws and RNG states.

```sh
archive=docs/performance/generalization/option-certificates
python3 -BS -m bench.compare.options.selection.settled.check "$archive"
```

Run from the repository root. The reference used Rust 1.100.1 on x86-64 Linux. The smoke block is separate from both panels.

```sh
set -eu
archive=docs/performance/generalization/option-certificates
out=$(mktemp -d)
suite=observed::selection_study::work::settled
export CARGO_PROFILE_RELEASE_OPT_LEVEL=2 CARGO_PROFILE_RELEASE_DEBUG=0
cargo test --locked --release -p arbolearn --example options "$suite" -- --test-threads=1
for part in smoke first second; do
  cargo test --locked --release -p arbolearn --example options "$suite::$part" \
    -- --ignored --exact --nocapture --test-threads=1 > "$out/$part.log"
  grep -E '^(task,block,|slippery-|moderate-|dry-|key-|harvest,)' "$out/$part.log" > "$out/$part.csv"
done
python3 -BS -m bench.compare.options.selection.settled.check "$out" --smoke
python3 -BS -m bench.compare.options.selection.settled.check "$out" --write
for part in first second summary; do cmp "$out/$part.csv" "$archive/$part.csv"; done
```
