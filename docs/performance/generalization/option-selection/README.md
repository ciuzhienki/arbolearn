# Choosing Skill Boundaries with Held-Out Starts

**A second proposal improved on ordinary discovery in two task families.** Comparing the two used the same episode budget wherever ordinary discovery found a skill. Splitting validation also caused losses. On the large slippery lake, spending all cases on the second proposal did better in every panel. The [selector](../../../../src/rl/options/_skills/_validation.rs) is optional.

## Which Boundaries Matter

A return to an earlier key can look like a new entrance to a junction. Splitting at this junction can leave only one-step segments. The [first experiment](protocol.md) kept the complete trajectories for scoring and changed which boundaries split them.

| Fit | Entrances | Departing Command Conflicts |
| --- | --- | --- |
| O, ordinary `Skills::discover` | All | All |
| E, discarded proposal | Follow last departures to the endpoint | Follow last departures |
| K, second proposal | Follow last departures to the endpoint | All |

Following the last departure at each key skips closed walks. All three fits count real endpoint visits, preserve failures, and ignore steps that stay at the same key when proposing junctions. In the [320 original fits](../../../../crates/bench/measurements/index.md#general-option-selection), validated K beat O 99 times and lost 16. The slippery cliff had 11 wins and 11 losses. Block 253 lost 113.893. K alone failed the criterion for changing the default.

E erased the command change after collecting a hidden key. It scored zero before validation in all 32 repetitions. The fallback recovered only 0.027665, compared with 0.110662 for both O and K. A key change that is invisible to the controller can require a return to the outer policy. This is a deterministic counterexample. The repetitions give no additional statistical evidence.

## Paired Competition

The [second protocol](duel-protocol.md) used fresh blocks 301 to 364 and 365 to 428. Each block fits one slot on each of ten tasks with two teachers. The recurrent teacher uses 16 MCTS visits. The one-step teacher uses `Planner::one_step`. Both have the true dynamics, centered chance rewards, and a converged critic. They share 16 source episode seeds. The skill sees only the projected key. Evaluation uses 64 primitive steps, discount 0.97, and a uniform fallback.

D uses `Skills::discover_validated`. Two different nonempty proposals split 256 new paired starts into disjoint halves. A single proposal receives all 256. The winner needs the largest positive mean advantage over fallback. Ties prefer O. A missing or rejected proposal falls back to uniform. The [replay](../../../../crates/bench/compare/options/selection/mod.rs) freezes D before replaying the full-budget `validated` baseline for each distinct proposal. The [exact scorer](../../../../examples/options/observed/oracle.rs) measures discounted return J after selection.

Each row uses 64 paired blocks with candidates in both arms. The last column counts improvements and losses of D against O. The [summary](../../../../crates/bench/measurements/samples.md) (`summary.csv`) gives all tasks, paired sample standard errors, exact one-sided sign probabilities conditional on non-ties, and worst blocks. The primary comparison assumes exchangeable signs and uses 0.05/20 for two teachers, two panels, and five stochastic tasks. Each row below passes this threshold. Tasks and teachers within the same block share randomness.

| Task | Teacher | First Block | J O | J K | J D | D − O ± SE | Wins / Losses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Middle hazard | Both | 301 | 0.08817 | 0.16141 | 0.16405 | 0.07588 ± 0.01420 | 40 / 0 |
| Middle hazard | Both | 365 | 0.11535 | 0.18986 | 0.19522 | 0.07987 ± 0.01655 | 32 / 0 |
| Slippery cliff | Recurrent | 301 | −299.852 | −285.625 | −249.058 | 50.793 ± 11.290 | 24 / 0 |
| Slippery cliff | Recurrent | 365 | −290.222 | −268.091 | −231.092 | 59.130 ± 11.554 | 25 / 3 |
| Slippery cliff | One step | 301 | −263.615 | −284.736 | −221.541 | 42.074 ± 9.369 | 17 / 0 |
| Slippery cliff | One step | 365 | −260.199 | −288.488 | −219.839 | 40.360 ± 9.372 | 16 / 0 |

The middle hazard produced identical results under the two teachers. On the dry lake and cliff the recurrent teacher stalled. D defaulted to uniform and scored 0.009765 and −353.180. With the same critic, depth-one teaching gave 0.858734 and −10.8991. Both teachers retained identical O, K and D quality on the visible-key, hidden-key and repeated-reward controls. This experiment covers fresh seeds on familiar dynamics with a privileged teacher. Effects on learned critics, new tasks, and larger skill libraries remain open.

## Costs and Failures

Counts across tasks are descriptive. Each validation pair comprises a candidate and a fallback rollout. Work counts primitive steps across both.

| Teacher and Sample | Fits | D vs O Wins / Ties / Losses | O Work | D Work |
| --- | ---: | ---: | ---: | ---: |
| Recurrent, all | 1,280 | 344 / 927 / 9 | 13,414,778 | 14,358,701 |
| Recurrent, both present | 947 | 268 / 670 / 9 | 13,414,778 | 13,478,541 |
| One step, all | 1,280 | 321 / 951 / 8 | 16,384,743 | 17,326,263 |
| One step, both present | 1,203 | 245 / 950 / 8 | 16,384,743 | 16,446,103 |

At equal episode counts D took 0.48% and 0.37% more steps. Each teacher gained 76 further wins on the standard slippery lake where O was empty, at an extra 880,160 steps. D fits twice. Separately replaying full validation after selection took another 23,397,997 and 26,634,381 steps. There was no timing comparison.

- Recurrent cliff 423 assigned K the half with estimated gain +0.387. The unused half estimated −2.739. D accepted K and scored −353.844, losing 0.6641 against O with fallback.
- One-step open lake 383 selected K and scored 0.045727 against 0.068969 for O. In 14 other losses across the two teachers the split left D with no positive estimate.
- Compared with full-budget K, D lost 46 times with recurrent teaching and 41 times with one-step teaching. Recurrent cliff 349 lost 1.8495. On the large slippery lake D lost to K by 0.000321 to 0.000426 in panel means. Reverse sign probabilities ranged from 0.00000381 to 0.00209. These are secondary comparisons.

A [follow-up with fixed step budgets](../option-work/README.md) lets both skill libraries share the fallback. They can afford more rounds, but exchanging the validation seeds reverses many of the apparent gains.

## Reproduce

The [first](../../../../crates/bench/measurements/index.md#general-option-selection) and [second](../../../../crates/bench/measurements/index.md#general-option-selection) panels retain every decision. Labels `g` and `x` denote goals and absent commands. Digits 0 to 3 encode primitives. Add four when initiation is allowed. A dash marks empty O. An equals sign reuses O when there was no different candidate. The initial study found no case of a nonempty O and an empty K in these panels. `full` and `half` give paired advantages for standalone and split validation. `work` and `cost` give their physical steps. `pick` records D's choice, including `u` for fallback. `steps` counts demonstration steps and `rows` counts recurrent inference rows.

The [standard-library check](../../../../crates/bench/compare/options/selection/report.py) reconstructs choices, costs and primitive state occupancy including a running bit. Maximum absolute disagreement in the two panels was 2.04e−11. It also checks the earlier discarded proposal from its frozen maps. Rebuilding the Rust panels requires only the two retained fits.

```sh
archive=docs/performance/generalization/option-selection
python3 -BS -m bench.compare.options.selection.report "$archive"
```

Rebuild with Rust 1.100.1 from the project root. The smoke block 439 stays separate. The reference run used the required workspace packages on a single AArch64 core.

```sh
set -eu
archive=docs/performance/generalization/option-selection
reports=target/option-selection
mkdir -p "$reports"
for part in smoke first second; do
  cargo test --release --locked -p arbolearn --example options "observed::selection_study::$part" \
    -- --ignored --exact --nocapture --test-threads=1 > "$reports/$part.log"
  grep -E '^(task,block|dry-|slippery-|moderate-|key-|harvest,)' \
    "$reports/$part.log" > "$reports/$part.csv"
done
python3 -BS -m bench.compare.options.selection.report "$reports" --write
for part in first second summary; do
  cmp "$reports/$part.csv" "$archive/$part.csv"
done
```
