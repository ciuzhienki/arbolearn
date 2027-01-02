# Choosing Between Two Skills and Their Priority Orders

**Adding both priority orders improved mean return in the two corridors and on the slippery cliff. It hurt on the large slippery lake in both panels at both budgets.** The cost of checking extra policies matters even when neither wins. On that lake, the selector never chose a combination. It lost 13 times without a win at 1,536 steps and lost 15 times against three wins at 6,144. Keep the [shared validation schedule](../option-work/) as a reference for any wider menu.

## What Changes at a Fixed Budget

The [teacher](../../../../crates/bench/compare/options/selection/work.rs) uses a known model, a converged critic, 16 MCTS visits per decision, and 16 demonstrations per fit. [Discovery](../../../../src/rl/options/_skills/_validation.rs) produces O from ordinary boundaries and K by ignoring entrances due to closed walks. Both keep command conflicts and failures. U draws legal primitives uniformly. At each decision boundary, `OK` tries O first, then K, then U. `KO` reverses the skills. A running skill keeps control until it ends. The [rollout](../../../../examples/options/adapt.rs) counts each start of the lower priority skill, including a start before the other skill has ever run.

Of 1,280 fits across ten tasks, 414 produced two distinct skills. Each schedule admits only complete rounds under the cap on primitive steps and refunds early exits. Each rollout can take 64 steps.

* D runs O against U and K against U on separate seeds. Each round reserves 256 steps.
* C shares one seed and a single U rollout between O and K. It reserves 192 steps.
* H adds both orders to C on that same seed. It reserves 320 steps and pays even when the second skill never starts.
* F reuses exactly H's observations for U, O, and K. It discards both orders before choosing. **F is diagnostic only.** Its stopping point depends on what H spent on the two orders.

With one skill, each schedule validates it against U. With none, each chooses U at zero validation cost. The selector takes the largest positive sample mean gain over U. Ties favor U, O, K, `OK`, then `KO`. After selection, the [exact evaluator](../../../../examples/options/observed/oracle.rs) tracks the physical state and the active skill to compute discounted return J from reset over 64 primitive steps with discount 0.97.

## Return by Task

H minus C measures the full change. H minus F measures the effect of adding choices on the same observations. F minus C measures the effect of keeping only that shorter prefix. The last two differences sum to the first on every block. Their win counts can overlap or cancel.

Each panel mean includes 64 fits per task, including ties. The last four columns use all 128. The final column compares H with C. The dry lake, dry cliff, visible key, hidden key, and repeated reward task had no competing skills and tied throughout.

| Task | Cap | H − C First | H − C Second | H − C Both | H − F Both | F − C Both | Wins / Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard slippery lake | 1,536 | −0.002989 | −0.007658 | −0.005324 | 0 | −0.005324 | 0 / 4 |
| Standard slippery lake | 6,144 | 0 | 0 | 0 | 0 | 0 | 0 / 0 |
| Large slippery lake | 1,536 | −0.000301 | −0.000477 | −0.000389 | 0 | −0.000389 | 0 / 13 |
| Large slippery lake | 6,144 | −0.000152 | −0.000186 | −0.000169 | 0 | −0.000169 | 3 / 15 |
| Open corridor | 1,536 | +0.006834 | +0.004699 | +0.005766 | +0.007524 | −0.001758 | 9 / 5 |
| Open corridor | 6,144 | +0.006839 | +0.010267 | +0.008553 | +0.008553 | 0 | 10 / 1 |
| Middle hazard | 1,536 | +0.007085 | +0.009962 | +0.008524 | +0.008681 | −0.000157 | 16 / 7 |
| Middle hazard | 6,144 | +0.009800 | +0.006867 | +0.008334 | +0.008468 | −0.000134 | 19 / 4 |
| Slippery cliff | 1,536 | +1.106171 | +1.056090 | +1.081131 | +3.425813 | −2.344682 | 18 / 6 |
| Slippery cliff | 6,144 | +3.597196 | +1.835077 | +2.716136 | +2.673939 | +0.042197 | 28 / 5 |

The [summary](../../../../crates/bench/measurements/samples.md) (`summary.csv`) gives each schedule's exact mean J and costs. Its `better_order` column counts fits in which at least one order beat the best of U, O, and K after selection. Only three of 119 competing fits on the large lake offered this possibility, against 70 of 112 on the slippery cliff. The two orders differed in J on 44 fits, even though no overlapping starts disagreed on the first command. The skills can differ on later commands. These observations use the model after the choices were frozen.

## What the Extra Rollouts Cost

The [cost table](../../../../crates/bench/measurements/samples.md) (`costs.csv`) covers only the 414 fits with two skills per cap. Counts span tasks, while return differences stay in each task's own units. Actual spending can differ at the same cap because a full round must fit before it starts. A decision can cover several primitive steps.

| Cap | C Rounds | H Rounds | C Steps | H Steps | Steps for Both Orders | H − C Wins / Ties / Losses | H − F Wins / Ties / Losses | F − C Wins / Ties / Losses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,536 | 5,604 | 2,923 | 596,719 | 541,185 | 218,987 | 43 / 336 / 35 | 41 / 367 / 6 | 3 / 380 / 31 |
| 6,144 | 23,668 | 13,278 | 2,503,888 | 2,471,277 | 999,189 | 60 / 329 / 25 | 56 / 354 / 4 | 4 / 389 / 21 |

H selected an order 48 times at the smaller cap and 62 times at the larger one. At the smaller cap H beat C 22 times and lost 12 in the first panel. In the second panel it won 21 and lost 23. At the larger cap each panel had 30 wins, with 13 and 12 losses respectively. The two caps use the same fitted skills and nested validation streams. Tasks share block seeds. These counts describe familiar tasks and provide no guarantee for a new environment.

## Where the Wider Menu Lost

The [case table](../../../../crates/bench/measurements/index.md#general-option-handoff) retains every block and cap where any of the four selectors differed in J. Three [slippery cliff cases](../../../../crates/bench/measurements/index.md#general-option-handoff) show why the two components matter.

* **Fewer samples, block 1042.** At 1,536 steps H paid 1,280 for four rounds. Every estimated gain was negative, so both H and F fell back to U. C could afford eight rounds and selected O. The return fell from −274.886 to −353.180, a loss of 78.294. At 6,144 steps H also chose O.
* **A misleading lead, block 1112.** On the same four starts, O gained 315.871 over U in the sample and `OK` gained 329.437. H selected `OK`, while F and C chose O. Exact J fell from −239.287 to −248.591. The second skill started twice in a single validation episode. Block 1121 had the same loss of 9.304.
* **Partial recovery, block 1019.** At 1,536 steps F chose K and lost 115.569 against C's O. Switching from K to `OK` recovered 113.297. The remaining loss of 2.272 persisted at 6,144 steps, where F and C both chose O. This was H's worst loss against C at the larger cap.

The [paired contrasts](../../../../crates/bench/measurements/samples.md) (`contrasts.csv`) report H minus C, H minus F, F minus C, C minus D, and H minus D for each task, cap, and panel and for both panels together. They include paired standard errors, the minimum difference and its first block, and exact one-sided sign probabilities in both directions conditional on non-ties under exchangeable signs. A tie allows an absolute difference of `1e-10 * (1 + abs(reference J))`. The probabilities are descriptive across the many comparisons.

The [follow-up on shared trajectories](../option-forks/) tests on fresh blocks whether more validation can offset the cost of a wider menu.

## Reproduce

The [Rust study](../../../../crates/bench/compare/options/selection/handoff/mod.rs) uses blocks 1001 through 1064 and 1065 through 1128. Block 999 is a separate [smoke check](../../../../crates/bench/measurements/index.md#general-option-handoff). Each block starts training at its number times 100000. Validation starts at offset 10000 with two consecutive seeds per round. C and H share the first seed. D assigns it to O on odd blocks and K on even blocks.

Each [raw file](../../../../crates/bench/measurements/samples.md) (`checksums.csv`) holds both panels for one task, except for the smoke check. The maps use `x` for an absent command, `g` for a goal, digits 0 through 3 for continuation, and digits 4 through 7 for starts with the action offset by four. The columns `steps` and `rows` count teacher work separately. Each validation arm records rounds, primitive steps, decisions, sample gains, and the winner. For each order, `used` counts rollouts with a lower priority start and `starts` counts all such starts. The coverage counts refer to physical states.

The [independent check](../../../../crates/bench/compare/options/selection/handoff/check.py) recomputes all five returns from the maps and checks winners, coverage, and cost accounting. Its largest absolute difference from Rust was below 1.83e-11. The [report tool](../../../../crates/bench/compare/options/selection/handoff/report.py) verifies the archived files and rebuilds all four tables in memory. Use `--write` to refresh the derived tables. Run from the repository root with Python 3.11 or later.

```sh
archive=docs/performance/generalization/option-handoff
python3 -BS -m bench.compare.options.selection.handoff.report "$archive"
python3 -BS -m unittest bench.compare.options.selection.handoff.test_report
```

To repeat the Rust runs and compare the original panels with the archive, use a fresh output directory. To create a separate archive, pass an empty destination and combine `--raw` with `--write`.

```sh
set -eu
archive=docs/performance/generalization/option-handoff
out=$(mktemp -d)
for part in smoke first second
do
  cargo test --locked --release -p arbolearn --example options "observed::selection_study::work::handoff::$part" \
    -- --ignored --exact --nocapture --test-threads=1 > "$out/$part.log"
  grep -E '^(task,block,|slippery-|moderate-|dry-|key-|harvest,)' "$out/$part.log" > "$out/$part.csv"
done
python3 -BS -m bench.compare.options.selection.handoff.report "$archive" --raw "$out"
```
