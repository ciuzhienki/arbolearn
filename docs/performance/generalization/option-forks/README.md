# Sharing Simulator Work Until Skills Disagree

**Sharing the start of each trajectory paid for more validation rounds. It removed many losses from testing a wider menu, but some persisted and new ones appeared.** On the large slippery lake, testing combinations still reduced mean return at both budgets when both menus could share work. On the slippery cliff the smaller budget went from a mean loss of 2.823 to a gain of 2.410.

The [earlier experiment](../option-handoff/) tried both orders of two discovered skills. C compares uniform play U, an ordinary skill O, and a skill K that ignores entrances due to closed walks. H adds both priority orders, `OK` and `KO`. A running skill keeps control until it ends. The same validation seed supplies every policy in a round. The highest positive mean gain over U wins, with ties favoring U, O, K, `OK`, then `KO`. After selection the [model](../../../../examples/options/observed/oracle.rs) computes the winner's expected return J from reset over 64 primitive steps at discount 0.97.

The [simulator](../../../../crates/bench/compare/options/selection/handoff/reuse/fork.rs) executes a common command once for policies at the same snapshot. At a disagreement it copies the state and random streams for the other commands. Paths never merge again. This requires independent copies and identical transitions from the same snapshot and command. The [Rust study](../../../../crates/bench/compare/options/selection/handoff/reuse/mod.rs) also ran each policy separately and checked both returns bit for bit, plus durations, decision counts, and starts of the second skill. Those audit runs are outside the validation bill. These are simulator counts. Copying, bookkeeping, and elapsed time were not measured.

The [paired decomposition](../option-decomposition/) replays the original three choices on the five-policy stream. It separates changes due to fewer complete rounds from those due to admitting the other two policies.

The [CPU timing study](timing/) holds the number of rounds fixed and measures where sharing reduces elapsed time and where it adds overhead.

## Savings at the Same Round Count

Each round reserves 64 primitive steps per policy before starting. The **fixed** count divides the budget by this reservation and rounds down. With two skills that gives C eight or 32 rounds and H four or 19. The archive records these choices and counts only. The **original** schedule refunds early exits and buys further rounds using the actual cost of separate execution.

The table holds each original round count and every rollout fixed. It compares separate execution with sharing the same trajectories. Those savings alone leave every choice and J unchanged. Of 1,280 fits, 370 had both skills and admitted H. All tables here compare these same 370 fits. The [summary](../../../../crates/bench/measurements/samples.md) (`summary.csv`) also covers all 1,280 C fits, including those with one or no skills.

| Cap | Menu | Original Rounds | Separate Steps | Shared Steps | Steps Saved | Decisions Saved |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,536 | C | 4,903 | 533,165 | 324,434 | 208,731 | 208,731 |
| 1,536 | H | 2,611 | 484,301 | 184,698 | 299,603 | 253,248 |
| 6,144 | C | 20,963 | 2,237,460 | 1,358,998 | 878,462 | 878,462 |
| 6,144 | H | 11,826 | 2,206,631 | 848,147 | 1,358,484 | 1,145,484 |

C can share only primitive actions because the two skills use distinct IDs. H can also share a whole skill across policies, saving several primitive steps per decision.

## Spending the Savings

The **extra** count includes all completed rounds after charging the shared steps and applying the same reservation. Each row compares a menu with its own original choice. The logical cost is what separate execution of this longer sequence would have required.

| Cap | Menu | Total Rounds | Fits with More Rounds | Steps Paid | Logical Steps | Wins / Ties / Losses |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,536 | C | 9,418 | 306 | 516,169 | 1,009,280 | 32 / 335 / 3 |
| 1,536 | H | 8,351 | 370 | 467,198 | 1,505,285 | 52 / 315 / 3 |
| 6,144 | C | 40,993 | 306 | 2,217,265 | 4,363,382 | 54 / 310 / 6 |
| 6,144 | H | 39,248 | 370 | 2,171,245 | 7,019,853 | 82 / 277 / 11 |

With sharing, H reached at least C's original round count in 288 fits at 1,536 steps and 297 at 6,144. Once C could share too, H matched it only once and twice respectively. H never completed more rounds than C under the same rules.

## Both Menus Share

Each entry is a paired mean difference in J for H minus C within one task. Original compares separate execution on both menus. The next three columns compare both menus after spending the savings. The last column counts those final outcomes. Panel sizes differ because 176 fits had two skills in the first panel and 194 in the second.

| Task | Cap | Original | First | Second | Both | Wins / Ties / Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard slippery lake | 1,536 | −0.003948 | +0.000255 | 0 | +0.000124 | 1 / 42 / 0 |
| Large slippery lake | 1,536 | −0.000012 | +0.000014 | −0.000061 | −0.000024 | 2 / 110 / 2 |
| Open corridor | 1,536 | +0.010407 | −0.000547 | +0.017162 | +0.009735 | 4 / 25 / 2 |
| Middle hazard | 1,536 | +0.006130 | +0.005742 | +0.011783 | +0.008880 | 11 / 64 / 2 |
| Slippery cliff | 1,536 | −2.823226 | +1.705743 | +3.025711 | +2.409726 | 21 / 77 / 7 |
| Standard slippery lake | 6,144 | +0.000105 | +0.000255 | 0 | +0.000124 | 1 / 42 / 0 |
| Large slippery lake | 6,144 | −0.000150 | −0.000026 | 0 | −0.000013 | 1 / 111 / 2 |
| Open corridor | 6,144 | +0.010639 | +0.001443 | +0.017258 | +0.010626 | 5 / 26 / 0 |
| Middle hazard | 6,144 | +0.009107 | +0.005707 | +0.012142 | +0.009050 | 12 / 64 / 1 |
| Slippery cliff | 6,144 | +1.937017 | +2.210272 | +2.263490 | +2.238655 | 35 / 64 / 6 |

On the [large lake](../../../../crates/bench/measurements/index.md#general-option-forks), comparing H after sharing with C before sharing gives 18 wins and no losses at 1,536 steps and 48 wins against four losses at 6,144. C also benefits from extra samples. At 6,144 all 18 original losses against C became ties, while two original ties became losses. At 1,536 the mean gap widened even as the loss count fell.

The [transition counts](../../../../crates/bench/measurements/samples.md) (`shifts.csv`) track each fit. At 1,536 steps H originally won 29 times and lost 26. Of those losses, four became wins, 15 became ties, and seven persisted. One win and five ties became losses, leaving 39 wins and 13 losses. At 6,144 steps H originally won 47 times and lost 28. One loss became a win, 24 became ties, and three persisted. Six ties became losses, leaving 54 wins and nine losses.

Three [slippery cliff cases](../../../../crates/bench/measurements/index.md#general-option-forks) illustrate the limits at 1,536 steps.

* **Recovery on block 1189.** H originally chose U after four rounds and lost 113.893 against C's O. Sharing cut the cost of those rounds from 1,280 steps to 500. H reached ten rounds and chose O, tying C.
* **Persistent loss on block 1223.** H kept `OK` after growing from four to seven rounds. C kept O after growing from eight to nine. H's loss of 23.645 was the largest remaining loss at this budget. At 6,144 the largest remaining loss was 4.429 on block 1159.
* **A weaker comparison on block 1238.** H kept `OK`. C switched from O to K on its ninth round and lost 79.662 in J. The wider menu's lead grew entirely because C got worse. A tie can also hide harm. At 6,144 on block 1216 both menus switched to U and both lost return.

## Check the Evidence

The [archive manifest](../../../../crates/bench/measurements/samples.md) (`checksums.csv`) covers one file per task and a separate [smoke check](../../../../crates/bench/measurements/index.md#general-option-forks) at block 998. The panels use fresh blocks 1129 through 1192 and 1193 through 1256. Each block supplies all ten tasks. Both budgets share a fitted menu and nested prefixes. A single skill competes with U in C, and an empty fit costs nothing. The `c_pair` and `h_pair` groups include only fits with both skills. Rows marked `all` pool counts across tasks and omit J.

The [paired contrasts](../../../../crates/bench/measurements/samples.md) (`contrasts.csv`) give mean differences, standard errors, both tails of the conditional sign test, and the worst block. Signs allow a tolerance of `1e-10 * (1 + abs(reference J))`. Sign probabilities assume exchangeable signs among non-ties. These comparisons are descriptive and reuse seeds across tasks and caps.

The [checker](../../../../crates/bench/compare/options/selection/handoff/reuse/report.py) uses the [independent dynamics](../../../../crates/bench/compare/options/selection/report.py) and the [earlier command encoding](../option-handoff/). It checks all five exact returns, legal choices, shared fits, costs between successive prefixes, and remaining budgets. Maximum absolute disagreement with Rust was below 2.19e-11. The raw records contain winners and aggregate counts. Checking the sampled gains and individual transitions requires the Rust run.

From the repository root, verify the archive and run the acceptance tests with Python 3.11 or later. Add `--write` to the report command to rebuild the three tables.

```sh
archive=docs/performance/generalization/option-forks
python3 -BS -m bench.compare.options.selection.handoff.reuse.report "$archive"
python3 -BS -m unittest bench.compare.options.selection.handoff.reuse.test_report
```

To compare fresh outputs against the archive, run each panel separately. To build a separate archive instead, give the report an empty destination and combine `--raw` with `--write`.

```sh
set -eu
archive=docs/performance/generalization/option-forks
out=$(mktemp -d)
for part in smoke first second
do
  cargo test --locked --release -p arbolearn --example options "observed::selection_study::work::handoff::reuse::$part" \
    -- --ignored --exact --nocapture --test-threads=1 > "$out/fork-$part.log"
  grep -E '^(task,block,|slippery-|moderate-|dry-|key-|harvest,)' "$out/fork-$part.log" > "$out/fork-$part.csv"
done
python3 -BS -m bench.compare.options.selection.handoff.reuse.report "$archive" --raw "$out"
```
