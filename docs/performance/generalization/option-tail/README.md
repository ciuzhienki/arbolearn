# Spending the Last Steps on a Smaller Skill Menu

**Extra rounds corrected two decisions in 402 fresh fits at 1,536 steps. At 6,144 steps they changed none under the simplest rule.** Both corrections came on the large slippery lake, one in each panel. Two rules that also reconsidered the new skill orders introduced losses at the higher cap.

## How the Remaining Budget Works

The [earlier study](../option-decomposition/) separated the effect of fewer validation rounds from the effect of adding candidate policies. C compares uniform play U with two learned skills O and K. H adds both priority orders, `OK` and `KO`. A running skill keeps control until it ends. Each round starts the policies on the same seed, shares identical simulator prefixes, and charges the distinct primitive steps taken.

H needs 320 steps in reserve to start another complete round of five policies. Once H stops, the [experiment](../../../../crates/bench/compare/options/selection/handoff/reuse/tail.rs) spends the remainder on rounds of U, O, and K, called the parents. Each such round needs only 192 steps in reserve. These extra rounds start at the next unused validation seed and stop when fewer than 192 steps remain. Running C from the beginning gives a separate comparison at the same cap. Its rollouts are outside the bill for H and the extra rounds.

All three rules below see the same data. The parent winner has the largest mean gain over U across all rounds. Ties favor U, O, K, `OK`, then `KO`.

* **Extend** keeps H's winner if it was a priority order. Otherwise it takes the parent winner.
* **Anchor** ranks all five policies again. It adds the mean paired difference of `OK` versus O on the wide rounds to O's gain across all rounds. It applies the same calculation to `KO` versus K. An exact copy therefore stays tied with its parent. Without extra rounds it keeps H's scores.
* **Stable** tests the anchor winner against the parent winner on the wide rounds alone. It fixes both choices, removes the round most favorable to the challenger, and requires a strictly positive remaining mean difference. Otherwise it takes the parent winner. This check can veto a choice even without extra rounds. It provides no statistical guarantee.

The [model](../../../../examples/options/observed/oracle.rs) scores all five policies only after the choices are frozen. J is expected return from reset over 64 primitive steps at discount 0.97.

## Replay and Fresh Evidence

The replay covers blocks 1601 through 1728 from the earlier study. All 407 paired fits reproduced the same C and H choices, rounds, and step charges at both caps. The new panels use blocks 1801 through 1864 and 1865 through 1928. Each panel supplies 640 fits across ten tasks. Both skills were available in 203 and 199 fits respectively. Only these fits admit the wider menu.

The [costs](../../../../crates/bench/measurements/samples.md) (`summary.csv`) below cover the 402 fresh pairs. The last column counts fits where the parents reached C's round count and therefore picked the same winner as C. The cap is common, while actual spending varies.

| Cap | C Rounds | H Rounds | Extra Rounds | Fits with Extra Rounds | H Steps | Extra Steps | Matched C Rounds |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,536 | 9,841 | 8,703 | 907 | 383 | 508,346 | 50,473 | 247 |
| 6,144 | 42,878 | 40,936 | 906 | 381 | 2,360,814 | 50,711 | 180 |

Extend beat H seven times and lost twice in the replay at 1,536 steps. At 6,144 steps it won once and lost once. **Both replay losses at the smaller cap erased wins that H had over C.** Extend changed only the two [large lake](../../../../crates/bench/measurements/index.md#general-option-tail) decisions below on the fresh panels. Each restored C's pick.

| Block | H Pick | H Rounds | Extra Rounds | Final Pick | Change in J |
| ---: | --- | ---: | ---: | --- | ---: |
| 1826 | U | 48 | 3 | K | +0.0021863 |
| 1911 | U | 40 | 5 | O | +0.0006733 |

Across the 114 fresh large lake fits at 1,536 steps, extend gained 0.0000251 on average over H, with paired standard error 0.0000200. The two panel means were +0.0000377 and +0.0000120. Replay gave +0.0001104. Two changes give little evidence about the frequency or size of future gains.

The [conditional counts](../../../../crates/bench/measurements/samples.md) (`conditions.csv`) show why many extra rounds had little effect. At the lower cap, H picked a priority order in 57 fits, which extend always preserved. Of the 345 parent wins, 332 had extra rounds. Both changed picks came from the 230 that reached C's round count. At the higher cap, all 309 parent wins with extra rounds kept their original choices.

## Which Decisions Improved

Each entry counts wins, ties, and losses in J across the fresh fits. A changed policy can have identical return. The [contrasts](../../../../crates/bench/measurements/samples.md) (`contrasts.csv`) also record actual choice changes, paired mean differences by task, and transitions relative to C. Rewards have different units across tasks, so only counts are pooled.

| Cap | Comparison | Changed Picks | Wins | Ties | Losses |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,536 | H versus C | 60 | 53 | 342 | 7 |
| 1,536 | Extend versus H | 2 | 2 | 400 | 0 |
| 1,536 | Anchor versus extend | 138 | 18 | 376 | 8 |
| 1,536 | Stable versus anchor | 132 | 10 | 358 | 34 |
| 6,144 | H versus C | 79 | 71 | 326 | 5 |
| 6,144 | Extend versus H | 0 | 0 | 402 | 0 |
| 6,144 | Anchor versus extend | 185 | 14 | 381 | 7 |
| 6,144 | Stable versus anchor | 166 | 6 | 372 | 24 |

At the higher cap, **anchor removed one of H's five losses to C but turned four ties into losses**, leaving eight. **Stable removed two of the five losses but turned a win into a loss**, leaving four. It also turned 11 wins into ties. Stable won twice and lost 13 times against H. A count of losses against C alone hides the wins given up.

The [individual changes](../../../../crates/bench/measurements/index.md#general-option-tail) include every H loss against C and every case where a rule changed J relative to H beyond the sign tolerance. The `extend`, `anchor`, and `stable` columns give successive changes in the order shown above. They sum to the difference between stable and H.

* Anchor beat H 12 times and lost four times on the [slippery cliff](../../../../crates/bench/measurements/index.md#general-option-tail) at 6,144 steps. Its mean change was −0.000791. C and H both chose K on block 1827. Anchor switched to `OK`, losing 1.033876. The other three new losses against C came on cliff blocks 1881 and 1926 and [middle hazard](../../../../crates/bench/measurements/index.md#general-option-tail) block 1862.
* On the large lake at 6,144 steps, block 1891 went from a win to a loss. C chose K. H and anchor chose `OK`, gaining 0.000568 over K. The weakest remaining mean was −0.000601. Stable fell back to O, losing 0.001631 against K.
* On cliff block 1883 at 6,144 steps, both orders beat O by 9.481340 in J. Stable vetoed the order and returned to O. Its mean change against H on the cliff was −0.149050. At 1,536 steps on block 1899, stable gave up 7.865515 despite receiving no extra rounds.

These results describe the observed decisions. They do not isolate the causal effect of buying another round. Episodes determine how much budget remains. Very small positive margins can also pass the strict veto. At the two caps, five and seven fresh fits passed with margins at most `1e-12`. Of those, two and one respectively improved on the parent in J. The others tied.

## Check the Records

The [manifest](../../../../crates/bench/measurements/samples.md) (`checksums.csv`) covers all four original CSV files and the copies split by task. Block 1800 is a separate [smoke check](../../../../crates/bench/measurements/index.md#general-option-tail). A fit without two skills has one row marked `false` with the remaining fields empty. Each eligible fit has one row per cap. The `n`, `spent`, and `calls` suffixes count complete rounds, primitive steps, and decisions. The gain columns hold the two parent estimates and the two adjusted estimates. The `weakest` field is zero when anchor already picked the parent winner.

The [checker](../../../../crates/bench/compare/options/selection/handoff/reuse/tail.py) compares replay with the earlier archive, reconstructs decisions from the recorded scores and margins, and checks reservation and prefix bounds. It uses [independent dynamics](../../../../crates/bench/compare/options/selection/report.py) for all five expected returns. Maximum absolute disagreement with Rust was below 2.04e−11. Fresh records omit the original wide scores and individual rounds. Checking the original H ranking with extra rounds, the exact deletion margin, or each charge requires running Rust again.

Signs use a tolerance of `1e-10 * (1 + abs(reference J))`. The sign test columns `p` and `reverse` report the upper tails for wins and losses among outcomes outside that tolerance, assuming exchangeable signs. Comparisons share tasks, blocks, and caps. These are descriptive results without adjustment for multiple comparisons.

Run from the repository root with Python 3.11 or later.

```sh
archive=docs/performance/generalization/option-tail
module=bench.compare.options.selection.handoff.reuse
python3 -BS -m "$module.tail" "$archive"
python3 -BS -m unittest "$module.test_tail"
```

To check fresh outputs byte for byte, run the following commands. For a separate archive, pass an empty destination and add `--write` to the final command.

```sh
set -eu
archive=docs/performance/generalization/option-tail
out=$(mktemp -d)
suite=observed::selection_study::work::handoff::reuse::tail
cargo test --locked --release -p arbolearn --example options "$suite::"
for part in smoke replay first second
do
  cargo test --locked --release -p arbolearn --example options "$suite::$part" \
    -- --ignored --exact --nocapture --test-threads=1 > "$out/$part.log"
  grep -E '^(task,block,|slippery-|moderate-|dry-|key-|harvest,)' \
    "$out/$part.log" > "$out/$part.csv"
done
python3 -BS -m bench.compare.options.selection.handoff.reuse.tail "$archive" --raw "$out"
```
