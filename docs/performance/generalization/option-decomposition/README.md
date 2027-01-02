# Where a Wider Skill Menu Lost Return

**At 1,536 steps, ten of the wider menu's 13 losses were already present when the two new candidates were hidden. At 6,144 steps, six of seven losses came from picking a new candidate.** The balance varied by task. On the large slippery lake, all six losses at the lower cap came from changing the number of rounds. At the higher cap the mean difference turned positive, but removing one fit reversed its sign.

The [follow-up on unused validation steps](../option-tail/) measures when a cheaper round can still change the recommendation. It also tests the cost of two more conservative choices on fresh fits.

## One Extra Decision From the Same Data

The [earlier comparison](../option-forks/) let both menus share simulator work until their commands diverged. C compares uniform play U with two learned skills O and K. H also tries both priority orders, `OK` and `KO`. An active skill keeps control until it finishes. Every round uses the same validation seed across policies. Each menu reserves 64 primitive steps per policy before starting a round and pays only for the distinct steps executed. An early exit or a shared prefix can fund more complete rounds.

The [experiment](../../../../crates/bench/compare/options/selection/handoff/reuse/decomposition.rs) fits the skills once per task and block. C and H each spend the savings under their own reservation. These are the earlier study's **C-extra** and **H-extra**. **C-short** ranks just U, O and K on every round that H completed. It needs no extra simulation. The winner has the largest mean gain over U. Exact ties favor U, O, K, `OK`, then `KO`.

After all choices are frozen, J measures expected return from reset over 64 primitive steps at discount 0.97. For each fit the two changes add up to H's advantage over C.

```text
Sample     = J(C-short) − J(C-extra)
Candidate  = J(H-extra) − J(C-short)
Total      = J(H-extra) − J(C-extra) = Sample + Candidate
```

The sample term measures the effect of using H's particular prefix with the original candidates. The candidate term measures the effect of admitting the two orders on that prefix. Round counts depend on the observed trajectories. This identity cannot establish the causal effect of one more random round, separate the cost of a larger reservation from longer trajectories, or say how the added candidates would rank on unobserved rounds.

## Results on Fresh Fits

The two panels use blocks 1601 through 1664 and 1665 through 1728. Each block supplies 16 training episodes for each of ten tasks. The [summary](../../../../crates/bench/measurements/samples.md) (`summary.csv`) includes all 1,280 fits. Both skills were present in 203 fits in the first panel and 204 in the second. The comparisons below use these 407 fits. Task rewards have different units, so only counts are pooled across tasks.

| Cap | Rounds C / H | Paid Steps C / H | Shorter Sample Changed Pick | H Picked a New Order | Total Wins / Ties / Losses |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,536 | 10,366 / 9,240 | 566,241 / 513,000 | 14 | 50 | 45 / 349 / 13 |
| 6,144 | 44,546 / 42,779 | 2,438,141 / 2,388,610 | 2 | 78 | 71 / 329 / 7 |

H completed fewer rounds in 406 and 403 fits respectively. It matched C in the rest. The analysis retains either ordering of the counts. The estimates below are paired means of J differences. First and Second are the total differences in each panel. The final column gives each fit equal weight.

| Task | Cap | Fits | Sample | Candidate | First | Second | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard slippery lake | 1,536 | 51 | 0 | 0 | 0 | 0 | 0 |
| Large slippery lake | 1,536 | 115 | −0.0001104 | +0.0000880 | +0.0000325 | −0.0000745 | −0.0000224 |
| Open corridor | 1,536 | 40 | −0.0015271 | +0.0272272 | +0.0242687 | +0.0268713 | +0.0257001 |
| Middle hazard | 1,536 | 90 | −0.0001864 | +0.0157212 | +0.0109490 | +0.0205473 | +0.0155349 |
| Slippery cliff | 1,536 | 111 | −0.0006792 | +1.1344349 | +0.4508663 | +1.8044506 | +1.1337556 |
| Standard slippery lake | 6,144 | 51 | 0 | 0 | 0 | 0 | 0 |
| Large slippery lake | 6,144 | 115 | 0 | +0.0000855 | +0.0001795 | −0.0000037 | +0.0000855 |
| Open corridor | 6,144 | 40 | 0 | +0.0249932 | +0.0222889 | +0.0272058 | +0.0249932 |
| Middle hazard | 6,144 | 90 | 0 | +0.0160448 | +0.0114636 | +0.0210521 | +0.0160448 |
| Slippery cliff | 6,144 | 111 | 0 | +1.4875992 | +0.8520713 | +2.1117785 | +1.4875992 |

## Losses and Sensitivity

The [failure list](../../../../crates/bench/measurements/index.md#general-option-decomposition) includes every fit with a negative sample, candidate or total change beyond the sign tolerance. The same choice can lose for different reasons at the two caps.

* **A missed success on the [large lake](../../../../crates/bench/measurements/index.md#general-option-decomposition).** On block 1727 all five gains were zero after H's 42 rounds. C ran 45 rounds, chose K, and gained 0.006186 in J over U. At 6,144 steps both chose K. Across the 115 fits at this higher cap, the sample term had one win and one loss of equal magnitude on blocks 1702 and 1679. The mean of zero hides both changes.
* **A different source of loss in the [open corridor](../../../../crates/bench/measurements/index.md#general-option-decomposition).** On block 1681, shortening eight rounds to six switched K to O, losing 0.041983. Adding `OK` recovered 0.040603. At the higher cap, C and C-short both chose K. Choosing `OK` now accounted for the entire loss of 0.001380. On block 1711 at the lower cap, adding `OK` more than offset a sample loss and produced a net win.
* **A persistent choice error on the [slippery cliff](../../../../crates/bench/measurements/index.md#general-option-decomposition).** At both caps on block 1622, C and C-short chose O. The validation gain of `OK` exceeded O's by 0.150 and 0.033 respectively, yet its expected return was 0.116 lower at both caps.

On the large lake, block 1645 supplied the only positive candidate change at each cap, +0.010119. Leaving out one fit at a time gave a range of −0.0001113 to +0.0000317 for the lower cap's total mean and −0.0000025 to +0.0001054 for the higher cap's. The two panels differed in sign at both caps. The paired standard errors were 0.0001148 and 0.0000921. These data leave the direction of the effect uncertain.

The [contrasts](../../../../crates/bench/measurements/samples.md) (`contrasts.csv`) report both endpoints of this check as `omit_min` and `omit_max`. A separate sensitivity check takes the earliest slot within `1e-12 * (1 + abs(top gain))` of the maximum. The `near_changed` field counts fits where either choice changed and `near_delta` gives the resulting mean. No choice changed on the large lake. The slippery cliff means fell to +1.132694 and +1.487006. The original choices use strict comparisons throughout.

Wins and losses use a tolerance of `1e-10 * (1 + abs(reference J))` for each difference. The sign test columns `p` and `reverse` give the upper tails for wins and losses among outcomes outside this tolerance, assuming exchangeable signs. The tables are descriptive. Tasks and budgets share blocks and the comparisons have no adjustment for multiplicity.

## Reproduce the Audit

The [manifest](../../../../crates/bench/measurements/samples.md) (`checksums.csv`) covers the three original CSV streams and their copies split by task. Block 1600 is a separate [smoke check](../../../../crates/bench/measurements/index.md#general-option-decomposition). Each row stores the [skill maps](../option-handoff/), five model returns, both schedules, and the masked ranking. For each schedule, `n` counts rounds, `spent` counts primitive steps, `calls` counts decisions, and `base` gives the mean validation return of U. Other scores are mean paired gains. A missing skill has zero gain and no rank. Empty fits have no baseline estimate. H and C-short fields are blank unless both skills were available.

The [checker](../../../../crates/bench/compare/options/selection/handoff/reuse/decomposition.py) uses [independent dynamics](../../../../crates/bench/compare/options/selection/report.py) to score the five policies. Maximum absolute disagreement with Rust was below 2.04e−11. It reconstructs every ranking, checks budget and duration bounds, compares recorded means at equal prefix lengths, and bounds the implied return between successive prefixes. The aggregate CSV cannot establish individual draw costs or bitwise equality of the trajectories. The Rust run compares each shared rollout with separate execution and checks the common arms across both menus round by round. These audit simulations are outside the validation bill.

Run from the repository root with Python 3.11 or later.

```sh
archive=docs/performance/generalization/option-decomposition
module=bench.compare.options.selection.handoff.reuse
python3 -BS -m "$module.decomposition" "$archive"
python3 -BS -m unittest "$module.test_decomposition"
```

To compare fresh Rust outputs byte for byte, run the following commands. To build a separate archive, pass an empty destination directory and add `--write` to the last command.

```sh
set -eu
archive=docs/performance/generalization/option-decomposition
out=$(mktemp -d)
suite=observed::selection_study::work::handoff::reuse::decomposition
cargo test --locked --release -p arbolearn --example options "$suite::"
for part in smoke first second
do
  cargo test --locked --release -p arbolearn --example options "$suite::$part" \
    -- --ignored --exact --nocapture --test-threads=1 > "$out/decomp-$part.log"
  grep -E '^(task,block,|slippery-|moderate-|dry-|key-|harvest,)' \
    "$out/decomp-$part.log" > "$out/decomp-$part.csv"
done
python3 -BS -m bench.compare.options.selection.handoff.reuse.decomposition "$archive" --raw "$out"
```
