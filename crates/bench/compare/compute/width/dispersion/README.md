# Can Sibling Evaluations Set the Root Scale?

**Keep the standard scale.** Removing a common offset can prevent a wrong move. It leaves the true differences between actions in the estimated noise. Counting only upward prediction errors helps when the leaf forecast is reliable and the prior is wrong. In the reverse case it can discard a useful prior.

These are counterexamples and an exploratory screen. We inspected these inputs while developing the rules, including variants of the scale, its location, backup, and width. No new blind test was opened. The counts below describe those inputs only.

## What the Scale Measures

For each evaluation let `x` be its return through intervening rewards and discounts for the player at the nearest decision parent. Let `v` be that parent's initial prediction. Use the [existing sampling events](../../../../../../docs/design/estimation.md#normalization), including one arrival for a shared evaluation. The root breaks ties in visits using the log prior and a value multiplied by `sqrt(max visits) / s`. The noise floor stays at `1e-8`.

| Rule | Squared Scale | Location |
| --- | --- | --- |
| T16 | Mean squared difference between x and v, divided by two | Existing default |
| X16 | Mean of `max(x - v, 0)^2`, including zeros | Root ranking and readout |
| C16 | Sum of squared deviations from each sibling mean, divided by the pooled degrees of freedom | Root ranking and readout |
| S16 | Same as X16 | Root and interior |

**Why change the scale?** In these fresh serial trees, changing only the shared completion for unvisited root actions cannot fix a bad final choice under standardization. [Halving](../../../../../../src/search/_root/_quota.rs) fills the least visited first. At zero visits every tied candidate has the same completion. At equal positive counts each uses its own estimate. The [final comparison](../../../../../../src/search/_root/_play.rs) prefers a larger completed count before using the score. The original shortlist comes from the prior. This reasoning leaves room for a different scale at ties, a change to interior estimates, or a different training target.

In deterministic optimal control an exact action value cannot exceed the optimal parent value. Poor actions therefore inflate T even with accurate estimates. X ignores their downward residuals. For symmetric errors on equally valuable actions its expected square agrees with T before flooring. An optimistic parent can drive X to the floor even when all its children have errors.

C groups observed children by parent node. A group with m observations contributes m minus one degrees of freedom. Singletons contribute nothing and a search with no pairs uses the floor. Subtracting the group mean removes any shared shift in `x`, including the result of first subtracting `v`. There is no division by two because only the child errors remain. With equal true sibling values, fixed sampling, and independent errors of common variance, this estimates the variance in child units. True gaps add dispersion, common errors disappear, discounts can differ, and the search selects the sample. A change to the inputs can still alter values, later sampling, or both.

The [implementation](scale.rs) keeps an array indexed by parent node, with a mean and count per slot for C and one additional accumulator for X. These temporary changes assume bounded values and fresh serial searches. The [variance option](../../../../../../docs/design/estimation.md#variance-and-uncertainty) measures the dispersion of backed up visits. The [sibling experiment](../siblings/README.md) changes simulation noise. Here all forecasts and their costs are available to every rule in a comparison.

## Small Counterexamples

The [worker](worker.rs) runs these through the search library. The [independent check](test_dispersion.py) computes the root choices from the formula.

- Give four actions priors proportional to 1, 2, 1, and 1. The parent forecast is 0.5. One visit each gives 0.5, 0.375, −1, and −1. T and C follow the second action because the gap of 0.125 falls below `s log(2)`. X follows the first. If these predictions are exact, X gains 0.125. Swap the unseen first two payoffs and X loses 0.125 with identical observations.
- Keep just the first two children, again with one visit each. T uses `s = 0.0625` and picks the first. Raising the parent by 0.375 increases s to 0.3125 and reverses the decision. Raising both child forecasts by 0.375 instead reverses T and X. C keeps `s² = 1/128` and the first action in all three cases.
- A separate backup probe H16 keeps the forecast as a possible best reply while any action remains unvisited. Like [M16](../backups/README.md), it gives the best reply the mass of all visits and retains one initial prediction. With two root visits to each branch, the first branch starts at 1 and sees one reply worth 0. The second stays at 0.75. H picks the first. T and M pick the second. The unseen reply can pay 1 or 0, so the gain can be 0.25 or the loss 0.75.

## Exploratory Comparisons

The [Tag and Stations maps](../../parallel/fronts/README.md) have four and 32 actions. We used four maps with 32 starts each. The map is the sampling unit. [Seeds and starting indices](worker.rs) depend only on the width and two loop indices. Prior 0 is uniform and prior 1 uses the original weights. Leaf 0 reads the local forecast. Leaf 1 takes one extra Bellman step on Tag or uses the optional [frozen Stations network](../../parallel/neural/training.md). Delivery reuses 48 [development contracts](../backups/README.md). Its prior and quota rollout independently use the true contract (1) or the reversed target (0). True targets still give imperfect rollout values. The actual payments always use the true contract.

Each entry is **total first-action regret** at 32 / 128 visits with exact optimal continuation, in ticks for maps and payment units for Delivery. Each map tick is 1/32 of a return unit. Z takes the highest prior. A tries every root action and reads the child forecast, including the first reward. Best is the hindsight minimum over 12 fixed search controls on maps and 17 on Delivery. It has access to the scores and gives a reference for the strength of simple controls. The [script](run.py) reports the winning configurations and the remaining cells.

| Task | Prior | Leaf | Z | A | Best | T16 | X16 | C16 | S16 | H16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tag | 1 | 1 | 33 | 15 | 3 / 0 | 5 / 0 | 4 / 1 | 5 / 0 | 8 / 6 | 13 / 6 |
| Stations | 1 | 0 | 75 | 47 | 17 / 11 | 47 / 13 | 42 / 16 | 49 / 12 | 37 / 14 | 46 / 12 |
| Stations with network | 1 | 1 | 75 | 62 | 13 / 4 | 49 / 23 | 24 / 19 | 49 / 23 | 21 / 7 | 60 / 23 |
| Delivery | 0 | 0 | 681 | 724 | 584 / 609 | 584 / 794 | 752 / 795 | 607 / 714 | 735 / 779 | 588 / 744 |
| Delivery | 0 | 1 | 681 | 44 | 356 / 105 | 396 / 130 | 55 / 94 | 235 / 81 | 106 / 133 | 540 / 317 |
| Delivery | 1 | 0 | 131 | 724 | 59 / 59 | 163 / 543 | 849 / 962 | 248 / 827 | 691 / 467 | 165 / 387 |
| Delivery | 1 | 1 | 131 | 44 | 36 / 16 | 58 / 29 | 34 / 22 | 70 / 37 | 31 / 25 | 56 / 33 |

For uniform priors and zero root noise, multiplying all values by a positive constant preserves their order in real arithmetic. X and C made zero changes on the uniform maps. With the original prior and leaf 1 on both maps C again made zero changes. S changed interior allocations and raised Tag regret. With a uniform prior on Tag and leaf 1, H reached 6 / 1 against 19 / 10 for T. With the original prior H lost at both budgets.

On Delivery with the right prior and wrong leaf, X changed 43 / 25 choices relative to T. Of these, 42 / 22 got worse. Losses of at least 28 occurred on 8 / 7 contracts with a worst loss of 56 / 58. C had 1 / 7 such losses and worst losses of 31 / 51. For maps the script flags a drop of four ticks or more. With the reversed prior and correct target, A already beat X at both budgets. A full dynamic program also attains zero regret when all the transition data are available.

## Cost and Reproduction

Each search uses deterministic sequential halving with up to the named width and no root noise. Map workers look up a precomputed table. They count the initial row plus one transition per visit, including absorbing padding. A reads one step for every action. The network supplement and Tag's extra step prepare all forecasts up front. Delivery shares states, so actual row counts differ. With the right prior and wrong leaf at 128 visits, T took 1,837 evaluations and 10,065 simulated shipment steps. X took 1,929 and 10,507. A uses eight first steps and 56 simulated steps per contract. Z computes one prior. This comparison fixes visits and makes no timing claim.

Use Python 3.11 or later and Rust 1.101.0. The local check used Python 3.15.3 and one logical CPU on the shared machine [HW4](../../../../measurements/hardware.md) running x86-64 Linux. The builder copies the current library to temporary storage and uses `rustc --edition=2024 -Copt-level=2 -Cstrip=symbols`. The worker processes one decision at a time. Integer solvers in Rust and Python agree on every action value used to score a root. The program checks decisions and prints summaries without writing raw observations.

```sh
d=crates/bench/compare/compute/width/dispersion
python3 -BS "$d/test_dispersion.py"
python3 -BS "$d/run.py" --examples
python3 -BS "$d/run.py"
```

To include the Stations network add `--weights PATH_TO_STATIONS_F32` to the last command. The program checks the 50,180-byte model against its [recorded digest](../../parallel/neural/records.sha256). Add `--lint` to build with Clippy. Neither ordinary checks nor the default screen require a measurement archive.
