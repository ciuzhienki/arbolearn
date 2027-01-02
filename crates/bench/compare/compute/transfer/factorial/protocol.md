# Separate Exploration from the Source Weight Rule

This is a **post hoc diagnostic** of the [guard layout study](../layout/README.md). We saw both panels before choosing this question. A separate [development grid](../../../../measurements/samples.md) (`../matched/grid.tsv`) also suggested sensitivity to the bonus on BE under other laws. Lock the following six cells, contrasts, and scripts before computing the missing combinations. These intervals cannot account for the choice of question. No new blind evidence, tuning, or default decision follows.

## Complete the Four Combinations

Keep the [exact tapes and assignments](../layout/protocol.md#paired-intervention), 48 stages, guard probability 0.78, and slip rate 0.09. Each map uses the same 768 histories. The original and swapped partitions put the paying routes together or apart. The control separates E from both old destinations. AE and BE are related by a label symmetry in the partition table.

Each policy predicts guard behavior from the last four deliveries. E starts the source estimate at weight one half and updates the weight after each attempt at that destination. Q keeps weight one quarter. For a predicted delivery rate `p`, a destination with `n` previous attempts, and a predicted interception probability `d`, score each route by `(p + b / sqrt(1 + n)) × (4 − 3d)`. Compare `b` of 0 and 0.25. This gives the bonus more influence on routes with lower predicted danger. Keep raw E25 and Q0 trajectories from the prior experiment. Run only E0 and Q25 with the same seeds and menus. Reconstruct setup once per history, charge it again, and count each new decision, primitive step, route score, and likelihood update. Replay all four paths independently and verify the original stream hashes. The cost ledger counts new calls only. Report the previous costs alongside it. Check every source, seed, layout, and action. Use both complete panels without exclusion or replacement. Subsequent analyses remain exploratory.

## Paired Diagnostics

Subtract integer point totals before dividing by 384 stages over eight tapes in each history. Average the history differences. Compute five contrasts within each of the six cells.

| Name | Difference |
|---|---|
| `rule0` | E0 minus Q0 |
| `rule25` | E25 minus Q25 |
| `bonus_e` | E25 minus E0 |
| `bonus_q` | Q25 minus Q0 |
| `interaction` | `rule25` minus `rule0`, equal to `bonus_e` minus `bonus_q` |

For each map, subtract the together cell from the primary split cell for `rule0`, `rule25`, and `interaction`. This gives six more paired contrasts. Keep the control cells separate. As a descriptive identity, the original E25 minus Q0 difference equals the average of the two rule effects plus the average of the two bonus effects. Averaging the two paths divides the interaction equally by convention.

Use the [stratified standard error](../layout/protocol.md#decisions) and two-sided normal intervals at Bonferroni error `0.025 / 36` each. Mark a direction only with positive standard error, both panel means strictly on that side of zero, and the whole interval on that side. At each shared bonus, call a reversal present only if both maps have positive rule effects in the primary split cell, negative effects in the together cell, and positive differences between these cells. A missing direction does not establish equivalence. Treat both flags as descriptive. A change in flags alone cannot show that the bonus changes the effect of a rule. Use the interaction for that comparison and its split minus together difference to assess whether the interaction changes across assignments.

For the 24 direct policy comparisons, give exact one-sided Clopper-Pearson upper bounds at error `0.025 / 48` per instructor quality and cell for a loss by the first policy above 12 cumulative points averaged across eight tapes. This requires a total below −96. Report the reverse counts, losses on single tapes in both directions, and worst values descriptively. The two families nominally share 5% error within this diagnostic. Changing a bonus or source weight rule can change which guard outcomes the policy sees. These comparisons keep graph probes fixed and cannot separate the effect of initial weights from subsequent updates.

## Checks before Collection

Each mean interval assumes the stratified normal approximation describes the tails. A few large, rare losses could break that approximation. Also report a separate sensitivity analysis with two-sided Hoeffding bounds for independent histories at the same nominal error per mean. Add and subtract `R × sqrt(2 × log(72 / 0.025) / 768)` from each mean. The absolute bound R is 4 for direct differences, 8 after a second subtraction, and 16 after a third. Use these intervals only to show sensitivity to distributional assumptions. They do not enter the direction flags.

Bonferroni allows dependence between contrasts. These two symmetric reward maps on shared histories do not supply independent replications. Selection after seeing E25 minus Q0 can bias both components of that difference. All interpretations remain descriptive.

The first local fingerprint was `98195676adc34dca754936f6c4742405f0ce213818c29a8c73396dbc0bf1cc21`. After two reviews and synthetic checks, we changed contrast arithmetic to preserve exact ties, expanded tests, added reverse counts and bounded intervals, and clarified interpretation. The revised fingerprint covers these changes before running the two missing policies. These fingerprints provide no independent timestamp.
