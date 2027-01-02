# Reading Cost and Decision Checks Together

Run [`qualification.join(tables)`](qualification.py) on the combined [decision](quality.md) and [timing](criteria.md) tables. It adds fields to `contrasts` and `screen` while preserving every original timing decision. Each primary and secondary comparison uses the same left and right order in both tables. Join the audit by service size, budget, empty squares, and both routes. A single audit supplies both CPU allowances and both timing versions. Never count that audit twice in one comparison.

## What Qualifies

| Suffix at 5% | Meaning |
| --- | --- |
| `pass_5` | The timing criteria hold. |
| `return_5` | Timing qualifies and the chosen moves have equal exact outcomes on every paired root. |
| `discrete_5` | Timing qualifies and actions, visits, active events, and work counts match on every paired root. |

Use the same definitions at 10%. Prefix each suffix with one of two scopes.

- **`raw_`** applies the timing criteria at the same physical model budget. Both paths pay for every root, expansion wave, and padding row.
- **`conservative_`** requires the raw result and the sensitivity check that deducts measured whole padding waves on each CPU path. It retains partial waves. Pure GPU pairs use the raw result alone.

For example, a left GPU time of 90 against a right CPU time of 100 gives a raw ratio of 0.90. Removing 20 units of complete CPU padding gives 90/80 = 1.125. The second comparison changes the amount of charged work. It cannot predict the time of an implementation that skips inference. The original `pass_5` and `pass_10` in `contrasts` refer to the row's own timing version. Both versions carry the same joined fields.

In `screen`, each new timing or joint flag requires all four combinations of visit budget and empty squares. Corresponding `_cells` fields count the qualifying combinations. One failing cell rules out a service claim at that threshold. The original `all_5` and `all_10` remain timing checks under the conservative rule.

Check `equal_return` and `discrete_identical` separately. A tied move can change the tree while preserving the outcome. Only the latter check can support a claim about matching decisions and work. Neither proves exact agreement of floating-point outputs. Keep the [protocol](protocol.md) requirements for routes that must agree exactly.

`better`, `worse`, and `severe` count improvements, regressions, and wins turned into losses on the left. The service counts sum root and budget pairs across the four cells. The same board appears at two budgets. `worst_loss` takes the largest paired regression. A win that offsets a loss in the mean cannot restore equal outcomes.

## Paired Tail Risk

The timing test uses the ratio of the two marginal 95th percentiles. `raw_tail_risk` and `adjusted_tail_risk` independently flag a 95th percentile of **paired ratios** above 1.05. Report both with the result. These warnings leave the timing criteria unchanged. A service flags any affected cell and counts those cells in the matching `_cells` field. An absent adjustment gives `NA`. The original `paired_tail_over_5_cells` counts the union. The narrower `tail_warning_cells` covers two-core queue comparisons.

With 12 batch timings the nearest rank is the maximum. Opposite slow requests can give a marginal ratio of 190/200 and a paired maximum of 190/100. For 96 single requests use the 92nd sorted value. Run `python3 -BS test_qualification.py` here to reproduce the
[synthetic checks](test_qualification.py).
