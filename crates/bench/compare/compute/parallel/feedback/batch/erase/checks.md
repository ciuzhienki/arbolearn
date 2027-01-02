# Exact Checks of the Order Estimator

The [protocol](protocol.md) allowed half an hour. The [fraction check](validate.py) ran in 64.34 s with 62.94 user CPU seconds, 0.40 system seconds, and peak RSS below 70 MiB on HW4. The [ordinary checks](test_erase.py) require no external data or builds.

| Conditioned Information | Distinct Records | Strict Reductions from Previous Step, Raw / Compressed | Median Ratio, Raw / Compressed |
|---|---:|---:|---:|
| [Mean](../gradient.md) | 21,884 | --- | --- |
| No list boundaries | 9,568 | 889 / 889 | 0.99729 / 0.99729 |
| Terminal support and ordinary order | 7,842 | 561 / 561 | 0.99368 / 0.99410 |
| First occurrences only | 5,947 | 889 / 889 | 0.83846 / 0.84574 |
| Unordered set | 3,723 | 828 / 828 | 0.98373 / 0.98525 |

There were 1,086 fixtures. Every comparison is a tie unless counted as strict. No risk increased. Ratios use all 889 cases with positive denominator. For each case the error is the **expected** squared coordinate distance, with a second calculation including the minimum second moment of compression into ⌊K/2⌋+1 slots. First occurrences versus Mean gave median ratios 0.78293 and 0.78581. Smallest ratios were 0.05887 rounded up. The largest ratios round to 1 despite strict improvements in exact arithmetic. These menus repeatedly use small counts and the same score grid. Their distribution is deliberate and cannot establish a population effect.

The independent [absorption calculation](oracle.py) enumerated 37,991 tagged records. Conditional on each terminal support it gave step 3 an independent terminal order with the exact first-occurrence probabilities for independent, identically distributed draws. The [positive recurrence](cuts.md) reproduced the probabilities, off-diagonal ordered weights, and gradients at each step, including all omitted repeats. A separate [alternating sum](set.md) reproduced the final unordered result. Using independent terminal positions instead of the conditional joint law biased 889 cases. Uniformly assigning list boundaries biased 881. Substituting the dense derivative only when the full menu was purchased biased 889.

## The Two Conditional Means Differ

A two-list counterexample already suffices. Use uniform prior on labels 0 through 3, floor 1/4, m=(1,2,3,4)/4 and x reversed. Order (3,2,1,0) has probability 33237/1656200. The first coordinate of step 4 equals −7340613/40514672. Direct conditioning of the original crossed statistic on O gives −199966319/1093896144. Even when the support determines the terminal histogram, knowing the terminal order can reveal the assignment to the earlier list. Ordinary discoveries accrue across lists, making that assignment relevant. See `test_conditioning_order_matters_even_for_two_lists`.

```sh
d=crates/bench/compare/compute/parallel/feedback/batch/erase
python3 -BS "$d/test_erase.py"
python3 -BS "$d/validate.py"
```

Continue to [check arithmetic and cost](numeric.md). Keep the set calculation as an exhaustive reference. Accuracy or time on the small menu grid cannot decide a user default.
