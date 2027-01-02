# How Rounding Changes a Search Decision

**Two CPU searches can choose different actions after seeing exactly the same samples.** In 27 of the 31 distinct [disagreements](../waves/README.md#verification), the two choices had equal priors, equal visit counts, and equal sums of sampled returns in integer ticks. In the other four, a tie during allocation changed which paths the searches visited.

## Six Visits

Give a single player two equally likely actions, zero initial rewards, and unit discounts. Action 0 leads to an estimate of −1, followed by a reward of 1. Action 1 leads to an estimate of 1, followed by zero reward. Both lead next to a state with zero value and zero rewards forever. Sequential halving gives each action three visits.

| Root Action | Samples | [Generic Mean](../../../../../../src/search/_backup/_mean.rs) | [Device Mean](../../../../../device/src/kernel/backup.rs) |
| --- | --- | ---: | ---: |
| 0 | −1, 1, 1 | 0.3333333333333333 | 0.3333333333333333 |
| 1 | 1, 0, 0 | 0.3333333333333333 | 0.33333333333333337 |

The generic search [sums child values by visit count](../../../../../../src/search/_backup.rs) with the initial prediction and scales the sum by the reciprocal count. It breaks this tie in favor of action 0. The device library updates a running mean after each sample. On action 1, the last step computes `0.5 + (0 - 0.5) / 3`, which rounds one binary64 step higher. It picks action 1. Both estimates represent a sample mean of one third. The true returns with optimal continuation are 1 and 0.

## Action Quality Across Four Maps

The [comparison](../waves/bridge.py) covered 8,192 map, start, and budget combinations for each method. The [fixed control C](../waves/fixed.rs) uses T16 on Tag at 128 visits, so ten disagreements appear in both counts. This post hoc replay covers only the 31 distinct disagreements. The device library ran on the CPU. Its [CPU and CUDA actions](../waves/README.md#verification) agreed throughout the original comparison.

The [integer solver](../waves/oracle.py) gives the best return after each forced action. Regret is the difference from the best root return. One tick equals 1/32 of a reward unit. Each pair below gives the device result first and the generic result second.

| Disagreements | Count | Better Return | Equal Returns | Optimal Actions | Total Regret in Ticks |
| --- | ---: | ---: | ---: | ---: | ---: |
| T16 | 21 | 3 / 2 | 16 | 19 / 18 | 3 / 4 |
| C | 20 | 2 / 2 | 16 | 17 / 17 | 4 / 3 |
| Shared | 10 | 2 / 0 | 8 | 10 / 8 | 0 / 2 |
| Distinct | 31 | 3 / 4 | 24 | 26 / 27 | 7 / 5 |

[Expansion paths](../../../../measurements/samples.md) (`summary.tsv`) matched in order for 12 cases. Another 15 visited the same paths in a different order. For those 27 cases, the largest absolute difference in any visited root estimate was 2⁻⁵³ reward units. Whenever the order changed, the first difference was between root actions with identical prior weights, visit counts, and exact sample sums.

The four changes to the set of paths all occurred on Stations in panel B at 128 visits. At start 575 with four candidates, actions 7 and 29 each had six visits and a sum of 20 ticks. The generic search visited action 7 next. The device search visited 29 first. At the seventh visit to action 7, the local histories were identical. The sum of squared prediction errors across the tree was 142 in both searches. The counts were 26 and 27, so the scales were `sqrt(142 / 52)` and `sqrt(142 / 54)` ticks. Replaying the local allocation with those scales picks actions 24 and 5, respectively. The two final root choices had equal true returns.

These cases show why changing the final tie break alone can miss a difference earlier in search. Rounding either mean to a fixed tolerance could erase genuine small advantages. The selection of cases rules out a general comparison of the estimators.

## Reproduce on a CPU

The [arithmetic test](test_review.py) uses Python 3.11 or later and the standard library. The full replay also needs Rust and the cached [device dependencies](../waves/build.py). Run from the repository root.

```sh
d=crates/bench/compare/compute/parallel/rounding
python3 -BS "$d/test_review.py"
work=$(mktemp -d)
python3 -BS "$d/build.py" --work "$work"
python3 -BS "$d/review.py" "$work/replay" | diff -u "$d/summary.tsv" -
```

The [index](review.py) stores only the case identifiers. The [worker](replay.rs) tracks each expansion through public model callbacks and checks the entire device report against the packed table. The reviewer reconstructs samples from the paths and checks the first divergence, the final ties, and the allocation at start 575. The original [full comparison](../waves/bridge.py) establishes coverage outside this index.
