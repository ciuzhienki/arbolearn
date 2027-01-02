# When a Longer Search Chooses a Worse Move

**The two proposed actions were always available for comparison.** Across 1,536 fits, the two budgets chose different moves in 3,930 states. The 128-visit tree had sampled both moves in every disagreement. Replacing the final recommendation with the higher tree Q of that pair still left 413 fits below the short policy, up from 405. The fitted one-step comparison reduced the count to 212. It also introduced new losses on both grids. Keep the default unchanged.

The [preregistered experiment](action-cross-protocol.md) holds the two candidate actions fixed at each state. The model for search and priors uses observation stream A. The critic uses a separate stream B. Each task has two panels of 256 paired fits. A score is the expected return from reset over 512 transitions at discount 0.9 under the true dynamics.

## Compare Five Complete Policies

* **S** and **L** use the original recommendations at 8 and 128 visits.
* **Q** compares the two actions' Q estimates on the frozen long tree.
* **F** backs up both actions under A with S as the continuation under A.
* **T** uses the true dynamics for both the backup and the continuation. It serves as an offline check.

Q, F, and T select the long move only on a strictly positive gap. Each uses its own selected action at every visit when we score the complete policy. The short continuation enters the comparisons for F and T only. No policy can choose a third move.

| Task | Panel | S | L | Q | F | T |
|---|---:|---:|---:|---:|---:|---:|
| Cliff | 9000 | −10.083782 | −10.081465 | −10.078645 | −10.065655 | −9.971621 |
| Cliff | 9001 | −10.004972 | −10.042568 | −10.021385 | −10.044181 | −9.981997 |
| Contracts | 9000 | 7.752484 | 7.791086 | 7.791086 | 7.791086 | 7.870387 |
| Contracts | 9001 | 7.800590 | 7.836409 | 7.836409 | 7.836409 | 7.876883 |
| Lake | 9000 | 0.041093 | 0.048272 | 0.047873 | 0.045641 | 0.049199 |
| Lake | 9001 | 0.041088 | 0.047763 | 0.047299 | 0.045652 | 0.049014 |

### What Each Change Buys

Read a column as a change in policy. For example, Q − L replaces only the readout. F − Q replaces estimates inside a partial tree with complete backups of two actions under a single continuation. T − F changes the model in both the first transition and that continuation. The last three columns sum to T − L before rounding. These comparisons allow the distribution of future visits to change.

Each entry gives the paired mean ± standard error over 256 fits. The counts in parentheses give gains and losses with magnitude above 1e−9. The remainder are ties. The [full summaries](../../../crates/bench/measurements/samples.md) (`data/action-cross-summary.csv`) include medians, both extreme seeds, and the range of means after dropping any one fit. All comparisons are descriptive. There is no test for promotion across these multiple comparisons.

| Task | Panel | L − S | Q − L | F − Q | T − F |
|---|---:|---:|---:|---:|---:|
| Cliff | 9000 | +0.002316 ± 0.094226 (102/154) | +0.002820 ± 0.003164 (5/33) | +0.012990 ± 0.087803 (216/37) | +0.094034 ± 0.045802 (213/0) |
| Cliff | 9001 | −0.037595 ± 0.029640 (110/146) | +0.021183 ± 0.021633 (3/33) | −0.022796 ± 0.023401 (211/39) | +0.062184 ± 0.029097 (200/0) |
| Contracts | 9000 | +0.038603 ± 0.032861 (31/28) | 0 ± 0 (0/0) | 0 ± 0 (0/0) | +0.079301 ± 0.019105 (28/0) |
| Contracts | 9001 | +0.035819 ± 0.022927 (26/20) | 0 ± 0 (0/0) | 0 ± 0 (0/0) | +0.040475 ± 0.011006 (20/0) |
| Lake | 9000 | +0.007179 ± 0.000622 (154/26) | −0.000399 ± 0.000126 (0/14) | −0.002232 ± 0.000373 (17/62) | +0.003558 ± 0.000442 (87/3) |
| Lake | 9001 | +0.006675 ± 0.000644 (156/31) | −0.000464 ± 0.000170 (3/12) | −0.001647 ± 0.000396 (14/50) | +0.003362 ± 0.000426 (78/3) |

### How Often Each Policy Falls Below S

Each cell gives the count out of 256 and the average shortfall across **all** 256 fits. A policy that beat S contributes zero to this average.

| Task | Panel | L | Q | F | T |
|---|---:|---:|---:|---:|---:|
| Cliff | 9000 | 154 / 0.104375 | 159 / 0.101392 | 64 / 0.000697 | 0 / 0 |
| Cliff | 9001 | 146 / 0.053468 | 152 / 0.032311 | 56 / 0.042874 | 0 / 0 |
| Contracts | 9000 | 28 / 0.079301 | 28 / 0.079301 | 28 / 0.079301 | 0 / 0 |
| Contracts | 9001 | 20 / 0.040475 | 20 / 0.040475 | 20 / 0.040475 | 0 / 0 |
| Lake | 9000 | 26 / 0.000545 | 26 / 0.000565 | 21 / 0.000585 | 0 / 0 |
| Lake | 9001 | 31 / 0.000871 | 28 / 0.000871 | 23 / 0.000674 | 0 / 0 |

On the cliff, Q removed two losses below S and introduced 13 across the two panels. F removed 192 of the original 300 losses and introduced 12. On the lake F removed 22 losses and introduced nine. F had fewer losses than L in both lake panels, yet the average shortfall grew on 9000.

T never fell below S. It beat L in 628 fits, tied in 887, and lost in 21. On lake fit **9000122**, the long move at state 0 was slightly worse if followed by S. T kept the short move there. L gained enough elsewhere, including at state 8, to earn 0.05803 against 0.05096 for T and 0.03957 for S. Improving local decisions against S gives a guarantee relative to S alone.

## Follow the Extreme Changes

Two cliff cases show why the sign of an average can mislead.

* **9000123.** S earned −9.96707 and L earned −28.48158. At state 25 both moves had 48 visits. The tree favored left over up by 0.30776. Later decisions contributed +0.34172 to this gap. Comparing the moves under A with the same continuation instead gave −0.02711. With the true dynamics the gap was −33.01436. The state cost 18.51765 points after weighting by visits. Q still scored −27.67215. F scored −9.96525. Dropping this fit changes the panel mean of F − Q from +0.01299 to −0.05640.
* **9001031.** At state 14 the long move, down, had 48 visits against 16 for up. The tree Q gap of −0.59047 favored up. Q recovered 5.53749 points over L. F chose down with a fitted gap of +0.00392, even though the true gap was −11.45609. Dropping this fit reverses the panel mean of Q − L from +0.02118 to −0.00045. F beat Q on 211 fits and lost on 39 in this panel, but its mean difference remained negative after every single omission.

On lake fit **9000197**, state 4 was the only disagreement. Both the tree (+0.00781) and the fitted comparison (+0.00694) preferred the long move. The true gap was −0.02553. Its expected discounted visits of 1.21154 turned this into a loss of 0.03094. A different readout or a fixed continuation under the same model left this loss intact.

## Explain L − S at the Visits L Actually Makes

The [state records](../../../crates/bench/measurements/index.md#budget-action-cross) give long minus short action gaps on the same 128-visit tree. The [explanation](../../../src/search/_outcome/_explain.rs) uses S's fitted continuation as its reference. Let d be the state's discounted visits under L. Sum these contributions within each fit, then average over fits.

* **Tree** is d times the tree Q gap.
* **Predictions**, **choices**, and **chance** subtract the corresponding tree terms, weighted by d. Predictions include evaluations when expanding internal nodes. Choices are later moves relative to the reference. Chance measures how the tree covered model outcomes.
* **Model** adds d × (true gap − fitted gap), using S on both sides. It includes errors in the continuation as well as in the first transition.

The first five terms add to L − S up to numerical error. The last two columns separately sum negative and positive [finite-horizon contributions](../../../src/rl/mdp/_policy/_comparison.rs) before averaging. A fit with both helpful and harmful moves contributes to both columns. These signed amounts differ from whole-policy shortfalls or the effect of reversing one move.

| Task | Panel | Tree | Predictions | Choices | Chance | Model | Negative | Positive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cliff | 9000 | +0.706918 | +0.001247 | −0.714603 | −0.000609 | +0.009364 | −0.116633 | +0.118949 |
| Cliff | 9001 | +0.637179 | +0.000512 | −0.644959 | −0.000501 | −0.029827 | −0.061113 | +0.023518 |
| Contracts | 9000 | +0.189300 | +0.138093 | 0 | 0 | −0.288790 | −0.079301 | +0.117903 |
| Contracts | 9001 | +0.129252 | +0.094869 | 0 | 0 | −0.188302 | −0.040475 | +0.076294 |
| Lake | 9000 | +0.008044 | −0.003163 | −0.000293 | −0.000649 | +0.003241 | −0.001154 | +0.008333 |
| Lake | 9001 | +0.007327 | −0.002702 | −0.000456 | −0.001066 | +0.003571 | −0.001346 | +0.008021 |

On cliff 9000 the tree and later choices almost cancel. The model correction alone averaged +0.00936, with −0.11416 and +0.12352 from its negative and positive parts. On 9001 the corresponding parts were −0.05857 and +0.02875. The small net effect of a term can hide large errors of both signs. A tree term describes a fixed allocation. It cannot predict where a search with a different model would spend its visits.

## Check Dependence and Depth After the Experiment

These checks are exploratory. For each grid, correlate the signed contributions above across all 256 fits per panel, including zeroes. The tree and choices terms on the cliff had Pearson correlation −0.9998 on both panels. The tree term correlated only +0.118 and +0.089 with actual L − S. On the lake, the predictions and model corrections correlated −0.720 and −0.707. The terms share the same actions, visits, and references. Treating them as independent would miss the cancellation. The records do not isolate a depth effect on either grid.

### More Visits to a Forced Chain

Contracts has no later choice. The 105 disagreements all favored L under Q and F. Both policies repeated all 48 losses of L. The [forced chain formula](calibration.md#how-depth-repeats-a-model-error) gives a separate way to study depth. With n visits to each of the two arms, the tree gap interpolates between the initial critic gap and the gap from indefinitely repeating the fitted payments.

```text
w(n) = (1 − 0.9ⁿ) / (0.1 n)
g(n) = f + w(n) (b − f)
```

Here f is the gap from repeating the fitted payments and b the gap from using the critic after the opening. The formula approximates the finite-horizon f by its limit. At 512 transitions its error is below the [tail bound](action-cross-protocol.md#check-the-approximation). In 102 disagreements both arms had 39 visits, so w fell from 1 at one visit to 0.2522. We can recover b from the recorded prediction term and f. In 100 of those pairs b favored S. The other two were ties at tolerance 1e−9. At 39 visits all favored L, including 46 losses. The remaining three pairs had 15 and 39 visits and require separate weights. They remain in every main table.

At **9000171**, the comparison of contract 4 with contract 0 gave b = −1.125 and f = +1.6875. Equal visits give a gap of −0.06696 at 11 visits per arm and +0.00569 at 12. The observed gap at 39 visits was +0.97819. The true gap was −2.86511. Increasing depth put more weight on the same estimated payments without sampling another contract.

Within these equal-visit disagreements, errors in the gap at 39 visits correlated +0.965 and +0.938 with the fitted gap errors. Their correlations with the one-visit errors were +0.609 and +0.542. These are conditional correlations with a shared true gap. The one-visit calculation holds the candidates fixed. It does not replay the eight-visit search or measure error on all legal actions.

## Verification and Reproduction

The [protocol](action-cross-protocol.md#reproduce-and-read-the-tables) includes the Rust command and the optional [standard-library checker](../../../crates/bench/compare/budget/action_cross.py). The [1,536 fit records](../../../crates/bench/measurements/index.md#budget-action-cross) include 528 fits with identical policies at both budgets. The state records include 43 disagreements with zero discounted visits. Missing comparisons numbered zero of 3,930 states and zero of 1,536 fits.

The two streams supplied 3,276,800 observations outside calibration. Each budget used 25,088 initial rows. S used 200,698 recurrent rows and L used 3,045,050. Q used the same tree. F also needed a policy evaluation and 7,860 one-step action backups across the fits. The diagnostics include additional offline evaluation and explanation.

The largest policy residual was 1.78e−14, the largest tree discrepancy 1.42e−14, and the largest sum of absolute state errors 5.47e−15. The exact-arithmetic tail bound was 3.82e−18. Rounding exceeds that bound. The minimum improvement across states for both F on its own model and T under the true dynamics was zero on every fit.

Repeat the exploratory correlation checks from the repository root with Python 3.10 or later. The results follow panel order 9000, 9001.

```python
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

folder = Path("docs/performance/budget/data")
def records(kind):
    with (folder / f"action-cross-{kind}.csv").open() as rows:
        yield from csv.DictReader(rows)

groups = defaultdict(dict)
for fit in records("cases"):
    groups[fit["panel"], fit["task"]][fit["seed"]] = []
for row in records("states"):
    groups[row["panel"], row["task"]][row["seed"]].append(row)

def weighted(rows, key):
    return math.fsum(float(r["visits"]) * float(r[key]) for r in rows)

def corr(x, y):
    return round(statistics.correlation(x, y), 5)

for (panel, task), fits in sorted(groups.items()):
    if task == "Contracts":
        pairs = [r for rows in fits.values() for r in rows
                 if r["n_short"] == r["n_long"] == "39"]
        w = (1 - 0.9**39) / 3.9
        f = [float(r["fit_gap"]) for r in pairs]
        b = [v + float(r["predictions"]) / w for v, r in zip(f, pairs)]
        t = [float(r["true_gap"]) for r in pairs]
        q = [float(r["q_gap"]) for r in pairs]
        def errors(gaps):
            return [x - y for x, y in zip(gaps, t)]
        print(panel, task, len(t), sum(x < -1e-9 for x in b),
              sum(x < -1e-9 for x in t), corr(errors(q), errors(f)),
              corr(errors(q), errors(b)))
    else:
        def totals(key):
            return [weighted(rows, key) for rows in fits.values()]
        if task == "Cliff":
            q = totals("q_gap")
            actual = [math.fsum(float(r["contribution"]) for r in rows)
                      for rows in fits.values()]
            print(panel, task, corr(q, [-v for v in totals("choices")]),
                  corr(q, actual))
        else:
            model = [x - y for x, y in zip(totals("true_gap"), totals("fit_gap"))]
            print(panel, task, corr([-v for v in totals("predictions")], model))
```
