# How Many Descendants Should Each Label Get?

**Keep the conditional grouping. Do not adopt this allocation rule.** A separate batch for each degree of a polynomial can estimate a recursive value with mean squared error of order 1/B at a fixed positive penalty. At finite budgets the change in allocation often increased error. A useful [necessary condition](theory.md) survives the test. If buying fewer descendants does not open more labels, the equal width estimate with the same degree cutoff and weights has at most the same variance.

## The Comparison

The root actor can take 1/8 or enter. Entry reveals a label. At that label the actor can choose zero or a random sign. To value entry first take the conditional sign mean, then improve the decision between the two payoffs, then average the resulting values across labels. Use a uniform prior and a reverse KL penalty t. The [earlier calculation](../conditional/README.md) shows why the label matters and why more independent labels cannot remove every bias at fixed width.

The [protocol](protocol.md) sets a budget B of 64, 192, or 512. It costs one or twelve units to open a new label and one per independent sign at that label. Pay for every call, even a deterministic sign. The six label laws and four penalties give 144 cases. The planner knows the sign range and the cost model. It never receives the sign probabilities. Two retrospective controls use the evaluation results to choose a fixed rule.

- **Split** estimates separate terms of the [square root expansion](theory.md) on fresh labels. Term j needs 2j signs per label. The [allocator](allocation.py) sets every count in advance. At execution a row needs just a count of positives. Reduce the rows within a group, then take a weighted sum over groups.
- **Equal** uses the maximum width 2K at every label and estimates all K terms there. Both methods have the same mean on each law. Any difference in their mean squared errors comes from variance. They also share a correction that can produce estimates outside the range of the empirical action values.
- **Halves** uses [multilevel Monte Carlo](https://people.maths.ox.ac.uk/~gilesm/files/SLOAN80-056.pdf#page=7). It estimates the change from a coarse count to twice as many signs. It chooses all counts by minimizing a bound with no information about the law. That bound can be loose.
- **Shared** and **Local** try every feasible fixed width with a direct estimate, two bias corrections where available, and five amounts of smoothing. Shared chooses one width and rule across all six laws at the given penalty, label price, and cap. Local sees the individual law as well. Both minimize mean squared error in hindsight. Neither measures the performance of tuning on independent data.

## What the Budget Bought

The [analytic evaluation](exact.py) sums over the sign counts and label probabilities. The table gives arithmetic means across the 144 cases. The mean cap is 256 units. Width is the largest number of signs requested at a label, averaged across cases. The last column counts wins, ties, and losses for Split by mean squared error (MSE).

| Method | Entry MSE | Labels | Signs | Units | Width | Split vs Method |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Split | 0.01830 | 42.13 | 119.83 | 251.79 | 8.92 | |
| Equal | 0.01327 | 23.88 | 156.42 | 250.88 | 8.92 | 38 / 36 / 70 |
| Halves | 0.02919 | 51.63 | 103.63 | 253.33 | 7.58 | 130 / 0 / 14 |
| Shared (hindsight) | 0.00746 | 41.50 | 136.58 | 254.17 | 4.25 | 14 / 6 / 124 |
| Local (hindsight) | 0.00428 | 63.39 | 99.99 | 252.60 | 5.83 | 0 / 2 / 142 |

At a label price of one, Split had mean squared error 0.00703 against 0.00777 for Equal. At twelve these errors were 0.02956 and 0.01876. The same label count occurred in 54 cases. All 36 ties had t = 4 and K = 1, making the two methods identical. In 60 cases the cap limited the number of terms before the sufficient condition for the 1/B bound held. The general finite budget variance and bias bounds still apply.

**Largest gain against Equal.** At B = 64, t = 1/8, and label price one, Separate gives every label one fixed sign. The signs differ across labels. Split opened 16 labels and drew 46 signs. Equal opened seven labels and drew 56 signs. Error fell from 0.03747 to 0.01751. Yet a single sign per label cost 64 units for 32 labels and gave error 0.00781. Split lost to one sign in all 24 Separate cases. The [proof](theory.md) applies to every finite cap in this model.

**Largest loss against Equal.** At B = 64, t = 1/8, and label price twelve, Rare gives one label in sixteen a guaranteed negative sign. The others pay +1 with probability 10/16. Split bought three labels with two signs and one with four. Equal bought four labels with four signs each. Total costs were 58 and 64. Both biases were about −0.00021. Variance rose from 0.04011 for Equal to 0.10521 for Split. Buying fewer signs did not release enough budget for another label. Even at the cheaper label price, extra labels need not compensate for losing conditional information. On Fair all labels face the same fair coin. Split never beat Equal there.

## A Second Implementation with Real Draws

The [simulator](simulate.py) opens an opaque label and returns only a sign callback. It charges the two operations independently and refuses to overspend. The executable rules use direct counts of balanced pairs and probabilities of partitions into halves. The analytic evaluator instead builds count tables by averaging after deletion of one observation. The [audit](test_stratified.py) compares every usable count in the 89 selected tables. The largest difference was below 1.8 × 10⁻¹⁵. It also checks the label count restriction and the failure on Separate.

For each rule the simulator made 18,432 decisions in 128 paired repetitions of each case. The four rules used the same streams by call index. The combined cap per rule was 4,718,592 units. Score the root choice with the true local policy after entry. Wrong is the frequency of a different greedy choice from the oracle. Severe is the frequency of losing at least 1/8. Policy error measures absolute error in the updated entry probability.

| Rule | Label Calls | Sign Calls | Units | Entry MSE | Wrong | Regret | Severe | Policy Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Split | 776,448 | 2,208,768 | 4,641,024 | 0.01843 | 17.26% | 0.01217 | 3.85% | 0.04693 |
| Equal | 440,064 | 2,883,072 | 4,624,128 | 0.01350 | 15.68% | 0.01065 | 2.99% | 0.03890 |
| Halves | 951,552 | 1,910,016 | 4,669,440 | 0.02966 | 22.29% | 0.01742 | 7.10% | 0.05918 |
| Shared (hindsight) | 764,928 | 2,517,504 | 4,684,800 | 0.00748 | 13.69% | 0.01045 | 3.54% | 0.03354 |

The table below subtracts the control's regret from Split's. Smaller is better. Each paired difference in case i lies between minus and plus the true gap gᵢ in absolute units. For C cases and R repetitions, Hoeffding's inequality gives a simultaneous 95% radius of `√(2 log(120) Σ gᵢ² / (R C²))` after Bonferroni correction over three comparisons. This assumes independent random streams across cases and repetitions. The intervals cover simulation error on the stated laws only.

| Control | Mean Change | Simultaneous Interval |
| --- | ---: | ---: |
| Equal | +0.00151 | [−0.00222, +0.00525] |
| Halves | −0.00525 | [−0.00899, −0.00152] |
| Shared | +0.00172 | [−0.00202, +0.00545] |

Only the comparison with this particular multilevel rule resolves a difference. Arithmetic, scheduling overhead, wall time, and device costs lie outside the call budget. The comparison shows no general reason to raise the complexity of a search backend. The practical result is a test for rejecting an allocation before spending any calls.

## Reproduce

Use Python 3.11 or newer from the repository root. The scripts need only the standard library and the [earlier decimal reference](../conditional/conditional.py) for one test. They generate all inputs. The protocol SHA-256 before the calculation was `e441bde894b3f3b5498eaf3faef673c9be0a10351b5a41e9513caed6c25df3af`.

```sh
d=crates/bench/compare/compute/parallel/stratified
python3 -BS "$d/test_stratified.py"
python3 -BS "$d/test_stratified.py" --audit
python3 -BS "$d/exact.py"
python3 -BS "$d/exact.py" --cells
python3 -BS "$d/simulate.py"
```
