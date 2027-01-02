# A Separate Batch for Each Polynomial Degree

Freeze before computing the new schedule tables or drawing any signs. This is a feasibility calculation on known laws. The [conditional value and its bias correction](../conditional/bounds.md) are prior work. No held-out test or change of search defaults is planned.

## Target and Access

Stopping pays 1/8. Entry draws a fresh label. At the label, compare zero to a sign with unknown positive probability q. Take the chance expectation before the local policy update. Use a uniform prior, no prediction vote, unit discount, and reverse KL penalty t at both decisions. With μ = 2q − 1, the target entry value is

```text
F = E_label f(μ),     f(x) = (x + √(t²+x²) − t) / 2.
```

Score a greedy root choice by the true value of the better root action less that of the chosen one. Stop on ties. Both use the exact local policy after entry. Also measure absolute error in the probability of entry under a second update at the root.

A budget B pays a units for every new label and one unit for every fresh independent sign at that label. Only the simulator sees q and the law. No pooling across labels or querying an already closed label. The zero payoff and the stopping amount are given. Keep the longest group, label count, sign count, and unspent budget. This cost model does not measure elapsed time.

Use every combination of B in {64, 192, 512}, a in {1, 12}, t in {1/8, 1/2, 1, 4}, and the following laws. Each pair gives the label mass first and q second, both in sixteenths. The first three laws share a fair marginal sign.

| Law | Pairs |
| --- | --- |
| Fair | (16, 8) |
| Separate | (8, 0), (8, 16) |
| Diffuse | (8, 4), (8, 12) |
| Rare | (1, 0), (15, 10) |
| Skew | (9, 1), (5, 7), (2, 15) |
| Favorable | (4, 8), (8, 12), (4, 16) |

## Schedules

Use the [earlier coefficients](../conditional/bounds.md) with `c = √(1+t²)`, `d = c−t`, `ρ = 1/c²`, and `pⱼ = aⱼ/d`. Take the smaller of these two positive integers for K.

1. Largest k with `k(a+k+1) ≤ B/2`.
2. Smallest k with `(1+t²)^(2k) ≥ B/(a+2)`.

**Split.** In group j from 1 through K use 2j signs per label and cost `cⱼ = a+2j`. Let `wⱼ = pⱼ` for j ≥ 2 and give the remaining mass to the first group. Reserve one label per group. Out of the remaining L units buy `floor(L wⱼ / cⱼ)` further labels per group. Spend any remaining whole first group costs on that group. Use a separate independent set of labels at each degree. Estimate each group mean from `[mean(signs) + d(1−Wⱼ)] / 2` with the average product W over j disjoint pairs. Combine with weights w and add the earlier offset `B_K = min(d³/4, T_K)/4` once. No clipping or tuning.

**Equal.** Spend the same cap on as many labels with 2K signs as possible. Apply the earlier paired correction within each label. The two schedules should have identical mean estimates. Compare variance and squared error separately.

**Halves.** Compare a multilevel estimate using widths n = 1, 2, 4, and so on. At width one take f of the sign. At larger widths subtract the average of f at two half means from f at the full mean. Average over all partitions into halves conditional on the positive count. Use independent labels per level and add the level averages. Among all feasible consecutive prefixes and positive integer sample counts per level minimize

```text
min(d/2, 1/(4 t n_max))² + Σ_n v_n / count_n
v_1 = 1/4,    v_n = min(d²/16, 3/(16 t² n²))   for n ≥ 2.
```

Use the smaller final width on ties and then the smaller count at the highest differing width. This control sees only the bounds. Verify them analytically.

**Shared and Local.** For every feasible fixed width n, spend the cap on whole labels of cost a+n. Compare f of the sign mean, ordinary deletion of one sign for a jackknife correction, the paired correction, and f after adding 1/8, 1/2, 1, 2, or 4 to both sign counts. Skip the two corrections at n = 1. At each (B, a, t), Shared picks one width and rule by least average mean squared error across all six laws. Local picks separately per law. Break ties by smaller n and then listed order. Both use evaluation scores in hindsight. No claims about transfer follow from either.

## Analytic Checks

The primary metric is mean squared error for F. Integrate over labels and binomial counts. Verify the equal expectations, the bounds, and the cap. Compare Split to all four controls by wins, ties, and losses with absolute tolerance 10⁻¹². Show mean errors, costs, the largest increase and reduction in squared error against Equal, and any loss against the simple one-sign rule on Separate. Report deterministic failures and weak regimes. This finite grid cannot prove a rate. Derive a bound for fixed t and a, distinguish an expected cost construction from the hard limit, and discuss variation in the labels and penalties.

Use binary64 for the grid. Check tiny inputs against ordered enumeration, check the paired correction against the separate decimal reference, and compare the independent executable estimators on possible counts. Resolve errors above 10⁻¹¹ before reporting. No survey of alternative cutoffs after observing the table.

## Executable Check

Use all 144 cases and 128 independent repetitions per case. Pair Split, Equal, Halves, and Shared on the same two streams by call index. Local remains a calculation with access to the law. For each case and repetition start separate Python `random.Random` streams for labels and signs. Seed each with the big-endian integer of SHA-256 on the ASCII string `stratified-v1/B/a/t/law/i/stream` using slash separators, substituting integer B and a, t written as `0.125`, `0.5`, `1`, or `4`, the case-sensitive law name, the zero-based repetition i, and `label` or `sign`. Use one `getrandbits(4)` draw per call against integer thresholds. Take the first cumulative weight above the draw for a label. Every draw opens a fresh label or consumes one sign, including deterministic outcomes.

Report the empirical squared error, wrong choice rate, mean regret, probability of losing at least 1/8, and probability error. Give simultaneous 95% Hoeffding intervals for three paired differences in mean regret using Bonferroni and each case's true gap as an absolute bound on the difference. Assume independent streams across cases and repetitions. Apply the same tie tolerance to greedy calls. These checks support implementation review. They cannot justify a production choice. Stop after the stated comparison.
