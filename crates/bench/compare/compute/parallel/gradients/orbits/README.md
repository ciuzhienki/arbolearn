# Integrate the Grouping of a Bounded Backup

The [reference](windows.py) averages the [bounded anchor](../bounded/proof.md) over possible groupings of the same tickets. Keep the original lists and acceptance draws for play. All three functions take `(prior, low, high, lists, answers)`, with one integer multiplier per paid label in `answers`. Each returns a sparse probability vector. For the scalar, divide the weighted sum of the paid returns by the actual floating mass.

Assume fixed scores, positive normalized prior p, common bounds with `s = low/high` strictly between zero and one, and K independent lists. The tickets have independent labels drawn from p. Each ticket independently ends its list with probability s. Conditional on N total tickets, every positive composition into K lengths has the same probability. It is independent of the labels.

## Three Conditional Means

For one held list let E contain every label whose occurrences all lie in that list. The pilot contains the other paid labels. The anchor integrates over the order of the remaining tickets, which are exactly the global occurrences of E. Thus the histogram of the whole packet and the set E determine the contribution. The code merges repeated sets before evaluating the anchor.

**Paired.** Join lists 1 and 2, then 3 and 4, and so on. Retain the resulting ordered strings and any final unpaired list. Each joined string of length t has a uniform interior cut. The other cuts have no effect on either contribution from this pair, since they preserve the pilot labels outside the pair. Average the t−1 prefixes and t−1 suffixes. This computes the conditional mean of the whole anchor without a product of cut counts.

**Cyclic.** Retain only the circular order of the concatenated labels. Each of N starts is equally probable, including repeated rotations of a periodic string. At any fixed lengths each held list starts uniformly around the circle. The lengths have identical marginal laws. Thus we need just one window, averaged over every start and length. A length j from 1 through N−K+1 occurs in `C(N−j−1,K−2)` of the `C(N−1,K−1)` compositions for the first list. Here C is a binomial coefficient.

**Histogram.** Retain only the counts. For a fixed nonempty set of labels with m total tickets, the chance that all belong exclusively to the first list is

```text
q_m = sum_j C(N−j−1,K−2) C(j,m) / [C(N−1,K−1) C(N,m)]
    = C(N−m,K−1) / [C(N−1,K−1) C(m+K−1,K−1)].
```

The sum counts placements in a uniform order. Its numerator counts choices of m+K−1 positions from N by the position j+1 of the (m+1)st choice. Set `q_0 = 1`. Subset inversion with exact fractions recovers the probability of each exclusive set E. Average the corresponding contributions. Symmetry again gives the conditional mean of the whole anchor.

## When Improvement Is Strict

The paired strings determine the circle, which determines the histogram. Every stage therefore averages the previous result conditional on the information it retains. The result is a probability vector supported on paid labels with unconditional mean equal to the posterior. For any fixed linear projection let U and V denote successive scalar results. For every fixed target z,

```text
E[(U−z)²] − E[(V−z)²] = E[(U−V)²].
```

For **K ≥ 4 every step strictly reduces variance whenever the projection takes different values on two labels**. Choose such labels i and j. A packet with two occurrences of i and K of j, and no others, has positive probability. No list can have more than three tickets, so every pilot contains j. Write `x = multiplier/high`, `D = 1−p_j`, and `G = D + s p_j`. The anchor mass on i is

```text
a + (d−a) I / K
a = p_i x_i / (p_j x_j + p_i x_i)
d = G x_i / (p_j x_j + D x_i).
```

Here I indicates that the two i tickets share a list. In that case one pilot misses i and both outside tickets give fraction d of their releases to i. We have d > a because `G > D ≥ p_i` and `p_j x_j > 0`.

1. With paired strings `iij` and `jjj` followed by singleton j lists, the first cut gives I probability 1/2.
2. Rotating to `jji` and `ijj` keeps the circle and makes I impossible given the pairs.
3. Adjacent i tickets on the circle can share a list. Separating them by at least two j tickets in each direction keeps the histogram and makes I impossible.

Each step discards information that changes a conditional mean on a positive probability event. Constant projections give equality. The argument gives no minimum practical effect and no guarantee on an individual packet.

The [tests](test_windows.py) enumerate all 150 equally probable orders and cuts **within this histogram** for K = 4, equal priors on two labels, and lower and upper factors 1 and 2 for j and i. The conditional mean of the high coordinate is 17/25 throughout. Its conditional variance falls from 189/202500 to 89/202500, then 29/202500, then zero. The unconditional mean remains 2/3.

## Cost and Checks

For b distinct paid labels, the paired method scans at most 2N−K windows. It generates at most 2b distinct nonempty sets. Each label can become exclusive in only one pair, once from each end. The cyclic method scans N(N−K+1) windows. Both count sets incrementally. For K = 4 the expected window counts before merging sets are `8/s − 4` and `4(5−4s)/s²` from the mean and variance of the sum of four independent geometric lengths. At `s = 6171993/45605201` these are about 55 and 974.

Histogram inversion uses `b 2^b` work and exponential storage. The reference rejects more than 16 distinct labels on that path. A caller can choose between histogram and cyclic using only N and b. This preserves the mean and the variance bounds. Never discard an expensive packet.

Each distinct set also needs one anchor evaluation, with work at most quadratic in its outside ticket count plus a scan over b labels. These are operation counts. The probability calculations use binary64 after grouping. Run the synthetic checks from the repository root with Python 3.11 or later.

```sh
python3 -BS -m unittest discover -s crates/bench/compare/compute/parallel/gradients/orbits
```
