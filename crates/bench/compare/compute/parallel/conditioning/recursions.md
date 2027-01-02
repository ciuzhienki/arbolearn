# Two Checks on the Continuation

Use the [original notation](../gradients/bounded/proof.md) with a nonempty pilot H. Write a for the posterior mean score on H. Write `A = sum_H p_i x_i` for the unnormalized mass, B for its prior mass, `D = 1−B`, and `G = D+sB`. The pilot contains the distinct actions on the other lists. Condition on it throughout each calculation. Every formula below reads only the original paid replies.

## Balance the Last Release

Keep the [original recursion](../gradients/bounded/proof.md) over occurrences outside H. Conditional on such an occurrence i, another follows independently with probability `c = (1−s)D/G`. Write r for its original retention and v for the original value assigned to released mass. The terminal return is v. Otherwise return `(1−r)v + rY`, where Y denotes the result for the remaining occurrences.

Choose δ on the line segment from zero to `a−v`. Move as far as possible while keeping `|(1−r)v − (1−c)rδ| ≤ 1−r`. This choice uses only i and the pilot. Now return

```text
terminal      v + c r δ
continuing    (1−r)v − (1−c) r δ + rY.
```

The terminal return lies between v and a. The continuing return stays in [−1, 1] whenever Y does. Its first term may move beyond the paid scores. The two adjustments cancel in conditional expectation, so the renewal equation has the same solution. For equal suffix means μ, the local change in variance is `c(1−c)r² δ(δ−2(μ−v))`, before the change in suffix variance. The pilot can be far from μ. There is no unconditional guarantee of improvement.

To integrate all orders, place the continuing term at every occurrence and add the terminal correction at the last one. That correction is `r(v+δ)`. Multiplication by all earlier retentions and averaging over the last index gives the product of every retention times the mean of `v+δ`. The other terms use the original [exclusion integrals](../gradients/gradient.py).

## Expand the Pilot

Instead stop at the first occurrence outside H. With probability sB/G there is none and the result is a. Otherwise the first outside action is i with unconditional probability `p_i/G`. Its own ticket terminates with probability s. A continuation leaves a fresh **original** list, including any known labels.

Let `g = A−sB`. Put

```text
r_i = G (1−x_i) / ((A+D)(1−s))
u_i = (g a + G x_i Q_i) / (g + G x_i).
```

Both g and the weights of the mixture are nonnegative. The retention is in [0, 1]. On a terminal ticket use `u_i`. On continuation use `(1−r_i)u_i + r_i Y`, where Y runs the same procedure on the fresh suffix with i added to H.

To prove the identity, use induction on the number of actions outside H. With none, a already equals the required mean V. Otherwise use the induction hypothesis for Y. The conditional mean at i is

```text
(g a + G x_i Q_i + G (1−x_i)V) / (A+D).
```

Weight by `p_i/G`, sum over i outside H and add `sB a/G`. Since `sB(A+D)+Dg = AG`, the coefficient of a is `A/(A+D)`. The remaining terms give the missing scores and a multiple of V. With full normalizer Z, the total is `(Z V + (D+A−Z)V)/(A+D) = V`.

The [implementation](value.py) also averages within-list rotations and reversals. This preserves the input law. Other folds depend only on each pilot's distinct labels. These symmetries preserve the mean and cannot increase variance relative to the expanded pilot with its original order. The original anchor still requires a separate comparison.
