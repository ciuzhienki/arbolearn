# Keep a Small Contrast in a Large Weighted Sum

The [worker](solver.rs) accepts just the prior total P, multiplier bounds L and H, and the paid count and two scores for each slot in terminal-first order. For an actual request the caller is responsible for supplying the right slots in order. No floating-point normalized probability is needed to compute a gap. Use checked u128 for `P H` and compute `P H − (H−L) Σ count` and both increments in integers. Ratios and subsequent linear actions use f64. Reject invalid bounds, zero counts, excessive paid mass and out-of-range replies. At a constant bound one terminal suffices and the answer is zero.

For two scores use the **difference of exact products** before converting to f64. The sum of those products need not fit in u128. Convert each to f64 before adding. The symmetric calculation visits D² entries and skips self-contrasts. The [ordered series](solver/series.rs) uses integer ratio buckets and the finite expansion. Every interval needs 16 scalar matrix actions in the original implementation. In either direction accumulate prefix sums forward. Subtracting an almost complete suffix from the total can lose a very small remaining mass.

## Why a Single Origin Can Fail

Let `H=2^64−1`, `L=H−1`, counts (1,1,1), student (H,L,L), teacher (H,H,H), in paid order. The visible contrast between the last two slots is zero. A repeat in the hidden gap contributes to the middle coordinate. In the ordered calculation the correct rounded value is approximately −2.71e−20. Using the first ratio as the origin in each occupied bucket keeps the **input** differences but can lose this **output** in a subtraction. The original implementation returned zero. Both the 1e−12 absolute and the dominant-coordinate accuracy tests can pass despite this loss. [The small test](check.rs) records both answers.

### Moving the Origin

Each kernel term has the form `a_i b_j (r_j−r_i)/h`, with `r=x/m` and h a power of two. At slot i use

```text
[a_i Σ_j W_ij b_j (r_j−r_i) + b_i Σ_j W_ji a_j (r_j−r_i)] / h.
```

In each linear scan keep a signed mass, a reference slot o and a first moment `Σ t_j (r_j−r_o)`. When combining two accumulators, retain the reference of the one with larger accumulated absolute weight. Translate the other moment by its mass times the ratio difference of the two references. At the output translate to the receiving slot. Always use the exact product difference in these translations. The identity is algebraic for **any** reference. Choosing a local reference only changes rounding. There are eight such joint actions per interval. Each now moves and updates larger records. Neither implementation materializes W. For a 65,536-slot input the complete pair matrix alone would take 32 GiB at eight bytes per entry. The [test](check.rs) exercised the local version on that many slots in one interval.

### Residual Errors

Across 252,198 coordinates on each of HW1 and HW4, the absolute maxima versus the appropriate rational references rounded to binary64 were 4.45e−16 for complete pairs, 1.12e−15 for the first ordered calculation and 1.34e−15 for local centers, all rounded up. Maximum mass drift was below 1.28e−15. On 136 near-tie records the largest-coordinate relative errors were below 6.67e−16. All proportional inputs gave zero. None of these tests bounds the relative error of a small, nearly cancelled coordinate on a general input.

The first ordered calculation rounded 16 nonzero reference values to zero. Conversely, it produced 237 nonzero answers at rounded reference zeros. Local centers gave zero and three such discrepancies respectively. The three residuals were at most 1.13e−16. Complete pairs also left 12 residuals, all below 7.88e−17. The maximum observed relative error over nonzero coordinates was 1.48e−5 for complete pairs, 1 for the initial ordered worker and 2.36e−5 for local centers. Local centering helped small contrasts but increased worst absolute error slightly. This remains a floating-point reference implementation. Do not clip small components as an attempted exact repair.
