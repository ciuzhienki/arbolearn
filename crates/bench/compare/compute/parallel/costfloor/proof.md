# A Covariance Certificate for a Nonnegative Teacher

This independent check of the [query bound](lower.md) covers the 48 development menus in the [study plan](plan.md). For β = 1 and K = 4, the mean expected budget was at most 9.67267995781 successor queries per root. The biased prefix achieved mean squared error at most 0.00004570739. Even with a shared budget, matching that error requires at least 16.52447440913 queries per root on average under the assumptions below.

## One Event Gives a Quadratic Bound

Let each hidden score vary alone while all free information stays fixed. A query reveals one such score. Count distinct queries, including the union of queries for a combined label. The teacher must give nonnegative outputs with the correct conditional means for **every** allowed menu. Queries, labels, and menus may be correlated. A free cache, known relations between scores, or a teacher that is unbiased only on average over menus would require a different argument.

Let I indicate whether the teacher ever queries coordinate i, with E[I] = d. Let Y be the corresponding label coordinate with mean π. In a second world change only weight i to its attainable minimum. Write C for the new mean of Y and A = π − C. Couple the executions until i is read. On a miss they produce the same output. Since Y is nonnegative in the second world, its contribution on misses cannot exceed C. Expanding the variance of Y − tI then gives

```text
E[(1−I)Y] ≤ C
Cov(I,Y) ≥ A − πd
Var(Y) ≥ 2t(A − πd) − t²d(1−d)     for every t ≥ 0.
```

For 0 < d < 1, maximizing over t gives f(d) = [A − πd]₊² / [d(1−d)], where [x]₊ = max(0, x). At d = 0 a positive A is impossible. At d = 1 the bound is zero. The expansion A²/d + C²/(1−d) − π² applies only for 0 < d ≤ δ = A/π. For d ≥ δ the choice t = 0 is optimal. The quadratic inequality holds throughout.

For λ ≥ 0 and t > 0, add λd and minimize the quadratic over d ≥ 0. A lower bound on Var(Y) + λd is

```text
h = max(0, 2At − [2πt + t² − λ]₊² / (4t²)).
```

Take h = 0 for t = 0. Sum h over coordinates to obtain H. At total expected cost at most B the total squared error is at least max(0, H − λB). Conversely, error at most E requires at least (H − E)/λ expected queries when λ > 0. Apply these formulas to totals before dividing by the number of roots. Separate budgets permit a different λ per root. A pooled budget requires one common λ for the whole group.

## Numerical Checks

The [verifier](verify.py) recomputes integer multipliers using 60-digit decimal exponentiation and checks the distance from the rounding boundary. Integer division encloses each ticket inclusion probability. For a menu with expected budget B, the prefix chooses widths ⌊B⌋ and ⌊B⌋ + 1 with probabilities 1 − r and r, where r = B − ⌊B⌋. The verifier averages their squared errors. Squaring the error of their average vector would omit variance.

The search solves the increasing convex equation d²(λ + C²/(1−d)²) = A² on the active interval. Newton steps descend from an upper bracket. A second search sets the sum of d or the sum of f to its target. These steps only propose witnesses. At a stationary point use t = λ / (A/d + C/(1−d)). With D = 2¹²⁰, encode t and √λ on the 1/D grid. Round every h downward on the 1/D² grid and subtract an upper estimate of budget or error. All certificate inequalities use integers.

For the reverse check, the verifier constructs rational query probabilities. It reduces the largest one if total cost exceeds the lower budget endpoint and evaluates the piecewise f upward. For the inverse problem it holds all but one rate fixed and bisects on its integer numerator until the error fits the lower error endpoint. The resulting bounds bracket the optimum of the **convex relaxation**. Its feasible rates need not describe any actual teacher. Both endpoints agree after directed rounding to eleven decimal places in every reported comparison.

## Why Zero Leaves the Question Open

Take two equal priors and both multipliers at the minimum a. Let b be the maximum multiplier. Lowering either coordinate does nothing, so the relaxation gives zero. If expected cost is at most one, some action i is read with d ≤ 1/2. Raise only i to b. For the **other** coordinate the mean falls from 1/2 to a/(a+b). Reuse the covariance argument with the same event I. For b > 3a the minimum over d ≤ 1/2 occurs at d = 1/2 and gives total squared error at least

```text
(b − 3a)² / [4(a + b)²].
```

This is at least 0.06843149 at β = 1 with the specified integer endpoints. The argument also applies when the output need not sum to one.

## Reproduction

Use Python 3.11 or later with assertions enabled. From the repository root, set `RECORDS` to the directory containing the four extracted board files named in [records.sha256](records.sha256). The synthetic checks need no archive.

```sh
check=crates/bench/compare/compute/parallel/costfloor/verify.py
python3 -BS "$check" --self-test
python3 -BS "$check" --records "$RECORDS"
```

With `--records`, the verifier checks all four digests, recomputes the four settings from the single-root records, and compares [matrix.tsv](../../../../measurements/samples.md). It uses only the standard library. All 224 non-index values across 16 rows agreed. The five directed bounds per row account for 80 of those values. The printed gaps give the widths of the numerical brackets for the separate, pooled, and inverse problems.

At β = 1 and K = 4 the lower bounds were 0.00109177356 with separate budgets and 0.00031360188 with pooling. The observed Tickets and scored Prefix calls used 480 and 442 successors respectively. Observed counts do not set the expected budget. At β = 4 and K = 1 the late phase changes from a certified gap to an inconclusive result under pooling. At β = 4 and K = 4 its pooled relaxation reaches zero. The calculation concerns label error on fixed menus and cannot establish playing strength or training outcomes.
