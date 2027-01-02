# A Missing Class Forces an Extra Coordinate

Fix any K ≥ 2 and any floor 0 < s < 1. Suppose a possibly randomized gradient estimate uses only the teacher scores on the given K lists, is unbiased and has at most b nonzero coordinates in every realization. It may know the entire student, output entries on unseen slots and have nonzero total on some draws. If its squared coordinate error is bounded in expectation by `C KL(π ‖ u)/K` on every finite menu, then

```text
P = 1 − 2 [s/(1+s)]^K
C ≥ 2K/(bP).
```

In particular C=4 requires **b ≥ ⌊K/2⌋+1**. This is strict at K/2 for each prescribed floor, however small. The [local construction](../tangent.md) attains this integer threshold near equality of the scores. Sharpness at general finite contrast is open.

## Coupling a Homogeneous Reply

Take n even and a uniform prior. Use a constant interior student score and split the labels into halves. Scale their teacher scores relative to the student by `1+ε` and `1−ε`, with ε small enough to keep both in [s,1]. Each half alone is consistent with a constant teacher, where the true gradient and divergence are zero. Coupling plans and estimator randomness with the corresponding constant instance forces an exactly zero answer whenever all tickets land in the same half. This uses the uniform risk requirement at agreement.

The probability that a whole list stays within one specified half is the geometric sum `s/(1+s)`. Hence P is exactly the probability that both halves occur. For gradient μ we have `‖μ‖₁=ε` and `‖μ‖²=ε²/n`. On the event of probability P an answer G obeys `‖G‖₁ ≤ √b ‖G‖`. Outside it G is zero. By the triangle inequality and Cauchy,

```text
ε² ≤ b P E‖G‖²
E‖G−μ‖² ≥ ε² (1/(bP) − 1/n).
```

Divide by the divergence, which equals `ε²/2 + o(ε²)`, then let ε decrease to zero and n increase without bound. For b odd and zero sum required in every draw, the same proof replaces b by `b−1/b`. Indeed the positive and negative masses are equal and their two support sizes have product at most `⌊b²/4⌋`.

### A Finite Failure at Four Lists

Use 128 labels, s=1/2, student 24/32 and teacher 21/32 or 27/32. Then ε=1/8 and P=79/81. With b=2 the error divided by ε² is at least `81/158−1/128`. The KL divided by ε² is at most `1/2 + ε²/[12(1−ε²)]`, by expanding the two logarithms in even powers. This is strictly smaller. Integer scores with bounds 16 and 32 suffice. The [fraction check](../support.py) also covers other floors and K. The P factor uses a hard cap on support for every answer. With a bound only on expected support the Cauchy argument would lose this factor. The fixed-floor argument concerns the specified sampling law. It does not lower-bound methods allowed to redesign the forward queries.
