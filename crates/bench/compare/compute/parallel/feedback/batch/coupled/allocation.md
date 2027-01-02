# A Global Fallback and a Counterexample

## Pay for a Smaller Cap

For K≥2 take any integer 1≤b≤2⌊K/2⌋. The [integrated role](exchange.md), raw complete cross and [complete conditional gradient](../gradient.md) each admit a b-slot shared compression with

```text
E ‖G−μ‖² ≤ 4 KL(π ‖ u)/b − [2b−(b mod 2)] ‖μ‖²/b².
```

Randomly permute the K lists. Use ⌊b/2⌋ disjoint pairs and the [two-slot estimator](endpoints.md) with weight 2/b for each. For odd b take one more disjoint pair and retain one of its two endpoints uniformly, doubling the signed value at that endpoint. Give this estimator weight 1/b. The permutation is independent and each primitive has mean μ. The estimators use disjoint independent lists even after random permutation. If D denotes the divergence, the respective second moments are at most 2D and 4D by the [mass bound](certificate.md). Adding the squared weights times the variances gives the stated result. At most b entries remain after merging, including any cancellations.

The random assignment gives each ordered list pair equal weight in conditional expectation given the raw endpoints. Thus optimal compression of the complete raw estimate does at least as well, by its pointwise optimality. The two different conditional means then inherit the same bound by convexity. No estimator needs to run the random assignment. For b=⌊K/2⌋+1 the constant relative to the 4/K target is K/b<2. The [local result](uniform.md) gives a smaller bound near agreement for the integrated estimate. This argument leaves the general sharp constant at that cap open for K≥3.

### A Single Slot per List Has a Price

The short version in the [role calculation](exchange.md) can miss 4/K even **without** compression. Let `p=(1−q,q)`, `m=(1,1)` and `x=(1,t)`, 0<t<1. Then `π₂=qt/(1−q+qt)`. Only label 2 favors one role strictly, so a list either returns equal labels or puts the rare label in the student role and the common one in the teacher role. The shortcut picks the rare label with probability `(q+π₂)/2`. This includes cases in which both roles chose it.

With fixed K and to first order in q, all other lists have two common labels, hence h=0. When the rare slot was chosen, the K−1 incident edges have the same contrast of magnitude `(1−t)/(1+t)` and the estimate has squared norm `8[(1−t)/(1+t)]²/K²`. Two affected lists have probability O(q²), and the squared mean is O(q²). Since `KL = q (t log t−t+1)+O(q²)`,

```text
lim K E ‖G−μ‖² / (4 KL) = (1−t)² / [(1+t)(t log t−t+1)].
```

At t=1/5 this exceeds 1.11 for every fixed K. A finite example at q=1/1000, K=2 gives a ratio strictly between 1.1143 and 1.1145. The integrated estimator is below 0.743 there. The [exact check](uniform.py) uses the two accepted-role probabilities and intervals for the logarithms. It does not assume that rare and common labels have similar normalized scores. The counterexample concerns the shortcut, which samples a fair slot on each list. It does not refute optimal compression of the integrated estimate.
