# What Changes With the Reverse KL Update?

Assume positive prior p, fixed λ > 0 and finitely many action scores q. Let `dᵢ = ν − qᵢ > 0`, with ν chosen so that `πᵢ = λpᵢ/dᵢ` sums to one. The posterior π determines the required draws. The [one-batch contract](proof.md) still requires the associated unknown scores. It differs from the [prior sampler with stochastic returns](../reciprocal/README.md) and the [possible-mode calculation](../envelope/README.md).

Let `aᵢ = λpᵢ/dᵢ²`, `A = Σ aᵢ`, `bᵢ = aᵢ/A`, and `H = Σ bᵢ/dᵢ`. Then `∂ᵢν = bᵢ` and `∂ⱼπᵢ = aᵢ (1{i=j} − bⱼ)`. As before, the largest chance rᵢ of selecting i is at its high endpoint with all other scores low. Each unknown i still requires inclusion probability at least `1 − (1 − rᵢ)ᴷ`. Simultaneous equality now depends on the menu.

## One Common Interval at Any Width

Suppose every score varies independently inside the same interval `[l,h]` of width `R = h − l > 0`. Write `xᵢ = (qᵢ − l)/R`, `t = λ/R` and `m = Σπᵢ xᵢ`. The posterior equation becomes `t(πᵢ − pᵢ) = πᵢ(xᵢ − m)`. Use a binary random tree related to the [lazy recursion](../reciprocal/README.md#a-lazy-draw-on-arbitrary-support), with the following stopping and evaluation rules.

1. Start with one open position. Independently replace the next position by a leaf drawn from p with probability `t/(1+t)`. Otherwise give it two open children. Stop when the tree closes or every label has appeared among the leaves.
2. Score all distinct leaf labels across K independent trees in **one batch**. Only the full menu case can leave open positions. Fill each of those positions with a fresh independent draw from the dense posterior, now available.
3. Work toward the root. When the two winners are i and j, return the left winner i with probability `(1+xᵢ−xⱼ)/2`, otherwise j. Use fresh random numbers for each contest. Return the root winner and its stored score.

**Correctness.** With two independent child draws from π the contest returns i with probability `πᵢ(1+xᵢ−m)`. Mixing this with a prior leaf gives π by the posterior equation. At every partial tree imagine filling all remaining positions independently from π and integrating the contests. The resulting probability of any root event is a bounded martingale as each position is revealed. The next position may depend on the revealed shape and labels. The one-step identity preserves the conditional expectation. The finite positive menu has finite expected time to see every label in an independent stream of prior draws. Leaves occur with fixed positive probability, so the stopping time is almost surely finite. Bounded convergence proves exactness at this stop. The algorithm only needs π on a full menu. Fresh trees and independent contest randomness preserve the required joint law after score reuse.

**Query optimality.** For a nonempty set S put its scores high and all others low. A high label always defeats a low one, so the output is in S precisely when the paid labels touch S. This remains true at a partial tree because stopping there already requires every label. Group probability is maximized at this corner by the derivatives above. Thus the [coverage bound](proof.md#a-bound-for-shared-costs) holds with equality for every S simultaneously, also after taking K independent unions. Let P be the prior mass of S. At this corner the posterior mass z of S satisfies `tz − tP = z(1−z)`. Hence

```text
z = (1 − t + √((1−t)² + 4tP)) / 2.
P(touch S in K trees) = 1 − (1−z)ᴷ.
```

An empty set costs zero. Sum this formula over singleton sets for the expected number of distinct rows. For a fixed width n and common interval, concavity in P makes the uniform prior the largest case. The following [calculation](check.py) uses R = 2 and n = 362. Counts exclude the root and all scheduling work.

| Penalty | One Draw | Four Draws |
|---|---:|---:|
| 0.25 | 316.892793 | 361.912731 |
| 1 | 181.994535 | 339.868184 |
| 2 | 19.026298 | 70.312663 |
| 4 | 1.989071 | 7.890947 |

### Avoid Building a Large Frontier

For t below one, an unbounded tree survives with probability `1−t`. One can decide this branch first. Write `π(t)` for the normalized-score posterior. The extinction probability is the smaller root of `s = (t+s²)/(1+t)`. Conditional on extinction, a leaf has probability `1/(1+t)` and a split has probability `t/(1+t)` with independent finite children. This is exactly the tree with parameter `1/t`. Its winner has distribution `π(1/t)`.

With probability t use this conditional tree, including its own posterior at any holes. Otherwise put **all** scores into the single batch. On that branch draw from

```text
[π(t) − t π(1/t)] / (1−t).
```

To check the residual, expand the original recursion to depth d and fill its frontier with independent `π(t)` draws. Its root still has distribution `π(t)`. The contribution from trees already closed by depth d is at most that distribution for each label. Its limit is `t π(1/t)`. This proves the residual is a probability distribution after division. The mixture gives back the target. A surviving tree would eventually see the whole menu, so drawing the branch first preserves the paid set law. Subtraction becomes delicate near one. The original stopped construction avoids subtraction and requires no cutoff.

For the finite branch set `u = max(t,1/t)`. Let N be the number of leaves if completed without stopping, and T the number of independent prior draws needed to see all labels. Generate shape and labels independently. The observed count is `M = min(N,T)`. For u above one, `E[N] = u/(u−1)`. At one the mean is infinite, but the critical binary tree has

```text
P(N = j) = choose(2j−2,j−1) / (j 2^(2j−1)),
P(N > j) = choose(2j,j) / 4ʲ.
```

The first identity counts ordered full binary trees. The second follows by subtraction from one. Couple splits by a common uniform at each node. A tree with u above one is a pruning of the critical tree, so its leaf count can only decrease. At criticality the sum of the first n tail probabilities is `2n choose(2n,n)/4ⁿ ≤ 2√(n/π)` by the Wallis bound. Conditioning on T and applying Jensen gives `E[M] ≤ 2√(E[T]/π)`, with π here the circle constant. Also use the mean before stopping when finite. For 362 uniform labels `E[T] = 362 Σⱼ₌₁³⁶² 1/j ≈ 2342.23`, so the bound is 54.61 observed leaves per finite branch.

Each revealed position is independently a leaf with probability `u/(1+u)`. The expected number of revealed positions is `(1+u)E[M]/u ≤ 2E[M]` by summing over steps reached. The number of open positions is one plus revealed positions minus twice the leaves, with expectation at most one. Generate in depth-first order and store just this count, the revealed prefix, and distinct labels. Visit the left child first when generating a split. Read the prefix backward to combine child draws. The left subtree is completed last in this traversal. Pop it first, then pop the right subtree. Treat unrevealed positions as an implicit suffix, sampling the next one only when the stack of completed subtrees has no entry to pop. This avoids a separate array of open positions. A reproducible tape can replace the stored prefix at the price of replay. These are mean bounds. Very small prior masses can make full coverage slow and the prefix has no fixed length limit.

### Labels and Special Cases

Integrate the contests for a conditional teacher on the revealed tree. For independent child distributions a and b with means A and B on the normalized scores, the parent mass on i is `[aᵢ(1+xᵢ−B) + bᵢ(1+xᵢ−A)]/2`. Start with point masses at leaves. For a hole or the dense residual branch use its stated distribution. This averaging is unbiased and reduces variance against drawing one action, at the expense of propagating vectors. Price this work separately.

If R is zero and all scores are known, the posterior is p and no scores are needed. A known prefix `rᵢ` plus an effective discount `γᵢ` times a leaf in `[a,b]` gives endpoints `rᵢ + γᵢ a` and `rᵢ + γᵢ b` in sorted order. Its width is `|γᵢ|(b−a)`. A zero discount gives a known score. For nonzero discounts, equal widths alone do not ensure equal endpoints. A common enclosing interval allows exact sampling with known labels free, stopping when all unknown labels are covered. Optimality on this larger box need not carry over to tighter intervals or known scores above its lower endpoint. If all known labels are at the common lower endpoint and all unknowns have the common interval, the corner proof still applies to every subset of unknowns.

## Two and Three Actions With Individual Bounds

Here width counts every positive action, including those with known scores. For two actions use a single uniform number against the full interval for the first probability. Include only the possible winners and query their unknown scores. With both possible, both are available. Repeat with fresh random numbers and take the union.

For three actions, first consider a tempting shortcut. Fix exponential clocks E and choose the minimum `Eᵢ/πᵢ(q)`. With equal priors, unit penalty and scores `(x,1,z)` for x in [−1,0] and z in [0,1], the maximizing corner for the first action is `(0,1,0)`. At clocks `(2/5,1,2)` the second action wins there, but the first wins at `(0,1,1)`. Both inequalities are strict, so the extra winners occupy a set of positive measure. A simulator required to preserve each individual clock result must sometimes query the first score outside its maximizing event. Also, computing the posterior itself can require scores of eliminated actions through ν. The following different coupling removes that limitation at width three.

For distinct i, j, k, differentiation gives

```text
∂ᵢⱼπₖ = 2 aₖ bᵢ bⱼ (1/dᵢ + 1/dⱼ + 1/dₖ − H).
```

Indeed `∂ⱼbᵢ = −2bᵢbⱼ(1/dᵢ + 1/dⱼ − H)`. With three actions the displayed mixed derivative is positive, because H is a weighted average of those three reciprocal gaps. The expression is symmetric in all three indices. Define a joint distribution by

```text
P(X ≤ x, Y ≤ y) = π₁(0,−x,−y).
```

It increases in both variables, its mixed density is positive, and it vanishes as either argument tends to minus infinity. It tends to one when both tend to plus infinity. At fixed x as y tends to plus infinity, the third term in the normalizer vanishes. The remaining binary law uses the original two prior masses, or equivalently their normalized probabilities with penalty `λ(p₁+p₂)`. This gives a proper marginal. The other limit follows by exchanging x and y. These limits follow from `max q < ν ≤ max q + λ` and normalization.

Choose the action with greatest `qᵢ + Dᵢ` where `D = (0,X,Y)`. The chance of the first win is π₁ by translation invariance. For the second action, its two relative offsets are `(−X,Y−X)`. At (u,v) their density is the original density at `(−u,v−u)`, since the linear change has absolute determinant one. The corresponding score vector `(0,u,u−v)` is a translation of `(−u,0,−v)`. Symmetry of the mixed derivative makes this exactly the mixed density of `π₂(−u,0,−v)`. The third follows by the same change of coordinates with the third action as reference. Thus all three probabilities agree. No integrability of the offsets themselves is needed.

A possible winner under these additive offsets wins at its own maximizing corner. Compare `highᵢ + Dᵢ` with `maxⱼ(lowⱼ + Dⱼ)` before making any calls. A set S has no possible winner exactly when `maxᵢ∈S(highᵢ+Dᵢ) < maxⱼ∉S(lowⱼ+Dⱼ)` up to null ties. This is precisely a loss for S at its maximizing corner. The union construction reaches all the coverage bounds even for K independent draws. This is an existence proof. Sampling the two-dimensional law by marginal and conditional inversion has its own cost. It needs only the prior and penalty, with no paid score queries. Approximate inversion needs its own error guarantee. The [tests](check.py) enclose a transformed winning probability by summing rectangular masses with a nonuniform prior. The argument uses the random utility criterion in the spirit of [the discrete choice framework](https://arxiv.org/abs/1503.01854). It makes no claim that this is the simplest implementation.

## Different Lower Bounds Can Prevent Equality at Width Four

Vary two unknown scores i and j between their lower and upper endpoints, keeping every other score at its lower endpoint. Write LL, HL, LH, HH for these inputs. For a third action k let f denote the probability that **all K labels are k**, equal to `πₖᴷ`. Write δᵢ and δⱼ for the actual marginal probabilities of querying each coordinate minus the bounds above.

Couple all four runs with a single random tape. When either i or j is omitted, the full alternating difference of the event indicators vanishes. When both are queried, a negative contribution is at worst minus the two indicators at HL and LH. On HL, all labels being k while i was queried is a subset of querying i without it appearing. The probability of the latter is δᵢ because HL is the maximizing corner for i and returning an unknown score requires querying it. Likewise on LH for j. Consequently,

```text
f(LL) + f(HH) − f(HL) − f(LH) ≥ −δᵢ − δⱼ.
```

This condition applies to arbitrary one-batch couplings, including algorithms that never simulate clocks. With four equal priors, unit penalty, K = 1 and scores `(x,y,0,2)` with x,y in [0,1], take k to be the third action. The last two scores are known. Rational bisection in [check.py](check.py) encloses the difference strictly between −0.000108038 and −0.000108037. The sum of the two oracle lower bounds must therefore be exceeded by more than 0.000108037 in expected paid rows. This separation alone gives little guidance on the practical excess.

For any fixed finite K ≥ 1 replace the fourth score by `T = K + 6`. The mixed derivative of f has sign

```text
sign[(K+1)/dₖ + 2/dᵢ + 2/dⱼ − 2H].
```

The positive factor is `K πₖᴷ⁻¹ aₖ bᵢ bⱼ`. Throughout the box, the three small-score gaps exceed T−1. The last gap is at most one. Hence `H ≥ b₄/d₄ ≥ 1/(1 + 3/(T−1)²) > 1/2` while the positive sum is strictly less than `(K+5)/(T−1) = 1`. Integrating gives a strictly negative alternating difference. This disproves simultaneous equality in general for every K. Adding further known actions with sufficiently small positive priors preserves the strict sign by continuity. Rescaling λ and all scores together fits a chosen positive score range. This changes λ as well. The example gives no claim for every K at a fixed penalty and fixed range.

This construction uses a high fourth lower bound. With a common lower bound all coordinates other than i and j have the same reciprocal gap as k in this test. H is then a weighted average of just three reciprocal gaps, making the displayed sign positive. The obstruction says nothing against the common interval construction. Common lower bounds with unequal upper endpoints are a separate case at width four or more.

A full dense batch is always sufficient here. The obstruction concerns hitting the universal coordinate lower bounds simultaneously. It does not rule out other savings or bound the optimal excess from above.
