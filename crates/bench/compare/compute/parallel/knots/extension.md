# Bounded Work for Folded Value Differences

A two-state block takes (b, b+x) to (b + F₀(x), b + F₁(x)). Both coordinates are convex with slopes in [0,1]. Let D = F₁ − F₀. The stored tables need only cover certified intervals when all intermediate table outputs stay in range. We use exact Bellman functions on the real line to compare nearby inputs, including points outside a table. The following two constructions allow D to change direction. The first is exact with a work guard. The second spends an explicit error budget.

## Count Actual Crossings

Compose earlier block A with later block B. Write K_A and K_B for their joint knot counts. For each open affine piece of B with nonzero difference slope, count how many knots of A lie **strictly inside** its image under D_B. Let C be the sum. Each such crossing adds at most one knot. Flat pieces add none, and coincidences are already boundaries of B. Consequently

```text
K_AB ≤ K_B + C.
```

Sweep x from left to right. On each sloped piece of B, walk the A cursor forward or backward according to the sign of the slope. Solve the linear inverse for each strict crossing. Keep the base coordinate F_B,0 + F_A,0(D_B) and the difference D_A(D_B). On a constant piece take either adjacent branch at an exact tie. At each finite boundary, continuity puts the outgoing value in the closure of the previous A piece. Thus at most one adjustment is necessary to start the next piece, even when direction reverses. Only the first piece can require a search from scratch.

The [two-way cursor](folds.py) costs O(1 + K_A + K_B + C) arithmetic operations for the merge. Stop as soon as C exceeds K_A if an additive bound is required. Passing this test at every node suffices for the same total arithmetic work and storage bounds as monotone merging. Failure gives an incomplete result. Charge the work already done and evaluate the requested terminal by direct induction or select a separately certified fallback. No parallel span bound follows for this cursor.

### A Family That Always Folds and Always Fits

Repeat this layer with strictly interior transition probabilities.

```text
F₀(x) = x/8 + max(0, 3x/4)
F₁(x) = x/8 + max(1+x/2, 1/2+3x/4)
```

The difference is 1+x/2 up to zero, 1−x/4 until two, and 1/2 thereafter. Its range lies below or at one. Each y ≤ 0 has the unique inverse 2y−2. The knots of an h-layer block are exactly two and the h points 2−2^(i+1) for 0 ≤ i < h. Indeed two has no inverse image. Each successive inverse of zero gives a distinct negative point. After hitting either leaf knot the orbit stays in (0,1] where the slope is −1/4. Every knot survives. For an arbitrary split, every knot of A at or below zero has exactly one inverse through B, on an increasing segment strictly to the left of zero. Hence C = K_A−1. No leaf has monotone D on the real line.

## A Midpoint Certificate Without Derivatives

When exact growth is excessive, query two child tables at selected points without building all intersections. Let G₀ and G₁ be the coordinates of their composite before compression. They remain convex with slopes in [0,1]. Indeed a convex scalar coordinate with these slopes lifts to a jointly convex function that increases weakly in each terminal value. Composition preserves these properties. Common chord interpolation also preserves convexity and the slope bounds.

On an interval of width W>0, form shared dyadic cells. On a cell of width h let eₛ be the height of the chord of Gₛ above the function at the midpoint. Let s be the chord slope of g = G₁−G₀. For a local budget δ>0 accept if either

```text
h ≤ δ                  or                  2 max(e₀,e₁) ≤ (1−|s|) δ.
```

Otherwise split and reuse the midpoint. Each coordinate's chord defect is concave, nonnegative, and zero at the endpoints. Its maximum is at most twice its midpoint value by drawing the segment to the farther endpoint. Taking the difference of the two defects costs at most the larger one. If J is the chord of g and |x−y| ≤ δ with both points in the cell, the second criterion gives |g(x)−J(y)| ≤ (1−|s|)δ + |s|δ. Under the first criterion both endpoint distances from x are at most δ, so their weighted absolute difference also suffices. For x outside the cell but in the domain, the weighted endpoint distance is exactly |x−y|. This proves the shifted guarantee for the new interpolation.

Testing only the midpoint error of the difference can fail. On [0,4] take G₀=max(0,x−1) and G₁=max(0,x−3). At the midpoint both chord defects equal 1/2, so they cancel in g. At x=1 the difference misses its chord by 1/2.

### Composing Certificates

Suppose the exact full-domain difference f and the old table g satisfy |f(x)−g(y)| ≤ R for every real x and table input y with |x−y| ≤ R. A larger radius also works because f is 1-Lipschitz. Composition across time takes the larger of the two child radii when the child table ranges are certified. In particular no specific orientation is needed.

Replacing g by J increases this radius by at most δ. Given |x−y| ≤ R+δ, choose an intermediate z in the table domain within R of x and δ of y. If x lies within R of the table domain this choice exists by pairwise intersection of three intervals. Then |f(x)−g(z)|≤R and |g(z)−J(y)|≤δ. Otherwise let z be the nearest domain endpoint. The old guarantee and unit bound on slopes give |f(x)−g(z)| ≤ |x−z|. The new table agrees with g at z and is 1-Lipschitz. Since z separates x and y the sum of distances is |x−y|.

Thus exact evaluation on descent gives a difference error bounded by the largest path sum of compression budgets in the stored tree. For a common δ and compression at every level including leaves, a balanced tree costs at most (1 + ⌈log₂ H⌉)δ in difference error. Neither this bound nor the coordinate bound below certifies actions near ties. Sample and arithmetic errors need separate accounting.

For each state the chord lies at or above the current coordinate by at most δ. This follows from the midpoint test, or from slopes in [0,1] if h≤δ. Suppose the two tables overestimate their true coordinates by at most E_A for A and E_B for B. Write Δ₀ and Δ₁ for the two errors of B and x for its true output difference. For the exact coordinate F of A, the contribution from the errors of B is

```text
Δ₀ + F(x+Δ₁−Δ₀) − F(x) = (1−p)Δ₀ + pΔ₁ ∈ [0,E_B],
```

where p is the secant slope in [0,1], or zero for equal arguments. The error of A at the delivered input adds at most E_A. The new chord therefore gives a bound E_A+E_B+δ. Starting at exact leaves before sampling and charging every node yields a one-sided error of at most (2H−1)δ for each absolute state value.

### Work

Let κ ≤ 1 bound the absolute secant slopes of g, for example the product of valid difference bounds for the child tables. Interpolation preserves such a bound. At depth j the cell width is h = W/2^j. Twice the midpoint defect equals h/2 times the increase from left to right half-cell slope. Over disjoint cells at one depth these increases sum to at most one for each convex coordinate. If κ<1 every rejection requires at least one increase strictly above 2(1−κ)δ/h. There can be at most

```text
min(2^j, W / (2^j (1−κ)δ))
```

rejections there. As in the [endpoint test](chords.md), put T=W/((1−κ)δ) and sum the two geometric tails. The number k of accepted cells is at most max(1,3√T). Even at κ = 1, the width cutoff guarantees k ≤ max(1, 2W/δ). A singleton input needs one sample. On a positive-width interval a full binary split with k leaves needs 2k+1 paired queries including both endpoints and all tested midpoints. Each internal query takes two binary searches and affine evaluations. The method need never construct the exact, potentially exponential, composite. Very wide input ranges and very small δ can still be costly.

## Finite Checks

Run `python3 -BS folds.py` next to the two reference files. The exact cursor checks the folded sparse family through H = 64, 512 triples with mixed folds and plateaus under both groupings, and the dense three-branch example from the hard proof. All judgments use rational arithmetic. The dense example exceeds the additive cap on the second layer. A separate check covers the midpoint cancellation above, a singleton domain, and rejection of invalid radii.

For the dense example use δ = 1/256. The recursive check uses the same certified interval [−1,1] at every stage. Each layer maps it inside [−1,1] since the values at ±1 and at both turning points lie in range. Chords preserve that inclusion. Direct queries here perform independent backward induction to isolate the grid rule. Recursive queries use midpoint tables at every tree node. Root cell counts exclude internal tables. To verify each shifted bound maximize the signed affine error and its negative at the vertices of every true-piece and chord-cell pair intersected with |x−y| ≤ radius. The absolute coordinate bound is checked at the union of knots and endpoints.

| H | Exact Pieces | Direct Cells | Recursive Root Cells |
| ---: | ---: | ---: | ---: |
| 1 | 3 | 14 | 14 |
| 2 | 9 | 19 | 17 |
| 3 | 27 | 12 | 11 |
| 4 | 81 | 11 | 11 |

Short cases cost more cells than exact storage. At H = 4 the difference amplitude is already much smaller than the budget. The table checks a certificate and gives no evidence of faster planning, action quality, or numerical stability.
