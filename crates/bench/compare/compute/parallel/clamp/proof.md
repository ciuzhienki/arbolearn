# Two-State Bellman Differences

## Recognizing a Clipped Affine Update

Use a common discount of one. Let x denote the next value of state one minus that of state zero. For an action with immediate expected reward r and probability p of reaching state one, the action score minus the next value of state zero is `r + px`. Let Fₛ be the maximum of these lines at state s. The current value difference is `D(x) = F₁(x) − F₀(x)`. This cancellation requires a common coefficient on the next state's base value. A common discount can be absorbed in the slopes.

Suppose the union of successor probabilities has just two values l < h. For each state s keep the highest intercept Aₛ at l and Bₛ at h. With both options present,

```text
Fₛ(x) = lx + Aₛ + max(0, (h−l)x − cₛ),    cₛ = Aₛ − Bₛ.
```

The two positive parts in D have the same slope. Only the interval between their thresholds can vary. Their order decides its sign. A state with only one slope can instead give a half line. With just one common slope D is constant. Thus even a stochastic model with many actions can have an exact update of the form

```text
C(x) = min(U, max(L, ax + b)).
```

Either bound may be absent. For a general finite menu the [recognizer](scan.py) partitions the real line at all intersections within each state. One interior point identifies the two winning lines on that interval. After subtracting the lines, every piece with nonzero slope must be part of one affine segment, with no flat interval in its interior. This criterion is sufficient by continuity and necessary from the displayed form. It also handles ties, duplicate slopes, and a constant result. Listing all pairs and searching all actions on every interval costs up to cubic work in the menu size. The two common slopes need only the highest intercepts.

For outer f and inner g multiply the slopes and use `a_f b_g + b_f` as the new shift. The output bounds are the ordered images under f of the bounds of g, taking limits for missing endpoints. A negative outer slope reverses the endpoints. A constant input or collapsed range produces a constant map. Indeed the outer affine part carries a projection onto an interval to a projection onto its image. Clipping again either intersects the intervals or collapses to an endpoint. Composition is associative, including with negative slopes.

## A Limit on General Stochastic Models

Let state zero offer scores 0 and x. State one offers the score `4^(−j) + x/2` at step j. This action can be duplicated. The difference `4^(−j) − |x|/2` has two slopes with opposite signs. Even monotonicity fails.

Apply these functions in increasing j from one through n. The first maps each half of [−1,1] onto [−1/4,1/4]. Each subsequent function splits every previous segment at zero and covers `[−4^(−j),4^(−j)]` on each half. There are exactly 2ⁿ affine pieces by induction. This rules out a representation by a fixed number of explicit linear pieces for arbitrary inputs. It does not preclude another representation or an approximation.

## The Periodic Rewards Fix the Hard Action

Use the [three periodic families](../temporal/protocol.md). Write u = 17t modulo 23. The immediate advantage of action one is either 7/16 or −1. To get its full advantage add `kx`. Write b for the change in probability between the states at fixed action. The pairs (b,k) for Reset, Stay, and Flip are `(1/4,1/4)`, `(63/64,1/64)`, and `(−63/64,−1/64)`. Thus `|x| < 7/(16|k|)` preserves all immediate winners. Substitution of the rewards gives the following candidate update `D_t(x) = d_t + m_t x` inside this interval.

| Residue | Actions in States 0 and 1 | Offset Times 16 | Slope |
| --- | --- | ---: | --- |
| 0 through 4 | (1,1) | 11 | b |
| 5 through 11 | (1,0) | 4 | b−k |
| 12 through 15 | (1,1) | −12 | b |
| 16 through 22 | (0,1) | −5 | b+k |

For Reset each row has `|d_t| + |m_t| ≤ 1`. Starting at terminal difference one stays in [−1,1], strictly inside the threshold 7/4.

For Stay and Flip, first unroll the candidate recurrence without imposing any threshold. The contribution from the terminal has magnitude at most one. The other terms are a signed sequence of offsets multiplied by decreasing nonnegative weights `1, |m_t|, |m_t m_(t+1)|, …`. Stay uses the offsets unchanged. Flip alternates their signs because all its slopes are negative. For weights wᵢ of this form and prefix sums Sᵢ of the signed offsets, summation by parts gives

```text
Σ_{i=1}^n wᵢ (Sᵢ−Sᵢ₋₁) = wₙ Sₙ + Σ_{i=1}^{n−1} (wᵢ−wᵢ₊₁) Sᵢ,    S₀ = 0.
```

The coefficients on the right are nonnegative and sum to one. In Stay the 23 offsets sum to zero. In Flip the 46 alternating offsets sum to zero. The [tests](test_clamp.py) sum one period of the table at u = 17t modulo 23 and check the maximum prefix sum minus the minimum. These spreads are 23/16 and 20/16 respectively. Any consecutive sum is bounded in magnitude by that spread, including a wrap across the end of the period and either starting sign. The resulting bounds 39/16 and 9/4 on |x| are strictly below 28. This verifies the actions used to construct the candidate at every level for every horizon.

## Error When Starting a Soft Calculation from Hard Values

Here soft means that the policy π maximizes expected reward less `λ KL(p || π)` and passes its **raw** expectation to the parent. The [reciprocal formula](../duality/reference.md) gives a local loss relative to the maximum M bounded by `0 ≤ M − π·Q ≤ λ(1−P)`, where P is the total prior probability of the best actions. Indeed `π·Q = z−λ` with `M+λP ≤ z ≤ M+λ`.

Let xₜ denote the hard difference and yₜ the true soft difference. The error in any full state value is at most the sum of the worst local loss bounds over the remaining levels, by monotonicity and translation invariance. For the difference the two local losses subtract, so the larger bound suffices. On an interval where hard D has slope mₜ this gives

```text
|xₜ−yₜ| ≤ |mₜ| |xₜ₊₁−yₜ₊₁| + λ max_s(1−Pₛ).
```

Use a common bound on the priors of the best actions at the soft input. In the three periodic families every action prior is at least 1/8. For Reset the error is therefore at most `7λ/4` using `|m_t| ≤ 1/2`. In Stay and Flip the product of absolute slopes over any 23 steps is

```text
α = (63/64)⁹ (62/64)⁷.
```

Group the error terms in blocks of length 23 to bound the error by `23·7λ/[8(1−α)]`, at most 16.491 for λ ≤ 1/4. Adding each error bound to its hard bound still gives less than 7/4 for Reset and 28 for the other two. Starting from zero terminal error, backward induction therefore keeps both inputs in the asserted interval. The three families have exactly the same greedy actions as the immediate rewards at all tested penalties, even for the soft values.

For any bound E on the next difference error, the current advantage error is at most `|p₁−p₀| E` with p here denoting transition probabilities. Greedy agreement does not bound the policy error tightly. For a binary prior with mass q on action one and advantage g, its posterior mass u obeys `g u(1−u) = λ(u−q)`. Thus

```text
du/dg = u²(1−u)² / [λ((u−q)² + q(1−q))] ≤ 1/[16λq(1−q)].
```

Multiply by the advantage error to bound the error of evaluating the soft update at the hard input. The residual can be large at small penalties. A greedy action refers to the larger score. A policy mode with an unequal prior can differ from it.

## Wait

Let w = 1/(4H). The hard update is `max(0,x−w)`. Its trajectory is `x_t = 1−(H−t)w`. In state zero both actions tie. In state one the hard policy always continues. The equal prior gives the soft recurrence

```text
y_t = f(y_(t+1)−w),    f(g) = (g + √(λ²+g²) − λ)/2.
```

The difference error is at most `(H−t)λ/2`. All advantages in state one are strictly positive if `(H−1)λ < 3/2`. In particular λ = w keeps the soft difference at least 5/8.

For a proof of stopping at the root, suppose `y₁ ≥ w`. All earlier inputs in the backward calculation must exceed w, since a value at or below zero stays at or below zero under subsequent updates. For `0 ≤ g ≤ 1` we have `f(g) ≤ cg` with `c = (2+λ)/(2+2λ)` from the posterior probability. Therefore

```text
y₁ ≤ c^(H−1) − w c (1−c^(H−1))/(1−c).
```

The right side is below w at λ = 1/4 for all four horizons and at λ = 1/64 for 512 and 2048. For λ = 1/64 and H = 128 count the possible inputs contributing to the first H−1 updates. Each update reduces the difference by at least w. Additionally `g−f(g) ≥ 7λ/16` for `g ≥ 4λ` and at least λ/4 for `λ ≤ g < 4λ`, using `√(g²+λ²) ≤ g + λ²/(2g)`. The number of steps above, between, and below these two thresholds totals at most

```text
1 + (1−w−4λ)/(w+7λ/16) + 1 + 3λ/(w+λ/4) + 1 + λ/w < 127.
```

This contradicts the required 127 updates. All comparisons are rational and appear in the tests. These arguments bound the soft solution without computing it.

## Switch

With the [specified rewards](protocol.md) the hard update is `b_t + clamp(x,−1/2,1/2)`. The soft update is `b_t + G(x)`, where

```text
G(x) = [√((x+1/2)²+λ²) − √((x−1/2)²+λ²)] / 2.
```

For positive λ this is strictly increasing and bounded. Its derivative is largest at zero, since the second derivative is negative for positive x and positive for negative x. A clipped affine function cannot be both strictly increasing everywhere and bounded. The maximum local error against the hard update is at most λ/2. With `k = 1/√(1+4λ²)` the error at time t is thus at most `(λ/2)(1−k^(H−t))/(1−k)` by comparing the two maps at the hard input and using the soft derivative bound.

For λ ≤ 1/64 the rewards at times one through 16 suffice to protect the hard root action. Even with an arbitrary continuation, the soft difference at time 16 is at least `b₁₆ − 1/2 = −107/256`. Take this as a lower bound and apply the hard maps back to time one. In units of 1/256 the bounds before allowing for soft errors, from time 16 down to time one, are

```text
−107, −88, −71, −56, −43, −32, −12, 6, 22, 36, 48, 69, 88, 105, 120, 133.
```

At negative inputs on this list, G(x) ≥ x by oddness and its derivative bound. At its eight positive inputs, all at most 120/256, use

```text
x − G(x) ≤ [√((1/2−x)² + λ²) − (1/2−x)] / 2
         ≤ λ²/[4(1/2−x)] ≤ 1/512.
```

By monotonicity and the derivative bound, each new lower bound loses at most the accumulated error plus this local loss. Thus `y₁ ≥ 133/256 − 8/512 = 129/256`. The same hard list gives a lower bound of 133/256 for the true hard input at time one.

For λ ≥ 1/4, the soft difference at time two is at most `1/2 + 21/256 = 149/256` because G stays below 1/2. At any fixed positive input G decreases as λ increases, by differentiating its two square roots. Monotonicity in x and `b₁ = 13/256` thus give

```text
y₁ ≤ 13/256 + [√(277²+64²) − √(21²+64²)]/512
   < 13/256 + (285−67)/512 = 122/256.
```

The hard scan gives `x₁ = 141/256` at H = 32 and `133/256` at the three longer horizons. The root advantage of action one in state zero is the next difference minus 1/2. Hard optimization picks action one and the soft solution picks action zero in all four cases.
