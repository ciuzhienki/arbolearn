# A Bound for Composing Sampled Bellman Maps

## The Two Coordinates

Use the [fixed model](protocol.md) with unit continuation. At the end of a time block let the values be (v₀,v₁), with x = v₁−v₀. A common shift in the scores adds the same shift to the raw value. The entire block therefore acts as

```text
T(v₀,v₁) = v₀ + (F₀(x), F₁(x)),       D(x) = F₁(x) − F₀(x).
```

Write A for the earlier block and B for the later one. In the composite the two functions are `B₀(x) + Aₛ(D_B(x))` for s in {0,1}. Its difference is `D_A(D_B(x))`. All these exact functions exist for every real x.

For each exact coordinate F of any block we have

```text
0 ≤ d = F′ ≤ 1,       0 ≤ F″ ≤ C d(1−d).
```

A sufficient C is the largest `2/(λ p_min)` over the rows, where `p_min` is the smallest prior probability in a row. To see this, use the [reciprocal identity](../duality/reference.md). With action scores Q, set `h_a = z−Q_a = λp_a/π_a` where π is the posterior. Let μ be proportional to `p_a/h_a²`. Differentiate `Σ λp_a/h_a = 1` twice and use `F = z−λ`.

```text
d = Σ μ_a d_a,      d_a = Q′_a
F″ = Σ μ_a Q″_a + 2 Σ μ_a (d_a−d)²/h_a.
```

At the two terminals the derivatives are zero and one and both second derivatives vanish. Induct on the graph. Taking the transition expectation and using concavity of `g(u) = u(1−u)` gives `0 ≤ Q″_a ≤ C E g(d_child) ≤ C g(d_a)`. Since `2/h_a ≤ C`, the last display gives `F″ ≤ C [E_μ g(d_a) + Var_μ(d_a)] = C g(d)` by total variance. This explains the absence of a factor for the horizon. The same induction works for any finite number of states along a terminal direction with entries in [0,1].

A [sharper row bound](../curvature/proof.md) replaces the factor `2/(λ p_min)` by `1/(λ√(ab))`, with a and b the two smallest prior masses. A single action adds zero curvature. Use a common positive C. For two actions and a uniform prior one may take `C = 2/λ`. With score gap u the row adds `(u + √(λ²+u²) − λ)/2` to the first score. The derivative of this increment in u is `w = (1 + u/√(λ²+u²))/2`. Its second derivative is `2w(1−w)/√(λ²+u²)`. Thus the extra curvature from averaging two scores is at most `(2/λ) w(1−w)(d₁−d₀)²`, as required.

Consequently every exact difference satisfies

```text
|D′| ≤ 1,       |D″| ≤ C(1−|D′|).
```

Indeed, with ordered coordinate derivatives a ≤ b, the absolute difference of the two nonnegative curvatures is at most C times the larger of `a(1−a)` and `b(1−b)`. Both are at most `1−b+a`. The difference need be neither convex nor monotone.

## Ranges and Shape

Let `I_t` contain the difference at time t. Require `D_t(I_(t+1)) ⊆ I_t` for **the entire interval**. For a transition probability P(s,a) of state one, let `K_t = max_{a,b} |P(1,a)−P(0,b)|`. Coordinate derivatives of a single decision are convex combinations of the corresponding probabilities. Thus `|D_t′| ≤ K_t`. Starting with a proved terminal radius, a sufficient choice is

```text
B_t = |D_t(0)| + K_t B_(t+1),          I_t = [−B_t,B_t].
```

For known centers m, a tighter construction can use `[m_t−B_t,m_t+B_t]` with the intercept `|D_t(m_(t+1))−m_t|`. Computing the centers is extra work. At leaves sample both coordinates at the same knots, including endpoints. Use linear interpolation. At every parent sample the composite of the two stored child maps on the input interval of the later child, again using the same knots for both coordinates. Convex interpolation keeps the approximate output difference within the required interval by induction. A singleton needs only one value. A check of sampled outputs alone cannot certify an arbitrary supplied interval for the true functions.

Each interpolated pair lifts to a convex map in each output coordinate, increasing weakly in each input. For a single coordinate this follows from increasing chord slopes in [0,1], giving input weights that sum to one. Composition preserves convexity by coordinate monotonicity and preserves monotonicity by substitution. Sampling the composite preserves both properties. Furthermore each stored lifted map bounds its true map from above on its strip. The composition inherits that bound from monotonicity and each chord is an upper bound for its convex coordinate. These arguments apply on the strips because true and approximate intermediate differences both stay inside the required intervals. A difference of two upper bounds gives no one-sided guarantee. Interpolation can also remove smoothness, so the curvature proof will only be used on exact functions.

## An Error That Survives Composition

For an exact difference f and a table G with domain I, write `E(r)` when

```text
y ∈ I and |x−y| ≤ r   imply   |f(x)−G(y)| ≤ r.
```

The exact input x may lie outside I. For an exact map paired with its restriction the property holds with r = 0. It continues to hold at any larger radius because f changes by at most the input distance. Move x toward y to the old radius, then charge the extra distance. Two pairs satisfying `E(r)` still satisfy it after composition whenever the inner table maps into the outer domain. The larger of two radii therefore suffices.

### Interpolating an Exact Map

Take a cell [a,b] of length at most h with `Ch ≤ 1`. For y in the cell let U take its two endpoints with the interpolation weights, so `E U = y`. Here E without parentheses denotes an expectation. The interpolated value is `E f(U)`. Set `δ = Ch²/4` and consider `|x−y| ≤ δ`. If x is outside the cell, `E |x−U| = |x−y|` already proves the desired bound.

Inside the cell write `m(x) = 1−|f′(x)|`. This is the margin left by the slope. The absolute value of a smooth function is absolutely continuous on this cell. Thus `|m′| ≤ Cm` almost everywhere suffices to integrate the inequality in either direction and obtain `m(t) ≤ m(x) exp(C|t−x|)`. If m vanishes anywhere, it vanishes throughout the cell. Continuity then forces the derivative of f to stay at either one or minus one. Taylor's formula with an integral remainder yields

```text
|f(t) − f(x) − f′(x)(t−x)|
  ≤ m(x) [exp(C|t−x|) − 1 − C|t−x|] / C
  ≤ m(x) (exp(1)−2) C |t−x|².
```

The second inequality follows by the exponential series for `C|t−x| ≤ 1`. Now `E (U−x)² = (y−a)(b−y) + (y−x)² ≤ 5h²/16`. Since `exp(1)−2 < 4/5`, the mean remainder is at most `m(x)δ`. The linear term costs at most `(1−m(x))δ`. Together these prove `E(δ)`. For a coarse cell with no condition on Ch one can always use h in place of δ by bounding distances directly.

### Sampling an Approximation Again

Suppose a composite G already satisfies `E(r)` relative to its exact block f. Resample G at the two endpoints above. For `|x−y| ≤ r+δ`, put `s = clamp(x−y, −r, r)`. Then

```text
|f(x) − E G(U)| ≤ |f(x) − E f(U+s)| + E |f(U+s) − G(U)| ≤ δ + r.
```

The first term uses the exact interpolation result on the shifted cell, since `|x−(y+s)| ≤ δ`. The second uses the old guarantee at the original endpoints. Only the **true** map is evaluated at shifted inputs in the proof. No extrapolation of a table is involved.

## All Suffixes

At height j above the leaves suppose the spacing is at most hⱼ. The radius of a parent after sampling is at most the larger child radius plus `Chⱼ²/4`. In a balanced upward pass the code omits the top composition. On descent every next difference is obtained by applying stored right blocks to the terminal or a previous result. These applications do not resample. The radius is bounded by the largest stored radius. This holds also for the last application at the root.

For H = 2ᵏ the code stores heights zero through k−1, with one leaf for H = 1. At constant spacing h the bound is `max(1,k) Ch²/4`. At spacing `hⱼ = h / 2^floor(j/2)` the bound is

```text
r ≤ (Ch²/4) Σ_{j≥0} 4^(−floor(j/2)) = 2Ch²/3.
```

For `Ch > 1` the same argument with the coarse bound hⱼ at every height gives at most `4h` under refinement. The threshold is sufficient for the quadratic proof. Crossing it does not prove a failure. The [counterexamples](README.md) explain why changing the grouping, reading absolute values, or imposing an unproved boundary requires care.

## Rounding Can Accumulate Across Leaves

Separate the exact interpolation error from numerical errors. Keep the grids exact and all queries in range. Suppose the stored **difference** at each knot differs by at most ε from the exact evaluation using its already stored children. Include rounding in that evaluation and in subtracting the two coordinates. At a leaf compare to the exact row. The exact arithmetic tables change by at most their input distance. Thus the maximum vertical deviation from the corresponding exact arithmetic table is at most the **sum** of the child deviations plus ε. Linear interpolation keeps that bound between knots. A block of length L costs at most `(2L−1)ε`. Each downward query chain uses disjoint time blocks. Add at most `(2H−1)ε` to the interpolation radius, plus `(k+1)η` if each application on descent, including the root application, has error at most η. This conditional estimate does not certify a particular floating point implementation or preserve convexity after rounding.

An error proportional to H is possible even when all transition probabilities are positive. Take H ≥ 2, zero rewards and probabilities `1/(2H)` and `1−1/(2H)` in states zero and one. Duplicate each action. The exact difference map at each leaf is `x ↦ qx` with `q = 1−1/H`. Perturb every leaf difference upward by the same `0 < ε ≤ 1/H`. Both maps stay in [−1,1] on this domain. All subsequent arithmetic can be exact because the maps are affine. At terminal zero the root error is `Hε(1−qᴴ)`. Thus independent bounds on the magnitude of each perturbation cannot imply a logarithmic accumulation bound. This is a worst case under bounded errors. It makes no claim about how often actual rounding errors line up.
