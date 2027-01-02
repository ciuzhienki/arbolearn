# Two Stages for a Sparse Posterior Increment

Use the [discovery model](../flow/proof.md) with `K ≥ 3` independent lists. Each ticket draws a prior label with probability `p_i` and stops with probability `s = L/H` independently. Write `v = 1−s`. The menu has positive counts, `0 < L < H`, and fixed integer multipliers `m_i ∈ [L,H]`. Set `x_i = m_i/H`, `Z = ∑ p_i x_i`, and `π_i = p_i x_i/Z`. The estimator uses only paid multipliers.

## Two Probability Vectors

The first `K−2` lists form the pilot. On the next list let `S` be the nonempty set of discoveries so far, including the pilot. Define

```text
B = ∑_S p_i       A = ∑_S p_i x_i       b_i = 1[i∈S] p_i x_i/A
G = 1−vB          M = A+1−B             λ = G/M.
```

Skip continuing repeats. A terminal repeat returns `R = b`. For a new label `i`, let `I` indicate continuation and set `t_i = (1−x_i)/v`. Use

```text
R = (1−λ)b + λ [(1−I t_i)e_i + I t_i R_next].
```

Continue from the enlarged set when needed. The weights form a convex combination since `M−G = A−sB ≥ 0` and `0 ≤ t_i ≤ 1`. At a full menu return `π`.

For each unseen `i`, its probability of being the next discovery on this list is `p_i/G`. A terminal repeat has probability `sB/G`. Given discovery `i`, the mean of `I t_i` is `1−x_i`. Inducting from the full menu yields

```text
M E[R | prefix] = [M−(1−B)] b + ∑_{i outside S} p_i [x_i e_i + (1−x_i)π]
                = Z π + (M−Z)π.
```

The last list starts from the entire set paid so far. Apply the same recursion with all multipliers set to one to obtain `T`. A terminal repeat gives the prior restricted to this set and normalized. A new label `j` gives `T = v (p_i 1[i∈S])_i + G e_j`. Conditional on all earlier lists, `T` has mean `p`. Hence

```text
E[R_i T_j | pilot] = E[R_i p_j | pilot] = π_i p_j.
```

## Pair Weights

Choose a fixed share `α_ij ∈ [0,1]` with `α_ij + α_ji = 1`. Let `b_ij = e_i−e_j`. Form

```text
D = ∑_{i,j} R_i T_j α_ij (x_i−x_j) b_ij / x_i.
```

The directed rule uses `α_ij = 1/2`. The symmetric rule uses `x_i/(x_i+x_j)`. The split rule uses integer bins `g_i = floor(log₂(H/m_i))`. Its share is one for `g_i < g_j`, zero for `g_i > g_j`, and one half for a tie. This applies for every range, even when `H ≤ 3L`.

For each unordered pair, the expected coefficient of `(x_i−x_j)b_ij` given the pilot is `p_i p_j(α_ij + α_ji)/Z`. Summing gives `E[D | pilot] = π−p`. Every increment sums to zero, vanishes on unpaid labels, and has nonnegative inner product with any scores ordered like the multipliers.

### Hidden Boundaries

Return the conditional mean of **the whole increment** given the first appearance order `O`. The [exact reference](exact.py) enumerates individual list transitions. From each prefix it assigns mass `sB/G` to a terminal repeat and `p_i/G` to the next specified discovery, then splits that discovery by its stop bit. Paths with a different next discovery drop out. It averages the outer products `R Tᵀ` over the surviving histories before applying the kernel. This preserves the mean and cannot increase covariance.

For equal prior counts, `K=3`, `L=1`, `H=2`, and `m=(1,2)`, the order `(0,1)` has probability `25/54`. Conditional means for `R₁` and `T₁` are `18/25` and `27/50`. Multiplying marginal means gives a directed increment of `99/625` in the high slot. The correct answer is `9/50`. The shortcut gives overall mean `91/600` instead of `1/6`.

In fact all three rules agree after conditioning in any two-label menu. Given the first ticket label, the increment still has mean `π−p` by the pilot identity. A singleton order gives zero. Only one other order remains, so its conditional estimate is uniquely determined.

## Bounds and Sharpness

Let `W` sum the absolute edge transfers before combining coordinates. Take `a ≤ x_i ≤ b` on paid slots. Since the weights `R_i T_j` sum to one,

```text
directed     W ≤ (b−a)/(2a)
symmetric    W ≤ (b−a)/(b+a)
split        W ≤ 1−s.
```

Within a bin the ratio is below two. This bounds a same-bin transfer by `1/2` when `s ≤ 1/2`. For `s > 1/2` there is one bin and the directed bound is `(1−s)/(2s)`. Across bins only the larger first multiplier contributes, giving at most `1−s`. In every case `|D_i| ≤ W`, `||D||₁ ≤ 2W`, and `||D||₂² ≤ 2W²`. The bounds survive conditioning.

For sharpness, give each of `K` labels prior `ε` and an unseen label the rest. Condition on discovering those `K` labels in a fixed order. The shortest path has probability `s^K ε^K`. Longer paths using only these labels have total probability at most `(K ε)^(K+1)`. Thus one ticket per list dominates as `ε` tends to zero. The vectors approach the point masses at the penultimate and final discoveries. Give them multipliers `a,b` for the first two rules. For split with `s ≤ 1/2`, give them `1,s`. These examples approach the respective bounds even after conditioning. When `s > 1/2` the sharper single-bin bound applies instead. Adding the prior can leave negative entries.

## Second Moments

Given the two stages, draw a virtual pair independently from `R,T`. Its marginal law is `π ⊗ p`. The estimator averages its contribution. By Jensen, before or after conditioning on order,

```text
E[D Dᵀ] ⪯ ∑_{i<j} p_i p_j (x_i−x_j)² C_ij b_ij b_ijᵀ/Z
C_ij = α_ij²/x_i + α_ji²/x_j.
```

Directed weights give `C_ij = (1/x_i + 1/x_j)/4`. The symmetric choice minimizes this quadratic at `1/(x_i+x_j)`. Split uses the directed value within a bin and `1/max(x_i,x_j)` across bins. The within-bin value is also at most `1/max(x_i,x_j)` since the ratio is below two.

Now bound the **whole** menu by `[a,b]`. Taking traces reduces the right side to the mean of `(x−y)² C(x,y)/Z` for two independent prior draws. For split use the upper bound on `C`. The three numerators are convex in each variable separately. For fixed `y`, the directed second derivative is `(1/y + y²/x³)/2` and the symmetric one is `8y²/(x+y)³`. The split bound has second derivative `2/y` below `y` and `2y²/x³` above, with matching zero slopes at equality.

Replace each variable by a mixture of endpoints preserving its mean. This bounds the trace by `2 C(a,b)(Z−a)(b−Z)/Z`, using the split upper bound where needed. Maximizing at `Z = √(ab)` gives

```text
directed     E ||D||₂² ≤ (a+b)(√b−√a)²/(2ab)
symmetric    E ||D||₂² ≤ 2(√b−√a)²/(a+b)
split        E ||D||₂² ≤ 2(√b−√a)²/b.
```

Subtract `||π−p||₂²` for mean squared error bounds. The bounds do not rank the actual errors. For three uniform labels and `K=3`, take `[L,H]=[50,100]` and `m=(50,51,51)`. After conditioning, the symmetric error is slightly higher than directed and the split error is over 16% higher. With `[1,10]` and `m=(1,1,10)`, both alternatives reduce error by over 34%.

## A Policy Step Can Lose

For logits `log p + ηD`, the teacher cross-entropy decrease is `η π·D − log ∑ p_i exp(ηD_i)`. Its derivative at zero is `(π−p)·D`. For counts `(8,1,10)`, `m=(2,3,1)`, bounds `[1,3]`, three lists, and order `(0,1)`, each estimate is `d(e₁−e₀)` for some `d > 0`. Since `π−p=(72,28,−100)/551`, the derivative is negative. Concavity gives a loss for every positive step on that order.

The expected derivative is `||π−p||₂²`, but a fixed finite step can still lose on average. In the equal-count two-label example, either full order gives gain `3η/50 − log cosh(9η/50)`. At `η=6` this is at most `log 2 − 36/50 < 0`. Singleton orders give zero.

Run `python3 -BS crates/bench/compare/compute/parallel/projection/stages/exact.py` to verify the branch means, increments, bounds, and counterexamples.
