# Compressing a Centered Sample with Ties

Let K ≥ 2 real numbers `y_j` sum to zero. Add them by label to obtain Y and write `n_i` for the multiplicities. Assume that the y values are constant within each repeated label, as in the [tangent calculation](tangent.md). Put `T=Σ y_j²`, `C=Σ n_i(n_i−1)`, `b=⌊K/2⌋+1` and `β=(K−2)/K−C/[K(K−1)]`. Then for minimum second moment with b slots,

```text
Φ_b(Y) − ‖Y‖² ≤ β T.
```

If only one label occurs, T=0. Otherwise `C≤(K−1)(K−2)` and β is nonnegative. In particular, keeping all labels works when their number is at most b.

## Some Labels Repeat

Let c≥1 labels repeat, l occur once and `r=K−2c−l`. Assume `c+l>b`. Keep the repeated labels for sure. Sample b−c singletons uniformly without replacement, multiplying them by `l/(b−c)`. The extra second moment is at most `γT` for `γ=l/(b−c)−1`. We claim γ≤β. First,

```text
1−γ ≥ 2(r+1)/(K+1−2c)
K(1−γ)−2 ≥ 2r + 2(2c−1)(r+1)/(K+1−2c).
```

The right side is at least `[r(r+3)+2c]/(K−1)` because `r+3 ≤ K+1 ≤ 2(K−1)` and `2c−1≥c`. Concentrating all r excess copies in one repeated label gives the largest possible C, namely `r(r+3)+2c`. This proves the claim. Uniformly sampling the singletons is just an upper bound. The actual rule uses magnitudes.

### All Labels Distinct

Now `‖Y‖²=T` and we need `Φ_b(Y)≤2(K−1)T/K`. For even K a uniform sample of b entries costs `KT/b`, which suffices. For odd K the half-slot matters.

If there are at most b nonzero values keep them all. Otherwise apply the threshold rule to magnitudes. With no heavy entry it costs `‖Y‖₁²/b`. Since y is centered, Cauchy on each sign gives `‖Y‖₁²≤(K−1/K)T`. This is exactly enough when `b=(K+1)/2`. With h≥1 heavy entries, each has magnitude at least λ, the common light weight. The remaining entries have absolute total `(b−h)λ`. Let H denote the heavy squared sum. Then

```text
Φ_b(Y) / T ≤ [H + (b−h)λ²] / [H + (b−h)² λ²/(K−h)]
           ≤ b / [h + (b−h)²/(K−h)].
```

Here `H≥hλ²`. The last denominator increases with h, since it equals `2b−K+(K−b)²/(K−h)`. At h=1 for odd K the upper bound is `2(K+1)/(K+3)`, at most `2(K−1)/K` for K≥3.
