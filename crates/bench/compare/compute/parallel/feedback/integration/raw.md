# The Exact Worst Case before Conditioning

Take the [single pair](../one.md#divide-at-a-stopping-time) without integrating over any randomness. At a fixed floor s and any fixed dimension at least two, the least constant C in

```text
E ‖Y−π‖²₂ ≤ C KL(π ‖ u)
```

over all admissible p, m, and x is

```text
C(s) = 2 (2−s)/(1−s) · f(max{s², t₀})
f(t) = (t−1)² / [(1+t)(t log t−t+1)]
(3t₀+1) log t₀ = (t₀+3)(t₀−1),     0 < t₀ < 1/2.
```

This is the constant of a **specified estimator**. The [optimal binary estimator](../one.md#attaining-the-bound-on-two-actions) has a strictly smaller constant at every floor. Order and set integration can use C(s) as an upper bound. Neither inherits the matching lower examples.

## Upper Bound

Use `f(1)=1` by continuity. On `t≥1`, the second derivative comparison for [the entropy bound](../sharp.md#closing-the-bound) gives `f(t)≤1`. On `(0,1)` its derivative has the opposite sign to

```text
A(t) = (3t+1) log t − (t+3)(t−1)
A′(t) = 3 log t + 1 + 1/t − 2t
A″(t) = −(2t−1)(t−1)/t².
```

The derivative of A decreases from positive infinity to a negative value at 1/2, then increases to zero at one. Hence A rises from negative infinity to a positive maximum and then decreases to zero. This proves the uniqueness of t₀ and gives the supremum of f on `[s²,∞)` in the formula for C(s). Now `π_i/u_i ≥ s²`. Apply the [pair distance bound](../pairs.md#risk) and `1/q ≤ (2−s)/(1−s)`.

### Matching Example

Choose any `s² ≤ t < 1`. Use `p=(ε,1−ε)` and `m=(1,s)`. If `t≥s` take `x=(t,s)`. Otherwise take `x=(s,s²/t)`. Both choices are feasible. As ε decreases to zero, `u₁ ∼ ε/s`, `π₁/u₁ → t`, and `q → (1−s)/(2−s)`. Only opposite-label pairs after success have a nonzero increment. Their total conditional probability is asymptotic to `u₁(1+t)` and the absolute contrast tends to `(1−t)/(1+t)`. The squared separation `‖π−u‖²₂` is second order. Thus

```text
E ‖Y−π‖²₂ / u₁ → 2 (2−s)/(1−s) · (1−t)²/(1+t)
KL(π ‖ u) / u₁ → t log t−t+1.
```

For higher dimensions split the second label into any positive shares with identical m and x. The probability of drawing a nonzero contrast and its squared increment stay the same. KL is unchanged and the squared separation is still second order. Taking the maximizing t proves equality of the uniform constants. Opposite unit scalar features on the two groups double the squared increment and attain the analogous factor two for feature error.

### Size of the Gap

Relative to `4/(1−s²)` the exact ratio is `(2−s)(1+s) f(max{s²,t₀})/2`. It exceeds one on the open interval. Its supremum over floors lies between **1.25516 and 1.25517**. [raw.py](../checks/raw.py) bounds all logarithms by rational intervals. It brackets t₀ within `10^(−14)`. Below s=0.47 the quadratic factor times the global peak of f suffices. Above 1/2 both factors decrease. On each remaining subinterval, bound the quadratic by its right endpoint and the f factor by its left endpoint. Forty subdivisions suffice. A finite binary witness at `s=0.48472`, `ε=10^(−8)` exceeds 1.25516 by direct absorption.

### Why Fitting the Rare Limit Alone Can Fail

Try spreading each term in the expansion of 1/Z across all longer lists. For length one return u. Otherwise randomly permute the n proposals, use the first two i,j, and put `w_k=(1−x_k)/(1−s)` on the remaining positions. Let `P_l` be their prefix product of length l, starting at `P_0=1`. Add to u the average over **all** permutations of

```text
(x_i m_j−x_j m_i)(e_i−e_j) W / [2 M (1−s²)]
W = 2 P_(n−2) + Σ_{l=0}^{n−3} P_l .
```

This is unbiased. The expected half-edge without W is `M Z (π−u)`, independent of the remaining proposals. In the length average, prefix l has total weight `2s v^(l+1)+v^(l+2) = (1−s²)v^l`, with `v=1−s`. Its expected product is `[(1−Z)/v]^l`, giving the desired normalization. When all common proposals have score s and exactly one rare proposal appears, W equals n on every differing pair. This cancels the inverse length probability of drawing that rare proposal.

Instead take `p=(s,1−s)`, `m=(1,s)`, `x=(1,1)`. For `n≥3`, W is always one. On exactly one rare occurrence the absolute first coordinate of the averaged increment is `1/[M(1+s)n]`. The unconditional probability of this length and event is `n s² v^(2n−2)`. Consequently

```text
risk ≥ 2 Σ_{n≥3} v^(2n−2)/n / [(2−s)²(1+s)²] − 2 [1/(2−s)−s]².
```

This diverges as s tends to zero, although `KL(π ‖ u)=log(2−s)+s log s` is below log 2. At `s=10^(−6)` the risk is above 5.31 against a target below 2.78. Drop this length weighting from uniform guarantees. The counterexample concerns this formula before any set conditioning.

Run `python3 -BS ../checks/raw.py` in this directory to verify the numerical bounds.
