# One Request with Two Unknown Normalizers

Let p be a known prior on a finite menu. Fix two functions m and x in [s, 1] before drawing anything, with `0 < s < 1` and `v=1−s`. Write `M=Σ p_i m_i`, `Z=Σ p_i x_i`, `u_i=p_i m_i/M`, `π_i=p_i x_i/Z`. The target is the vector μ = u−π, the gradient of the teacher cross entropy in the student log scores. Hold the teacher fixed. We use **only** p, m and x on the slots paid for by a single list. In particular the algorithm need not evaluate M, Z, u or π. A dense label `u−G` would additionally require u. No claim about derivatives through proposal generation or fitting on replayed labels is intended.

## A Weighted Position

Generate N independent proposals from p given `Pr(N=n)=s v^(n−1)`. Let `i_t` denote proposal t. For every nonterminal position t form the following weight, including a factor 1/v for the current position.

```text
c_t = (m_(i_t)/v) ∏_(r<t) [(1−m_(i_r))/v]
C = Σ_(t<N) c_t
```

Select j on the **strict** suffix after t. Use independent teacher tests with acceptance probability `(x_j−s)/v` at nonterminal positions and accept the terminal unconditionally. Sharing each position's test among all suffixes is allowed. Form

```text
a = m_i x_j,    b = x_i m_j,    w_ij = (a−b)/(a+b)
h(i,j) = w_ij (e_i−e_j),        G = Σ_(t<N) c_t h(i_t,j).
```

Weight the joint law of a list and a marked nonterminal position t by `c_t`. The probability of reaching t and having at least one later ticket supplies exactly `v^t`, cancelling all powers of v in the weight. The first t proposals therefore follow ordinary rejection with student acceptance m until its first success, followed by a fresh geometric teacher list. The sum over marks has total mass one, so `E C=1`. Under this marked law the endpoints are independent with laws u and π. Summing opposite orientations gives `(u_i π_j + u_j π_i) w_ij = u_i π_j − u_j π_i`. Hence `E G=μ`. Each realization sums to zero and vanishes at proportional scores. Conditioning on the paid record [removes every auxiliary draw](record.md).

### Controlling Random Weight

Let `E*` denote expectation in the marked law. Cauchy gives

```text
E ‖G‖² ≤ E [ C Σ c_t ‖h(i_t,j)‖² ] = E* [ C ‖h(i,j)‖² ].
```

It is important to control C **given both endpoints**. Unconditional moments alone do not prove a bound that vanishes with the error. For an ordinary list let `g_j=E[C | teacher from its start selects j]`. Set

```text
β = Σ p_i (1−m_i)(1−x_i)/v,   d = 1−Σ p_i (1−m_i)²/v.
```

A terminal gives zero weight. At a nonterminal i the recursion is `C=[m_i+(1−m_i)C']/v` for a fresh suffix. Separating immediate teacher acceptance at j from rejections gives

```text
g_j = Z(1−s/x_j)/v + Σ p_i(1−x_i)m_i/v + β g_j
    = 1 + (s/v)(1−Z/x_j)/(1−β).
```

Since `1−β ≥ Z ≥ s`, this gives `g_j ≤ 2`. In the marked experiment, conditional on endpoints, there is probability M that the first proposal is the successful i. Otherwise the initial rejection of k has mass `p_k(1−m_k)` and both endpoints remain to be drawn. Applying the same recursion to `F=E*[C | i,j]` gives

```text
v F = M [m_i+(1−m_i)g_j] + Σ p_k(1−m_k)[m_k+(1−m_k)F]
F = 1 + [s/v + M(1−m_i)(g_j−1)/v]/d ≤ 2+1/v.
```

Here `d ≥ M ≥ s`. By the [pair distance inequality](../../pairs.md#risk) and [scalar comparison](../../one.md#a-bound-for-every-finite-menu),

```text
E ‖G−μ‖² ≤ 2 (2+1/v) E_(u⊗π) w² − ‖μ‖²
          ≤ 2 (2+1/v) min(9/8, 2/(1+s²)) KL(π ‖ u).
```

For features in a ball of radius R multiply the last bound by `2R²` using the diameter. The [binary lower bound](../../one.md#a-necessary-constant) continues to apply even if the student is fully known. The upper and lower constants have the same order for every floor and their ratio tends to one as s approaches one. The precise binary constant [fails for these weights on some larger menus](limits.md).

### Why Bound the Contrast

One can expand both inverse normalizers directly. For each `t<h≤N`, with labels i,j, use `(a−b)(e_i−e_j)/(2v)` times the products of `(1−m)/v` before t and `(1−x)/v` strictly between t and h. Summing over t and the positive lag cancels the survival powers and gives the two geometric sums 1/M and 1/Z. This also has mean μ. But take `p=(s,v)`, `m=(1,1)`, `x=(1,s)`. A first rare ticket followed only by common tickets at length n has probability `s² v^(2n−2)`. It contributes `−(n−1)(e_1−e_2)/2`. Consequently the second moment is at least `s² v²(1+v²)/(2(1−v²)³)`, asymptotic to `1/(8s)`, while `KL(π ‖ u) ≤ log(1/s)` for s below 1/2. Subtracting the bounded squared mean cannot fix this divergence. Bounding each contrast before summing over the mark avoids it.
