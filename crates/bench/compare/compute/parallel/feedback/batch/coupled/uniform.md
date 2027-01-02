# A Neighborhood Uniform in Scale, Prior, and List Count

Use [role averaging](exchange.md), or its single-slot shortcut, then compress the vector to b=⌊K/2⌋+1 entries shared across signs. In real arithmetic define

```text
v = (u+π)/2          δ_i = (u_i−π_i)/(u_i+π_i)
d = max_i |δ_i|      ρ = d²/(1−d²)       T = E_v δ².
```

Both estimates G satisfy the finite inequality

```text
E ‖G−μ‖² ≤ (4/K) (1+d/3) (1+23ρ/3) KL(π ‖ u).
```

In particular, the factor tends uniformly to one as the largest relative discrepancy vanishes. This is independent of menu width, score floor, K, the prior and any scaling between the two models. The right side may be loose for substantial d. For the integrated estimate take the minimum with the [global cap bound](allocation.md). No computation of v or δ is required.

## Conditional Imbalance

Write `q_ij` for the probability of an ordered accepted pair, M and X for the normalizers and C for the prior average of the pointwise maximum. Use the independent fair slot choice Y and signed conditional role probability h in the [shortcut](exchange.md). Its label has law v and `E[h | Y=i]=δ_i`. We claim

```text
E[|h| | Y=i] = Σ_j |q_ij−q_ji| / (2v_i) ≤ d.
```

Suppose i favors the student, including ties. A negative h requires j with strictly higher δ. Such j also favors the student since the student region is δ ≥ (X−M)/(M+X). For two such labels, q_ji−q_ij equals `2(M/C) v_i v_j (δ_j−δ_i)` by the [joint law](exchange.md). Hence

```text
E[|h| | Y=i] = δ_i + 2 E[(−h)₊ | Y=i] = δ_i + (2M/C) E_v (δ−δ_i)₊.
```

The chord joining the endpoints ±d of the convex function `(δ−δ_i)₊` gives `E_v (δ−δ_i)₊ ≤ (d−δ_i)/2` since δ has mean zero. Use M≤C. The other case follows by reversing the roles. Equality is possible with uniform prior, m=(3/4,1/4) and x reversed. At d=0 both estimates vanish.

### A Centered Comparison

Let W be the shortcut vector **before** compression. On two selected labels i,j the edge is

```text
R (δ_i−δ_j)(e_i−e_j)       R = (1−h₁ h₂)/(1−δ_i δ_j).
```

Given all K selected labels, the values of `h` are independent. Hence `E R=1`, `E(R−1)² ≤ ρ` and `E|R−1| ≤ 2 ρ` conditionally. Indeed with z=δ_i δ_j, `h² ≤ |h|` gives `E(R−1)² ≤ (d²−z²)/(1−z)²`, increasing up to z=d². The triangle inequality gives `E|R−1| ≤ (d²+|z|)/(1−z) ≤ 2ρ`.

Set Z equal to W with every R replaced by one and let B=W−Z. The [centered sample bound](tangent.md) with prior v and direction −2δ gives `E Φ_b(Z)−‖μ‖² ≤ 8T/K`. Here the centered statistic is used exactly. Its average of pair differences has expectation `2vδ=μ`. A single edge of B has mean zero and second moment at most `4 ρ T`. Averaging the symmetric kernel over pairs gives `E‖B‖² ≤ 8 ρ T/K`. Indeed the single-list projections on the two inputs are orthogonal, each accounting for at most half the second moment. Disjoint edges have zero covariance and each edge meets 2(K−2) others. Also `E[B | labels]=0` so the ordinary squared norm grows in expectation by just `E‖B‖²`.

### Controlling the Compression Cost

Let `e(z)=Φ_b(z)−‖z‖²`. This extra cost equals

```text
max over λ≥0 of   Σ_i [λ² − (λ−|z_i|)₊²] − bλ².
```

This follows by optimizing inclusion probabilities with multiplier λ², or substituting the [threshold rule](endpoints.md). Take zero when compression is unnecessary. Otherwise the maximizing threshold satisfies `Σ min(λ,|z_i|)=bλ`, so `λ≤‖z‖₁/b`. At fixed λ each summand is 2λ-Lipschitz. Divide the line from Z to W into equal pieces. Bound each increase using its right endpoint's maximizing threshold in both expressions. In the limit this gives

```text
e(W) − e(Z) ≤ (‖W‖₁+‖Z‖₁) ‖B‖₁/b
```

by convexity of the norm along the segment. Let L be the average of `|δ_i−δ_j|` over the sample pairs. For the sorted observations `y₁≤…≤y_K` with average a,

```text
L = 2 Σ_j (2j−K−1)(y_j−a) / [K(K−1)]
E L² ≤ 4(K+1)T/(3K).
```

Use Cauchy with `Σ_j (2j−K−1)²=K(K²−1)/3` and `E Σ_j(y_j−a)²=(K−1)T`. Given the selected labels,

```text
‖Z‖₁ ≤ 2L        E ‖B‖₁ ≤ 4 ρ L         E ‖B‖₁² ≤ 4 ρ L².
```

For the last inequality apply Jensen with weights proportional to the absolute differences. Zero L needs no bound. Hence `E[(‖W‖₁+‖Z‖₁) ‖B‖₁ | labels] ≤ 20 ρ L²`. Using `b≥(K+1)/2`, the extra cost increases by at most `160 ρ T/(3K)` in expectation. Together this gives `8(1+23ρ/3) T/K`. Convexity transfers the bound to the integrated estimate.

Finally `r log r−r+1 ≥ 3(r−1)²/[2(r+2)]` for r>0. The value and derivative agree at one, and the second derivative comparison reduces to `(r−1)²(r+8)≥0`. Taking `r=π_i/u_i` gives `KL ≥ E_v[6δ²/(3+δ)] ≥ 2T/(1+d/3)` as required.
