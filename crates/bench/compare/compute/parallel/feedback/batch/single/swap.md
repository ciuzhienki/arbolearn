# Choose Which Endpoint to Mark First

In the [ordinary mark construction](marks.md), condition on the set of paid labels. For an ordered pair (i,j) choose the construction with the higher first acceptance score. If `m_i≥x_j` it uses ordinary student rejection until accepting i and a fresh teacher list for j. Otherwise swap the roles, still retaining endpoint i for the student and j for the teacher. Use half the contribution from each at ties. This is a rule for combining conditional contributions to an estimator. Sampling one direction and keeping only pairs it prefers would lose mass.

Both orders give the **same** unconditional ordered mass `u_i π_j`. The choice depends only on those two labels and their scores. Thus the sum of the retained flows still averages to μ. In the [subset calculation](record.md#keep-just-the-set) the first order contributes the factor `m_i(1−r)+r m_i x_j`, the other `x_j(1−r)+r m_i x_j`. This changes `m_i+m_j` to `max(m_i,x_j)+max(m_j,x_i)`. The new formula uses no unpaid scores. Both orientations have the same `E w²`. For a conservative general bound, split the estimator into the two directions, use the marked second moment proof with the squared selection factors and then `‖a+b‖²≤2(‖a‖²+‖b‖²)`. The selection factors sum to one at each ordered pair. This gives at most **twice** the previous uncentered bound, including conditioning. For the swapped direction use the same `E_(u⊗π) w²` and hence the same divergence direction.

## Arbitrary Splitting at the Lower Score

One action has mass ε and scores m and x, unequal in [s,1]. All others have mass `(1−ε) q_j` and scores s for both roles. Keep the finite positive distribution q and scores fixed as ε decreases to zero. Then

```text
limsup (1−s²) E ‖G−μ‖² / (4 KL(π ‖ u)) ≤ max(m,x) ≤ 1.
```

This includes any number of common groups of unequal sizes. In particular it closes the [split example](limits.md#a-third-action) for the new estimator. The proof is a limit for **one rare label**, with both score functions at the floor elsewhere.

To first order, the rare label appears once with probability ε/s. Conditional on that event, the number M of common tickets has limiting law `P_n=s²(n+1)v^n`. The common tickets are iid q. Write S for their set, `C_j` for multiplicities and

```text
Y=M/(M+1),    z(S)=E[Y | S],    a_j(S)=E[C_j/(M+1) | S].
```

The limiting gradient on such a set is `(m−x)(z,−a)/v`. To verify, restrict to common labels of total mass r under q. In the subset formula `D_m,D_x→1−vr`, the contrast is `(m−x)/(m+x)` and the two maxima sum to m+x. The rare coordinate of the unnormalized flow divided by ε tends to `s(m−x)r/(1−vr)²`, with common shares `−q_j/r`. The same result follows by summing `P_n n r^n/(n+1)` and multiplying by `(m−x)/(sv)`. Subset differences identify every conditional value, including zero at the singleton. Sets missing the rare label have zero flow.

### Charging Variation to Distinct Common Labels

It suffices to prove `E[z²+Σ a_j²]≤2v/(1+s)`. Indeed the squared mean is negligible and `KL/ε→[x log(x/m)−x+m]/s≥(x−m)²/[2s max(m,x)]` by curvature.

Let `c=E[Y | M>0]=1/(1+s)` and `V=E[1{M>0}(z−c)²]`. Then `E z²=v c+V`. For a new common ticket I independent of the list,

```text
V = E[1{M>0}(Y−c) z(S)]
  = v/(1+s) E[Y (z(S∪{I})−z(S))].
```

The second identity is summation by parts on n. For `n≥0` the sum over `m>n` of `P_m(m/(m+1)−c)` equals `s² n v^(n+1)/(1+s)`. Shift to the longer list and use exchangeability to choose its last ticket uniformly. This gives

```text
2V = 2/(1+s) E[ (M−1)/(M+1) Σ_(j with C_j=1) (z(S)−z(S without j))/M ],
```

with zero at M=0. Only the last occurrence of a singleton can change the set. For a fixed S of size `k≥2`, let `L=1−z(S)≤1/(k+1)`. Removing one distinct label leaves a set with z at least `(k−1)/k`. Hence each difference is at most `1/k−L`. There are at most k terms, and `(M−1)/[M(M+1)]≤1/(M+1)`. Taking conditional expectations bounds this contribution to 2V by `2(1−kL)L/(1+s)`.

Every positive `a_j≥L` and their sum is `1−L`. Their squared sum is largest when all but one equal L. Consequently

```text
z²−Σ a_j² ≥ (k−1)L[2−(k+2)L] ≥ 2(1−kL)L.
```

The last difference is `(k−2)L[2−(k+1)L]≥0`. Sets of size zero or one contribute zero on both sides of the comparison with the shifted sum. Integrating gives `2V≤E[z²−Σ a_j²]` and proves the claim. This proof avoids inferring a covariance sign for conditional ticket fractions.

For the previous three-action split take the local limit `δ→0` at each fixed s after ε tends to zero. The leading coefficients above apply by continuity after dividing by δ. The common score tends to s. In the final `s→0` limit the subset with common mass `1−s` carries one quarter of both the first-order probability and the gradient mass. The complementary joint set carries three quarters of each. The old factors 3/16 and 13/16 are replaced by 1/4 and 3/4, yielding limiting ratio one.
