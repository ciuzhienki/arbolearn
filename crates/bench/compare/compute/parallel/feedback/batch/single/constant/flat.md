# Sharp Local Risk for a Constant Student Score

Take the [single request](../marks.md) with prior p, floor s, `v=1−s`, constant student score a in [s,1] and teacher scores `x_i=a(1+εδ_i)`. The perturbation direction must be feasible as ε tends to zero from above. Write `d=δ−E_pδ`, `σ²=E_p d²`, `μ=u−π` and `μ′=−p⊙d`. In exact arithmetic the ordinary marked gradient G satisfies

```text
lim E ‖G−μ‖² / ε²  ≤  σ²/v.
```

This holds for the raw tickets with shared suffix tests and for the [discovery order calculation](../record.md), including its ordered cubic kernel. For both raw and order the constant is best possible uniformly over finite menus at each s. Both set calculations, ordinary and [swapped](../swap.md), satisfy the inequality too. Their sharp local constants may be smaller.

For a nonconstant direction `KL(π ‖ u)=ε² σ²/2+o(ε²)` by Taylor expansion. Thus the local ratio to the [binary benchmark](../../../one.md#a-necessary-constant) is at most `(1+s)/2`. Unequal student scores can exceed this smaller bound even with two labels. This is a result about the centered error of a gradient at a fixed student. It says nothing about a sequence of iterates.

## A Random Graph Independent of the Labels

Let `q=(1−a)/v`, `z=vq²`. Conditional on list length N, each ticket i before N has mark weight `b_i=(a/v)q^(i−1)`. At each position draw one uniform, used by **all** suffixes. Connect i to the first later successful teacher test, including the automatic success at N.

At zero perturbation all nonterminal tests succeed with probability `1−q`, independently of labels. The graph has no multiple edges. The contrast is initially zero and its vector derivative on an edge with labels y and t is

```text
h(y,t)=(δ_t−δ_y)(e_y−e_t)/2.
```

Almost surely each uniform avoids its limiting threshold, so the edges eventually stay fixed. The scaled signal is bounded by a constant times N for all sufficiently small ε. Geometric N has finite second moment. This proves convergence in mean square to the weighted edge sum, even at q equal to zero or one. Conditional expectation transfers the limit to discovery order. The [ordered contrast](../../linear.md) differs from the symmetric one by at most a constant times its square, so its derivative agrees. After conditioning on the set the two role choices have equal first derivatives because their subset coefficients agree at equal scores and the contrast vanishes there.

### Weight Moments

Let C be total edge weight, T the sum of squared edge weights, and D half the sum of squared weighted degrees. Summing geometric series using `Pr(N>i)=v^i` gives

```text
E C=1,    B=Var C=s/[v(1−z)],    E T=a²/[v(1−z)].
```

For example, with probability v the first position is nonterminal and `C=a/v+qC′` for an independent fresh total C′. Otherwise C is zero.

For `i<j<N` the two outgoing edges meet if and only if the open interval between i and j contains no successful test. If j succeeds it ends the first edge. Otherwise both edges end at the same later success. Their meeting probability is `q^(j−i−1)`. The extra term in D sums one product per meeting pair, giving

```text
A=E D=E T+Σ_(i<j) b_i b_j v^j q^(j−i−1)=E T+a²q/(1−z)²,
(1−vA)(1−z)²=qv(1−q)[1−v²q²+qv(1−q)] ≥ 0.
```

Consequently `E T≤A≤1/v` and `B≤1/v` since `1−z≥s`.

### Centering

For independent labels the kernel has mean μ′ and second moment σ². Put `c=‖μ′‖²`, `τ=σ²−c`. Its projection on the first label is

```text
E[h | y]=(μ′−d_y(e_y−p))/2,
g=Var(E[h | y])=[(1+‖p‖²)σ²−3c]/4.
```

Variance here is the expected squared Euclidean distance to the mean. The two centered one-label projections are orthogonal. Their sum is the orthogonal projection onto centered additive functions, hence `2g≤τ`. Using `g=τ/4` in general would be [incorrect](../flat-repair.md).

Given the graph, disjoint edges have zero covariance and meeting edges have covariance g. The conditional mean is Cμ′. Total variance is therefore

```text
(E T) τ + 2(A−E T)g + Bc  ≤  Aτ+Bc  ≤  σ²/v.
```

Conditioning the whole derivative on a discovery order or set can only decrease this variance.

### Sharpness and Limitations

Take a=1 and an even number n of equally likely labels, half with δ zero, half with δ equal to −2. Then σ²=1. The raw derivative is zero at N=1 and otherwise uses the first two tickets with weight 1/v. Its variance is `1/v−1/n`. From the terminal-first record predict zero with one distinct label, use the sole discovery and terminal with two, and use the first two nonterminal discoveries with three or more. This record function is exact whenever all tickets differ. A collision has probability at most `E[N(N−1)]/(2n)=v/(s²n)`. Each prediction and the raw value have norm at most `√2/v`. The variance lost by conditioning is at most the squared prediction error, at most `8/(s²vn)`. Take ε to zero first, then n to infinity.

For a=1 one also gets a finite bound for any teacher. On `N≥2` the endpoints are independent with distributions p and π. By the [pair inequality](../../../pairs.md#risk), their contrast squared has mean at most `E_p[(L−1)²/(L+1)]`, where `L=π/p≥s`. The [scalar argument](../../../one.md#a-bound-for-every-finite-menu) bounds this by `2 KL(π ‖ p)/(1+s)`. Multiplication by `2/v` gives the full binary upper bound. This calculation uses the symmetric contrast.

For unequal student scores, take s=1/2, prior (1/1000,999/1000), student scores (1,s) and perturb only the first score downwards. On the joint set of probability P the signal is μ/P and it is zero elsewhere. With r the student probability of the first action, the limiting set variance divided by `σ_u²/v` is `2vr(1−r)(1/P−1)=3996004/3006003>1`, where `σ_u²=Var_u δ`. The [exact checks](flat-results.md) include this case.
