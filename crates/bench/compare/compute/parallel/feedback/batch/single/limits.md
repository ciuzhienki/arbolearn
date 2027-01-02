# How Small Counterexamples Escape a Grid

Use the scale `R = (1−s²) E ‖G−μ‖²/(4 KL(π ‖ u))`. The [two-action optimum](../../one.md#attaining-the-bound-on-two-actions) has supremum one. The statements below apply to the [marked coefficients](marks.md) under the one-list information contract. In particular they do not describe the earlier [known-student set method](../../integration/sets.md).

## Rare Perturbations on Two Actions

Let `p=(ε,1−ε)`, `m=(1,t)`, `x=(1−δ,t)` with `t=s/(1−δ)`. Send ε to zero and then δ to zero at fixed s. The leading divergence is `εδ²/(2s)`. The squared mean is negligible. At first order in ε exactly one rare label contributes. Cases with two or more have probability at most `ε² E[N²]/2`. The gradient norm is bounded by a constant times `Nδ/v` for small δ, so their contribution vanishes at this scale by the finite fourth moment. The same reasoning applies after conditioning, by contraction in squared norm.

For a nonterminal rare label at position k+1, there are k preceding common marks and one rare mark. As δ decreases the teacher accepts no common nonterminal ticket in the limit, and always accepts the rare ticket. Dividing the gradient by `δ(e_1−e_2)/(2v)` in the sense of its scalar coefficient gives `1+sk`. The measure on k divided by ε is `v^(k+1)`. For a terminal rare label preceded by k+1 common tickets the coefficient is `s(k+1)` and the measure is `s v^(k+1)`. A one-ticket list contributes zero.

Thus the two relevant records, common terminal first and rare terminal first, have masses `εv/s` and `εv` to first order. In either record k has limiting law `s v^k`. The two conditional means are `1+v` and 1 and both conditional variances are v. Taking the second moments, then removing the variance and finally pooling both records gives

| Observation Used | Limiting R |
| --- | ---: |
| Raw tickets | `(5−3s)(1+s)/4` |
| Terminal and discovery order | `1+s(1−s)²/4` |
| Set | 1 |

Both of the first two limits exceed one for every interior floor. This is a concrete difference between conditioning on order and conditioning on the set.

### A Third Action

Split mass s from the common action to make a third with the same scores. Take the same successive limits. For a subset containing the rare action and common mass r, write `G=1−vr`. In the [subset formula](record.md#keep-just-the-set) the rare coordinate divided by εδ tends to f(r), and the probability of observing the rare action and at least one common action while staying in the subset, divided by ε, tends to g(r).

```text
f(r) = s r (G+s)/(2 G³),       g(r) = s (1/G²−1).
```

The common coordinates of the numerator are `−p_i f(r)/r`. For f use `D_m=D_x=G` at the limit and `w/δ→1/2`. For g differentiate `s r/G` in r and subtract the rare singleton. Obtain exact-set masses by differences at r equal to `1−s`, s, and 1. Now send s to zero. Then

```text
f(1−s)/f(1) → 3/16,     g(1−s)/g(1) → 1/4.
```

The subset of common mass s alone is negligible since `f(s)=O(s²)` and `g(s)` has order `s²`. The extra coordinate on the full set has vanishing relative size. Since `f(1)=1/s` and `g(1)` is asymptotic to `1/s`, the limiting R is

```text
(3/16)²/(1/4) + (13/16)²/(3/4) = 49/48.
```

A finite certificate uses `s=1/10000`, `ε=s⁴`, `δ=s²`. [limits.py](limits.py) bounds R in `[1.020738188444,1.020738188445]` with rational upper and lower logarithms. With two labels at `s=1/3`, `ε=10^−10`, `δ=10^−7`, R for the order alone lies in `[1.037036890824,1.037036890825]`. Neither violation occurred for the conditioned estimators on the reused grid. The counterexamples rule out a sharp claim for those particular estimators. They leave open what is achievable on three or more labels.
