# A Curvature Bound for Recursive Raw Values

A tangent evaluation can give a **lower bound and a rate**. One more positive linear recursion can give a **computable upper bound**. These statements concern the [fixed model in the protocol](protocol.md). Generating a model, changing support, and learning predictions remain separate questions.

## One Row

Give action i score `qᵢ` and prior mass `pᵢ > 0`. Let π maximize `π·q − λ KL(p || π)` at fixed λ > 0. The [raw value identity](../duality/reference.md) gives

```text
R(q) = π·q = max_ν {ν·q − Ω(ν)}
Ω(ν) = λ[1 − (Σ √(pᵢνᵢ))²]
μ = ∇R(q) = normalize(π²/p).
```

The maximum ranges over the action simplex. Use μ to differentiate and π to act. With at least two actions, let a and b be the two smallest individual masses, counting equal masses separately. Put `c = 1/(λ√(ab))`. For one action set c to zero. In any direction h,

```text
0 ≤ R″(q)[h,h] ≤ c Var_μ(h)
μ·h ≤ R(q+h) − R(q) ≤ log Σ μᵢ exp(c hᵢ) / c.
```

Read the right side at zero by continuity. The second inequality controls finite changes, including switches of the highest score. The coarser constant `2/(λ min p)` also follows from the derivative formula in the raw value identity. The sharper constant can matter when just one action has a tiny prior.

### A Direct Proof by Comparing Penalties

For an interior ν choose a direction u of zero sum and set `vᵢ = uᵢ/νᵢ`. Write `J(ν) = Σ νᵢ log νᵢ`. Differentiating the two penalties along u gives

```text
Ω″ = (λ/2) Σ_{i<j} √(pᵢpⱼνᵢνⱼ) (vᵢ−vⱼ)²
J″ =       Σ_{i<j} νᵢνⱼ (vᵢ−vⱼ)².
```

Each `√(νᵢνⱼ) ≤ 1/2`, so `Ω″ ≥ J″/c`. Integrate along the segment from μ to ν. By continuity at the endpoint the result includes boundary ν. The gap above the tangent to Ω at μ is at least `KL(ν || μ)/c`. The first order equation for μ says q differs from the gradient of Ω by a constant. Hence

```text
R(q+h) − R(q) ≤ max_ν [ν·h − KL(ν || μ)/c].
```

The optimizer on the right is proportional to `μᵢ exp(c hᵢ)`. This proves the upper bound. Reusing μ gives the lower bound. Expand at h scaled by a small scalar to get the variance inequality. The two KL terms here have different roles. The first acts on the policy π. The second bounds changes of the auxiliary optimizer μ.

### A Spectral Check and Sharpness

Let `bᵢ = √pᵢ` in this paragraph and `M = diag(q) + λbbᵀ − λI`. Its top eigenvalue R has positive unit eigenvector `x = √μ`. For a unit vector y orthogonal to x, set `vᵢ = yᵢ/xᵢ`. Using `Mx = Rx`,

```text
yᵀ(RI−M)y = λ Σ_{i<j} bᵢbⱼ xᵢxⱼ (vᵢ−vⱼ)²
          ≥ (2/c) Σ_{i<j} xᵢ²xⱼ² (vᵢ−vⱼ)² = 2/c.
```

The last sum is one by orthogonality. Here the inequality uses `xᵢxⱼ ≤ 1/2`. Differentiate the eigenvector equation with unit norm along h. On the orthogonal complement,

```text
(RI−M)x′ = diag(h−μ·h)x = z
R″ = 2 zᵀx′ ≤ c ‖z‖² = c Var_μ(h).
```

For two actions choose the scores to equalize the diagonal entries of M. Then `x = (1,1)/√2` and the spectral gap is exactly `2/c`. Equality holds for any h that varies across actions. With more actions choose the two smallest masses, equalize those diagonal entries, and send all other scores to minus infinity. The other coordinates of the unit eigenvector go to zero by their eigenvector equations. The limiting two by two matrix has the same gap and derivative ratio. Equivalently use `R″ = 2 Σ μᵢ(hᵢ−μ·h)²/(z₀−qᵢ)` with `z₀ = R+λ`. Thus no smaller uniform row constant suffices for unrestricted scores.

## A Complete Tangent Evaluation

Consider any finite acyclic graph with a common scalar payoff. Action scores are `r + PV` for fixed rewards r and transition rows P. Use nonnegative probabilities summing to one. A missing mass can go to an extra fixed terminal, allowing discounts in [0,1]. The map T applies R at every state. Priors, penalties, and support are fixed per state. Let A average P under μ at V and let C be the largest row constant. Write `V* = T(V*)`. Keep terminal entries exact throughout.

The derivative of one whole block with respect to its terminal scores is a probability row. Its law first draws from μ and then from P at each state. The block obeys the same curvature inequality with C. To see it, propagate a terminal perturbation. The first derivative at each state is its conditional mean. The second derivative adds a local curvature to the mean of the children's second derivatives. The local term is at most C times the variance across actions of the conditional means. By total variance this plus the propagated bounds is at most C times the terminal variance. In particular a perturbation that is an indicator gives `0 ≤ F″ ≤ C F′(1−F′)` for the value F of any starting state. Differences of two such functions need not be convex.

For arbitrary V define the residual `d = T(V)−V`. Evaluate the local affine supports all the way to the terminals. This is one Newton update L, given by

```text
L = T(V) + A(L−V) = V + l
l = d + A l,                 l_terminal = 0.
```

Each affine row is a global lower support. Therefore `L ≤ T(L)` and by induction `L ≤ V*`. Even if V was arbitrary, L is a lower solution. The [two-state scan](../temporal/math.md) computes the differences of these L values. Recomputing the common offsets from nonlinear evaluations gives a different vector. The guarantee here concerns the solution of the affine equations.

## A Sharp Bound on the Next Error

Assume now `V ≤ T(V)`, so `V ≤ L ≤ V*`. Write `e = V*−V`, `m = max e` and `z = T(V*)−T(V)`. By monotonicity, `0 ≤ z ≤ e`. The finite change inequality, monotonicity of the exponential mean in its scale, and Jensen's inequality for each transition give the following bounds for each state.

```text
A e ≤ z,                   exp(C z) ≤ A exp(C e).
```

Take C positive. Set `w(u) = u − exp(−Cm)(exp(Cu)−1)/C`. It is increasing on [0,m]. Thus

```text
z − A e ≤ w(z) − A w(e) ≤ w(e) − A w(e).
```

The new error satisfies `V*−L = z − A e + A(V*−L)`. Starting with zero terminal error, backward induction gives

```text
0 ≤ V*−L ≤ w(e)
max(V*−L) ≤ m − (1−exp(−Cm))/C ≤ C m²/2.
```

The final inequality follows by integrating `1−exp(−Cu) ≤ Cu`. For C zero all rows are affine and one solve suffices. The [limiting construction](limits.md) approaches both constants with growing finite models. This bound contains no extra factor for the number of stages. The initial m can still grow with the horizon. Small priors and penalties can make C large. For `Cm ≫ 1` the bound guarantees an absolute reduction of only about `1/C`.

### Why a Lower Solution Matters

Merely having `V ≤ V*` is insufficient. Take uniform priors, λ = 1, two states per layer, and zero rewards and terminal payoffs. Both states have actions leading to the two different successor states. At every decision guess `(0,−3/4)`. The true values are zero. The first state's residual is negative. At these scores the raw value is −1/4 and its slope in the second score is 1/5. Evaluating the tangent at equal successor values subtracts 1/10 each time. The last layer solves exactly. At H = 9 the new root error is 4/5, exceeding the initial 3/4.

For arbitrary V let m bound the absolute error and let b bound the range of the errors within any one level. The discrepancy between a row and its tangent at the exact continuation is at most `C b²/8` by integrating the variance bound twice and using `Var ≤ b²/4`. Include zero error for stopped transitions. The last layer contributes nothing. Thus the maximum error of one solve is at most `(H−1) C b²/8`. One may take `b = 2m`, or `b = m` when `V ≤ V*`. The second form can be useful on short horizons even for a lower solution.

Starting from a lower solution, as long as `Cm ≥ 1` the bound guarantees a decrease of at least `(1−exp(−1))/C`. Once `Cm ≤ 1`, each step at least doubles the negative logarithm of `Cm/2` unless the solve is exact. A finite graph with H decision layers also finishes after at most H exact evaluations from arbitrary input, since each evaluation fixes another layer next to the terminal. Neither argument guarantees a small number of waves at the required accuracy on a new model.

## Relation to Other Results

[Geist et al.](https://proceedings.mlr.press/v97/geist19a.html) develop regularized Bellman operators using convex duality. [Li et al., Theorem 3](https://arxiv.org/pdf/2310.07211#page=7) study local quadratic convergence of regularized policy iteration for discounted problems. Here the object being propagated is the raw value. The penalty Ω makes the supporting policy iteration explicit. The variance estimate gives the displayed bound for acyclic models, including unit continuation. The [parallel dynamic programming literature](https://arxiv.org/abs/2104.03186) supplies the scan viewpoint. No priority claim is needed for using these identities.

See [the upper construction](sandwich.md) for a computable interval that does not require knowing m.
