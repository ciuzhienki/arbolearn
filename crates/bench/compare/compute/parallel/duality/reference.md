# A Variational Formula for the Raw Reverse KL Value

**The identity holds on a fixed positive support at fixed penalty.** It supplies a supporting plane that can be evaluated on a changed score row. Its slope is generally different from the search policy. An action with zero prior, a binding KL limit, or a penalty that varies with the scores can change the conclusion.

## Two Policies and One Value

Let Q be a finite real score vector and p a positive probability vector over the retained slots. Fix λ > 0 in score units. The distribution π maximizes `π·Q − λ KL(p || π)`. We want its raw return R. For any probability vector ν on these slots write `A(ν) = Σ √(pᵢνᵢ)`, the affinity between the two distributions. Then

```text
R(Q) = π·Q = max_ν [ν·Q − λ(1 − A(ν)²)]
μᵢ = (πᵢ²/pᵢ) / Σⱼ (πⱼ²/pⱼ) = ∂R/∂Qᵢ.
```

Here μ uniquely attains the second maximum. The square on A matters. For example take `p = (4,1)/5`, `Q = (0,5/6)`, and λ = 1. Then `π = (3,2)/5` and `μ = (9,16)/25` even have different modes. Playing μ gives 8/15 in raw reward. Deducting 1/5 gives R = 1/3. Replacing π by μ in a training target or in an ordinary expectation changes the algorithm. To recover π from μ on positive support, normalize `√(pᵢμᵢ)`.

### Direct Proof

The barrier at zero and strict concavity give the first optimizer by equating partial derivatives. With one scalar z above every Qᵢ,

```text
hᵢ = z − Qᵢ,       πᵢ = λpᵢ/hᵢ,       Σ πᵢ = 1.
```

The sum decreases continuously from infinity to zero as z rises. Summing `πᵢ hᵢ = λpᵢ` gives R = z − λ. For every ν, expanding the following squares gives the exact gap.

```text
R − [ν·Q − λ(1 − A(ν)²)]
    = Σ hᵢ [√νᵢ − λ A(ν) √pᵢ / hᵢ]².
```

The cross term is `−2λ A(ν)²` and the last term sums to `λ A(ν)²`. The gap is zero precisely when ν is proportional to `pᵢ/hᵢ²`, proving the formula for μ. Differentiation of the normalizing equation gives the same slope. The raw value increases with each supported score, shifts by a common score shift, and is convex and 1-Lipschitz in the maximum norm.

The penalty is also the convex conjugate of R on the simplex. The inequality above gives one direction. To attain equality for an interior ν, choose `Qᵢ = z − λ A(ν) √(pᵢ/νᵢ)`. For a boundary ν use this formula with `(1−ε)ν + εp` in place of ν. In `ν·Q − R` only the originally positive slots contribute to the weighted gaps, giving the desired limit. Off the simplex a common shift or sending a negatively weighted score to minus infinity gives arbitrarily large values.

The penalty is strongly convex for each fixed positive prior. In the interior write `wᵢ = √(pᵢνᵢ)/A(ν)` and take a direction v with zero sum. The second derivative of the penalty is `λ A(ν)² Var_w(vᵢ/νᵢ)/2`. Since `wᵢ ≥ √(min p) νᵢ/A(ν)`, minimizing the weighted squared residual over constant centers bounds the variance below by `√(min p) Var_ν(vᵢ/νᵢ)/A(ν)`. Also `A(ν) ≥ √(min p)` and the latter variance under ν equals `Σ vᵢ²/νᵢ ≥ (Σ |vᵢ|)²`. This gives a strong convexity constant of `λ min p / 2` in the sum norm. Continuity extends the convexity inequality to the boundary.

### Prior Results

[Grill et al., Equations 7 and 8](https://arxiv.org/pdf/2007.12509#page=3) give the reverse KL objective and its reciprocal policy. [Appendix B.3](https://arxiv.org/pdf/2007.12509#page=13) derives the normalizer. [Howard and Frankston](https://proceedings.mlr.press/v306/howard26a.html) restrict to visited actions in Algorithm 8 and mix the posterior expectation with one prediction vote. Their [C implementation](https://github.com/bhoward73/rmcts/blob/69753dab928ef44af924a4b50d756cc2c31a6654/src/c/RMCTS.c#L310-L332) also normalizes the retained prior before this update.

The variational identity has a direct spectral precedent. Use a continuous time Markov generator `U = λ(1pᵀ − I)`, which refreshes a label from p at rate λ. It is reversible with respect to p. In [the finite state variational principle, Theorem 1, Equation 28](https://arxiv.org/pdf/q-bio/0611018#page=17), take their diagonal scores to be Q. The normalized left eigenvector of `U + diag(Q)` for the largest eigenvalue obeys exactly our equation for π. The eigenvalue is π·Q. Their [Equation 29](https://arxiv.org/pdf/q-bio/0611018#page=19) gives the penalty via the weighted inner product

```text
xᵢ = √(νᵢ/pᵢ)
−〈x,Ux〉_p = λ [Σ pᵢ xᵢ² − (Σ pᵢ xᵢ)²] = λ(1 − A(ν)²).
```

Their Section 5.2.2 relates the optimizing measure to the squared right eigenvector times p. [An earlier sensitivity result, Equation 21](https://arxiv.org/pdf/cond-mat/0202432#page=12) gives the corresponding score derivative. Thus the identity and derivative specialize existing variational results. The connection here is to the **raw** search backup. The broader [regularized Bellman framework](https://proceedings.mlr.press/v97/geist19a/geist19a.pdf#page=3) applies with the affinity penalty and optimizer μ.

## What Can Be Reused After a Score Change?

Let D change Q, with support, p, and λ fixed. Write `Δ = R(Q+D) − R(Q)`. Denote new quantities by primes. Subtract the two normalizations and use `h′ᵢ = hᵢ + Δ − Dᵢ` to obtain

```text
Σ pᵢ (Dᵢ−Δ)/(hᵢ h′ᵢ) = 0
Δ = σ·D,      σᵢ proportional to πᵢ π′ᵢ / pᵢ.
```

That secant uses both policies. For an estimate using only the old row, set

```text
δ = μ·D,        rᵢ = Dᵢ−δ,      V = Σ μᵢ rᵢ²
E = Δ−δ,        uᵢ = hᵢ−rᵢ,     g = min h − max r.
```

Expanding `1/h′ᵢ = 1/hᵢ + (Dᵢ−Δ)/(hᵢ h′ᵢ)` in the first equality gives a second exact identity and bounds.

```text
E = Σ μᵢ (Dᵢ−Δ)² / h′ᵢ
V / max u ≤ E ≤ max r
E ≤ V / min u                             if min u > 0
E ≤ (√(g² + 4V) − g) / 2                 for every D.
```

The first identity makes the supporting plane exact only for a common shift. The sum of its numerators is `V + E²`. Bounding the denominators by the extrema of `u + E` and cancelling E² gives the two variance ratios. The maximum of u is positive since `μ·u = μ·h > 0`. The secant gives the bound by max r.

For the final bound let b be the vector of square roots of p. The symmetric matrix `H = diag(Q) + λbbᵀ − λI` has top eigenvalue R by its Rayleigh quotient. Taking absolute values of the coordinates cannot lower that quotient. Its unit top eigenvector is `x = √μ`. On the subspace perpendicular to b the quotient is at most `max Q − λ`, so by the variational characterization the second eigenvalue is at most `R − min h`. A single slot is trivial.

In the decomposition along x and its orthogonal complement, `H − RI + diag(r)` has leading diagonal entry zero, coupling norm √V, and remaining block bounded above by −g times the identity. Its top eigenvalue E is at most that of the two by two matrix with diagonal `(0,−g)` and both other entries √V. This proves the last bound even across a change of best action. All three upper bounds use only the old row and D. For positive g, rationalize the last expression to avoid cancellation.

### Small Changes Can Still Be Expensive

Differentiating twice along D gives

```text
R″ = 2 Σ μᵢ (Dᵢ − μ·D)² / hᵢ.
```

Since `hᵢ ≥ λpᵢ`, this is at most `(max D − min D)² / (2λ min p)`. The [two smallest prior masses](../curvature/proof.md) give a tighter bound. Even for two actions no finite constant works for all positive priors. At λ = 1 take `p = (ε,1−ε)`, `Q = (1−2ε,0)` and `D = (1,−1)`. Curvature is `1/√(ε(1−ε))` while scores stay bounded. For three actions take an integer n > 2, λ = 1, `p = (1,1,n−2)/n`, `π = (1,1,2)/4`, `Qᵢ = 1 − pᵢ/πᵢ`, and `D = (1,−1,0)`. The curvature is `(n−2)/2` while scores stay bounded.

As λ decreases to zero with Q fixed, the value tends to max Q and both policies approach the prior conditioned on slots with the highest score. This follows from the vanishing mass away from them and the common denominator on a tie. Moving gaps of order λ can give other [tie limits](../../../../../../docs/design/details/recursive-search.md). As λ increases without bound, both policies approach p.

## Slots with Zero Prior

There are two distinct conventions. In the first, **exclude** zero prior slots, normalize over the remaining eligible actions, and apply the previous results. Let z₊ and R₊ denote that solution. In the second, allow all actions in the simplex with `0 log(0/x) = 0` by continuity in the weight at fixed positive x, and zero contribution also at x = 0. Let M₀ be the best excluded score. Then

```text
z_full = max(z₊, M₀)
R_full = max(R₊, M₀ − λ).
```

For the KL objective, positive prior slots require `πᵢ = λpᵢ/(z_full−Qᵢ)`. On each remaining slot the first order condition requires `Qᵢ ≤ z_full`, with equality whenever it receives mass. This leaves spare mass only above contact, assigned among the best zero prior slots. For the variational objective, the symmetric matrix gains a separate diagonal block with entries `Qᵢ−λ`.

- Below contact the full and restricted results agree.
- At `M₀ = z₊`, the KL policy still has no spare mass. The second optimization permits every mixture of the supported optimizer and distributions on the best zero prior slots. The full value has no unique supporting slope and is no longer differentiable.
- Above contact μ can put mass only on the winning zero prior slots. For `p = (1,0)`, `Q = (0,2)`, and λ = 1, the full KL policy splits equally and returns one. The full variational optimizer plays the second slot. Excluding it gives zero.

Taking a limit of positive priors can differ from excluding a slot. At λ = 1, `Q = (0,1)`, and `p = (1−s²,s²)` with 0 < s < 1, the policy is `(1−s,s)` while μ is `(1−s,1+s)/2`. Half the limiting slope sits at a slot with vanishing probability. With `Q = (0,2)` and prior mass `s(1+s)/2` on the second slot, R is 1+s. Dropping that small mass loses more than one. Missing prior mass alone cannot certify a small value error.

## Boundaries in Arbolearn

- [`PriorUpdate::reverse_kl`](../../../../../../src/root/_prior/limit.rs) uses the first convention with `β = 1/λ`. At β = 0 it conditions the prior. Its [reciprocal solver](../../../../../../src/root/_prior/reverse.rs) uses an offset `(z−max Q)/λ`. [`PriorValue::Expected`](../../../../../../src/root/_prior/value.rs) has the stated scalar meaning when actor scores and actor payoffs agree. An independent critic or another player's payoff need not satisfy the formula. The objective with the reverse KL cost subtracted has derivative π. The default forward KL update has another raw derivative, `πᵢ[1+β(Qᵢ−R)]`, which is negative on the first of two equal prior slots with scores 0 and 2 at β = 1.
- A binding [KL limit](../../../../../../src/root/_prior/limit.rs) changes β. With equal priors and λ = 1, choose the cap `KL(p || (1,2)/3)`. For scores `(0,3/4)` the policy reaches that cap. Raising the second score to one keeps the policy fixed, since the feasible upper endpoint is unchanged. The old unconstrained tangent gives 7/10, above the true 2/3. The slope drops from 4/5 to 2/3 at the threshold.
- [`Interior::Regularized`](../../../../../../src/alloc/_regularized.rs) uses a penalty of `√N/(N+width)` on scores normalized by their range. In original units λ changes with Q. For a concrete [allocation target](../../../../../../src/search/_route/_values.rs), use N = 9, width three, `p = (315,696,13)/1024` and `Q = (0,15/16,1)`. Then λ = 1/4, `π = (35,464,13)/512` and R = 7/8. At fixed Q, differentiation gives `∂R/∂λ = A(μ)² − 1`. Raising just the maximum score therefore has total derivative `μ₃ + (A(μ)²−1)/4 = −41/2936`. With the maximum at 65/64, the new λ is 65/256. At candidate `z = 7/8 + 65/256` the normalizing sum is `105054365/105131264 < 1`, proving the new raw mean is lower. This concerns weighting the supplied completed values by that target. It makes no claim about actual visits or the default backup.
- [`TreeRule`](../../../../../../src/search/_outcome/_revalue.rs) acts on visited branches. The root can substitute a uniform prior if masking removed every positive weight. [`prior_targets`](../../../../../../src/root/_prior.rs) requires positive mass. Recompute the row after changing the mask, normalization, visits, or action set. An active prediction guard or return bound can also replace a raw backup. The [device parameters](../../../../../device/src/targets/mode.rs) also distinguish direction, value objective, limits, and completion. These real arithmetic bounds need conservative rounding to certify an implementation. Squaring a tiny π before division can erase a supported slot. Subtracting λ from a rounded z can erase R.

## Composition on a Fixed Graph

For a shared scalar payoff with fixed nonnegative continuation weights, a fixed prediction vote, and a fixed chance law, a supporting plane at each decision gives a lower evaluation throughout a [finite acyclic graph](../factor/semantics.md) by induction. Its linear action weights are μ and its local intercept is `−λ(1−A(μ)²)`. Evaluate the resulting affine recursions with the ordinary reward, discount, and prediction terms. Recomputing these planes from that evaluation is a form of policy iteration. With exact evaluation on a finite acyclic graph, one more level above the leaves becomes exact at each iteration. On a chain the resulting affine pairs compose by `(a,b) ∘ (c,d) = (a+bc,bd)`, an associative rule for parallel scans. This evaluates the frozen planes. A single pass need not solve the original recursion.

For signed continuations reverse an interval when multiplying by a negative discount. At unit penalty and a uniform prior, moving from `(0,0)` to `(0,3/4)` gives the old tangent 3/8 and the true value 1/2. With a player switch the parent sees −3/8 and −1/2. An alternative worth −7/16 wins only under the true evaluation. Signed composition can overturn a lower bound. Even with positive signs the old policy π is an unsafe substitute for the slope. Starting from `(0,3/4)` and lowering the second score to 5/12, that policy gives 5/18 while the new raw value is 1/4.

The [contract](protocol.md) concerns local identities and counterexamples. Run `python3 -BS crates/bench/compare/compute/parallel/duality/test_law.py` from the repository root. The [rational tests](test_law.py) construct scores from known posterior policies and verify the identities without a floating point root solve.
