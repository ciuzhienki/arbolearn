# Sharp Local Backward Budget

Fix K ≥ 2, a finite positive prior p, scores m in [s,1] with 0 < s < 1 and teacher scores `x_i=m_i(1+ε f_i)`. Here scores are real, all acceptance tests use continuous uniforms and a tie has probability zero. The direction must be feasible as ε approaches zero from above. Let `u ∝ p m`, `π ∝ p x`, `μ=u−π`, `d=f−E_u f`, `σ²=E_u d²`, `a=Σ u_i²` and `c=Σ u_i² d_i²`. Take

```text
b = ⌊K/2⌋ + 1.
```

Use the [joint rejection law](joint.md), average **all** distinct ordered cross-list gradients and compress the resulting vector using b places shared by both signs. For the compressor apply the [threshold rule](endpoints.md#lower-error-with-the-same-signed-support-budget) to absolute values and restore the signs. This is unbiased at every feasible ε. The total can fluctuate. Its local error satisfies

```text
lim E ‖G−μ‖² / ε² ≤ 2σ²/K.
```

For nonconstant directions the KL is `ε²σ²/2 + o(ε²)`. Thus b slots achieve the 4/K constant to first order. [Fewer slots cannot](bounds/support.md). This is a coordinate result. It also holds after replacing the full cross-list average by its [conditional mean](../gradient.md) on the compressed posterior record. Both score functions remain fixed before planning.

## Passing to the Derivative

Write Φ_b(z) for the minimum second moment of an unbiased b-sparse compression of z. This is the squared moment given by the threshold rule, since each coordinate with inclusion probability q costs at least `z_i²/q`. It is convex by random mixing, homogeneous of degree two and continuous since finite on the whole space. For example a single entry proportional to absolute magnitude has second moment `‖z‖₁²`. Conditioning before applying Φ_b can only help.

Couple all scores by the original tickets and uniforms. Almost surely both roles on each list eventually accept the same label, since their scores converge and each list is finite. Those labels `I₁,…,I_K` at agreement are iid u. For sufficiently small positive ε every contrast divided by ε is bounded by a constant depending on f alone, uniformly in the tickets. Dominated convergence therefore reduces the second moment to Φ_b of the derivative Y of the full cross-list average. For the analogous list-conditional calculation use convexity, or apply conditional dominated convergence.

Let `F_j=d_(I_j)` and write F̄ for their mean. The derivative for an unordered pair j,l is `(F_l−F_j)(e_(I_j)−e_(I_l))/2`. Hence

```text
y_j = (F̄−F_j)/(K−1),    Y = Σ y_j e_(I_j),    E Y = −u⊙d.
```

With `T=Σ y_j²` and `C=Σ n_i(n_i−1)` counting ordered collisions of the multiplicities `n_i`, the [deterministic inequality](slots.md) gives

```text
Φ_b(Y) − ‖Y‖² ≤ [(K−2)/K − C/(K(K−1))] T.
```

### Averaging Collisions

Expand `T = Σ_(j<l)(F_j−F_l)²/[K(K−1)²]`. Thus `E T=σ²/(K−1)`. For a fixed pair of positions, a collision of the pair itself has zero contribution. There are (K−2)(K−3) disjoint ordered comparisons, each independent of its squared difference. The 4(K−2) comparisons meeting exactly one endpoint give `E[u_(I₁)(F₁−F₂)²] = aσ²+c` each. It follows that

```text
E [C T] = (K−2) [(K−1) a σ² + 2c] / (K−1).
```

The pair kernel has second moment σ², squared mean c and centered one-variable projection variance `[(1+a)σ²−3c]/4` as in the [single-list calculation](../single/constant/flat.md#centering). Distinct pairs sharing one endpoint have covariance equal to this projection variance. Disjoint pairs have zero covariance. Counting their contributions gives

```text
Var(Y) = {2(σ²−c) + (K−2)[(1+a)σ²−3c]} / [K(K−1)].
```

Add the expected compression cost above. The terms in a cancel. The remaining σ² coefficient is 2/K and the coefficient on c is `−[3K−4+2(K−2)/(K−1)]/[K(K−1)]`. The limit is strict for each fixed nonconstant case. There is no common finite neighborhood asserted across menus. This proves the local result, including K=2. The earlier [rare-label construction](../../fixed.md) is itself local, so the constant cannot decrease uniformly even at this order.
