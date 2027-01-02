# A Sharp Bound for Feature Gradients

Take the [paired label](pairs.md) with K ≥ 2 independent lists, both roles on each pair, and the KL projection. Let the vectors `φ_i` lie in a real Hilbert ball of radius R. They can depend on the full context and the current student. Fix them before acquiring the lists. In real arithmetic the following bound holds both after [order integration](integration/orders.md) and for the specific coupled draws below.

```text
E ‖Σ_i φ_i (Y_i − π_i)‖² ≤ (8 R²/K) KL(π ‖ r).
```

The constant eight is optimal uniformly over priors, floors and students under the same information and unbiasedness conditions as the [label lower bound](pairs.md#a-lower-bound-for-the-same-tickets). Simply take two scalar features R and −R in that example. The squared separation of the two answers is now `4 R² (z−ε)²`. The lower bound does not require the estimator to return a whole label. [Optimality at each fixed floor](fixed.md) uses the same two features.

The [Rust code](pairs.rs) implements this estimator as `Pairs::Average`. Its 64-step bisection and floating-point operations approximate the real quantities. Neither the first ordered pair alone nor a fixed prior proxy has this guarantee for arbitrary students.

For the [linear learner](learning.md) this gives `E ‖G‖² ≤ (2 + 8/K) R² f(θ)`. The sufficient constant-step range becomes `0 < η < 1/(2 R²)` at four lists. The claim of sharpness concerns the variance term alone.

## Why the Coupling Matters

With two lists define `h(i,l) = w(i,l)(φ_i−φ_l)` and `X=h(i,l), X'=h(k,j)` as in the [label proof](sharp.md). Arbitrary couplings of `(i,j)` can violate the proposed bound. Take `φ=(−1,1,1)`, `ε=1/10000` and put the following joint probabilities on each independent list.

| Pair | (0,0) | (2,0) | (1,1) | (1,2) |
| --- | ---: | ---: | ---: | ---: |
| Probability | 1−11ε | 2ε | 36ε/5 | 9ε/5 |

With u and π given by the two marginals, direct enumeration gives `Var((X+X')/2) > 4.0104 KL(π ‖ u)`. Extra labels with identical features can defeat the distinct-edge argument for orthogonal labels. Two labels cannot do this, since the linear map on their zero-sum subspace has norm at most √2 for unit features.

### The Joint Law Available from Tickets

On a list draw a common uniform per ticket to decide both acceptances. A uniform below s terminates the list and accepts both roles if still needed. The first acceptance at threshold `m_i` gives the proxy draw i, and the first at threshold `x_j` gives the teacher draw j. Use the same orientation on that list for both. Let `A=Σ p_i m_i`, `B=Σ p_i x_i` and `C=Σ p_i max(m_i,x_i)`. On the first acceptance by either role, the other is either done or has an independent fresh tail. Hence

```text
ρ_i = p_i min(m_i,x_i)/C ≤ min(u_i,π_i)
J_ij = 1{i=j} ρ_i + p_i (m_i−x_i)₊ π_j/C + u_i p_j (x_j−m_j)₊/C.
```

For [integrated pairs](pairs.rs) one can generate this coupling as follows. On each stored list independently choose an orientation, retain only its first discovery order and regenerate the hidden tickets conditional on that order. Include uniforms consistent with the stop decisions. Each oriented list has the original marginal law by exchangeability given length. The crossed products use different lists, so their conditional expectations given the stored lists are exactly the products of the two averaged probability vectors in the implementation. Jensen's inequality transfers the bound. This construction is only for the proof.

### Variance Saved by Exchanging Roles

At R = 0 the error vanishes. Otherwise subtract the center of the enclosing ball and divide by R. Total error mass is zero, so translation has no effect. Augment each feature with an extra coordinate to give it unit norm. Projection back can only lower variance. Write `δ=E X`, `f_i=E_π h(i,l)`, `g_j=E_u h(k,j)`, `F_i=f_i−δ` and `G_j=g_j−δ`. With independent lists `(i,j)` and `(k,l)`, the two centered single-list projections of `X−X'` are `F_i−G_j` and `G_l−F_k`. They are orthogonal in mean square. The last two terms of J contribute zero to the cross term since F and G are centered under u and π. Thus

```text
E ‖X−X'‖² / 4 ≥ E_J ‖F_i−G_j‖² / 2
 = [Σ (u_i−ρ_i) ‖F_i‖² + Σ (π_i−ρ_i) ‖G_i‖² + Σ ρ_i ‖F_i−G_i‖²]/2
 ≥ Σ_{L_i<1} d_i ‖F_i‖² / 2.
```

Here `L_i=π_i/u_i`, `d_i=u_i−π_i` on deficits, and `v=Σ_{L_i<1} d_i`. At agreement the result is immediate. Otherwise v is positive.

### Closing the Gap

Write `a_i²=E_π w(i,l)² ‖φ_i+φ_l‖²`. By the parallelogram identity `E ‖X‖² = 4 E w² − Σ u_i a_i²`. On a deficit with `t=L_i` and `c_i=(1−t)/(1+t)`, the [concavity argument](sharp.md#what-exchanging-the-two-roles-saves) gives `E_π w ≤ −c_i`. Since `f_i=2 φ_i E_π w − E_π[w(φ_i+φ_l)]`, it follows that `2c_i ≤ ‖F_i‖ + ‖δ‖ + a_i`. Cauchy-Schwarz gives

```text
u_i a_i² + d_i ‖F_i‖²/2 + (d_i/v) ‖δ‖²
 ≥ 4 d_i c_i² / (1−t + 2 + v)
 ≥ (2/3) d_i (1+t) c_i²,
```

because `(1+t)(3−t+v) ≤ 6` for `0<t<1` and `v≤1`. Sum this over deficits. With `D=Σ u_i (L_i−1)²/(L_i+1)` the [distance inequality](sharp.md#slack-in-the-distance-bound) gives `E w² ≤ D`. Hence

```text
Var((X+X')/2) = E ‖X‖² − ‖δ‖² − E ‖X−X'‖²/4
 ≤ 4 D − (2/3) Σ_{L_i<1} d_i (1+L_i) c_i²
 ≤ 4 KL(π ‖ u).
```

The last step uses twice the [scalar inequality](sharp.md#closing-the-bound). Averaging the symmetric two-list kernel over distinct pairs multiplies the variance bound by `2/K` via the [orthogonal decomposition](pairs.md#risk). Restore the factor R² and use [KL projection](pairs.md#choosing-a-feasible-student) to finish.
