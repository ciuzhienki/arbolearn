# Sharp Uniform Constant for the Paired Label

Under the [same assumptions](pairs.md), in real arithmetic and with the KL projection or another feasible proxy satisfying `KL(π ‖ u) ≤ KL(π ‖ r)`, the role-averaged pair estimator obeys

```text
E ‖Y − π‖²₂ ≤ (4/K) KL(π ‖ r).
```

This matches the [rare-label lower bound](pairs.md#a-lower-bound-for-the-same-tickets). It identifies the best constant for all positive real priors and floors, at each fixed K ≥ 2, with the prescribed paid union and universal unbiasedness. It is not a pointwise minimum-variance statement. This proof uses both roles. The raw, unsymmetrized two-draw estimator has a counterexample. The [fixed-floor construction](fixed.md) proves optimality even at each prescribed floor strictly between zero and one.

## Two Independent Lists

The proof works for **any** coupling on one list. Form two independent copies `A=(i,j)`, `B=(k,l)`, with first marginal u and second marginal π. Put

```text
L_i = π_i/u_i
w(i,j) = (L_i − L_j)/(L_i + L_j)
h(i,j) = w(i,j)(e_i − e_j)
X = h(i,l)      X' = h(k,j).
```

For the integrated [implementation](pairs.rs), each list can generate its two draws independently conditional on its recorded tickets. Choose either orientation with equal probability and sample from the corresponding [conditional distributions](integration/orders.md). Their marginals are u and π. Integrating the two crossed terms is conditioning on the two recorded lists. This only lowers squared error.

Each crossed term has mean `π−u`. The parallelogram identity gives the exact variance of their average,

```text
V = 2 E w(i,l)² − ‖π−u‖²₂ − E ‖X−X'‖²₂/4.                         (1)
```

The [pair decomposition](pairs.md#risk) then bounds K-list risk by `2V/K`. We prove `V ≤ 2 KL(π ‖ u)`. The [projection](pairs.md#choosing-a-feasible-student) supplies the final step.

### Slack in the Distance Bound

Write `d(t,1)=(t−1)²/(t+1)`, `D=Σ u_i d(L_i,1)`, and `v=TV(π,u)`. In the squared distance representation `f(t)(z)=√2 t exp(−zt)` for positive z, let `b=Σ u_i f(L_i)`. We have `‖f(t)‖²=t`. Thus

```text
D − E w(i,l)² = ‖b−f(1)‖² ≥ (D/2)².
```

Indeed `E w(i,l)²` is half the mean squared distance of two independent ratios sampled under u, and `D=2−2⟨b,f(1)⟩`. Also `D ≥ 2v²` by Cauchy-Schwarz. This saves at least `v²D` in the first term of (1).

### What Exchanging the Two Roles Saves

For each deficit index with `t=L_i<1`, put `d_i=u_i−π_i` and `c_i=(1−t)/(1+t)`. Mark an off-diagonal draw A starting at i with conditional probability

```text
d_i / Pr(first = i, second ≠ i).
```

The denominator is at least `d_i`. Mark no other draws. This is a proof device only. The event of a mark at i has probability `d_i`. Make these choices independently between lists, giving indicators M and N of total probability v each. With `κ(N)=3/(2+N)`,

```text
‖X−X'‖² ≥ 1{A ≠ B} [M κ(N) w(i,l)² + N κ(M) w(k,j)²].            (2)
```

To verify the inequality, when either list is marked and the pairs differ, two nonzero edge vectors can share at most one endpoint. Sharing both would require either identical pairs, or both lists diagonal. With absolute weights a and b, their squared difference is at least `2a²+2b²−2ab`. This dominates each of `3a²/2`, `3b²/2`, and `a²+b²`. A zero vector has weight zero, which also satisfies (2).

Condition on a marked A starting at i. The teacher draw l has law π independently. Concavity of `z/(t+z)` gives

```text
E_B w(i,l) = 2t Σ u_l L_l/(t+L_l) − 1 ≤ 2t/(t+1) − 1 = −c_i.
```

Deleting the duplicate event `B=A` can change this mean by at most `Pr(B=A) ≤ u_i`. Weighted Cauchy-Schwarz with `E[1/κ(N)]=(2+v)/3` now gives

```text
E_B[1{A ≠ B} κ(N) w(i,l)²] ≥ 3 (c_i−u_i)₊²/(2+v).
```

Apply this to both terms in (2). The resulting saving in (1) is at least `3 Σ d_i (c_i−u_i)₊² / (4+2v)`.

### Closing the Bound

Use `D ≥ Σ d_i c_i ≥ Σ d_i(c_i−u_i)₊²`, summing only over deficit indices. Since `3/(4+2v)+v² ≥ 3/4−3v/8+v² ≥ 2/3`, combining both savings in (1) with the squared mean yields

```text
V ≤ 2D − Σ [d_i² + (2/3) d_i (c_i−u_i)₊²].
```

Each bracket is at least `d_i (1+t)c_i²/3`. Divide by `d_i c_i²`, set `z=u_i/c_i` and use `(1+t) z + (2/3)(1−z)₊² ≥ (1+t)/3` for z ≥ 0.

Finally let `H(t)=t log t−t+1`. For `t≥1`, `H(t)≥d(t,1)` by comparing second derivatives `1/t ≥ 8/(1+t)³` and matching value and slope at one. For `t<1` put `δ=1−t`. Then

```text
H(t) = Σ_{k≥2} δ^k/[k(k−1)] ≥ δ²/2 + δ³/[3(2−δ)]
     = d(t,1) − δ³/[6(1+t)].
```

The coefficient comparison follows from `k(k−1) ≤ 3·2^(k−2)` for k ≥ 3. Thus the possible excess `2u_i[d(t,1)−H(t)]` is at most `d_i (1+t)c_i²/3`, paid for by the bracket above. This proves `V ≤ 2 Σ u_i H(L_i) = 2 KL(π ‖ u)`.

The argument uses the orthogonal coordinate vectors of a label. The [sharp feature bound](features.md) uses the actual ticket coupling. An unrestricted coupling can violate that result. The feature operator itself can have norm growing with the number of labels.
