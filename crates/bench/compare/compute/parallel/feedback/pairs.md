# A Two-List Correction

Keep the [same teacher and tickets](proof.md). The student is fixed before drawing the lists. Use any approximation `u ∝ p m` to the student with `s ≤ m_i ≤ 1`, also fixed in advance. The [sharp bound](sharp.md) is `4 KL(π ‖ r)/K` after role averaging and KL projection. We first derive the simpler dimension-free bound

```text
E ‖Y − π‖²₂ ≤ min(4, (9/2) KL(π ‖ r)) / K.
```

It uses only the scores already paid for by the exact sampler with `K ≥ 2`. There is no additional sample from the student. All statements in this note are in real arithmetic.

## Two Draws

Accept on one list with multipliers `m`, giving `i ∼ u`. Accept independently on a second with multipliers `x`, giving `j ∼ π`. Compute

```text
a(i,j) = (x_i m_j − x_j m_i)/(x_i m_j + x_j m_i)
Y      = u + a(i,j) (e_i − e_j).
```

Both multipliers in each product are available. Given the unordered pair, the conditional probability that the teacher drew `i` is `x_i m_j/(x_i m_j + x_j m_i)` for distinct labels. The correction is the conditional mean of `e_j − e_i` given that unordered pair, also valid at a tie. Thus the mean is exactly `π` for every feasible choice of `u`. Total mass is one. Negative mass per sample is at most `(1 − s²)/(1 + s²)`. At `u=π` every correction is zero. Treat the label as detached when computing `r − Y`.

For each ordered pair of distinct lists, take the conditional expectation separately over both [discovery orders](integration/orders.md). Each list can also use the average of its forward and reversed conditional probability vectors. Average the results for all ordered pairs. No conditioning step requires a score outside the paid union. Averaging and conditioning reduce the second moment by convexity. Pairing a list with itself would violate independence.

### Risk

Put `A_ij = u_i π_j`, `B_ij = π_i u_j` and `L_i=π_i/u_i`. Symmetrizing,

```text
E a² = (1/2) Σ (A − B)²/(A + B)
     = (1/2) E (L − L')²/(L + L'),
```

where L and L' independently pick a ratio under u. The function `d(x,y) = (x−y)²/(x+y)` is a squared distance. Indeed it equals the integral from zero to infinity of `2(x exp(−tx) − y exp(−ty))²`. Half the expected squared distance of independent draws is their variance in this representation. Centering at the image of one instead of the mean can only increase it. Consequently

```text
E a² ≤ E d(L,1) ≤ (9/8) E[L log L − L + 1] = (9/8) KL(π ‖ u).
```

For the scalar inequality, the ratio of `d(t,1)` to `t log t − t + 1` has limits one at zero and one, and zero at infinity. At any other interior extremum differentiation gives `(3t+1) log t = (t+3)(t−1)`. Substitution reduces the ratio to `(3t+1)/(t+1)² ≤ 9/8` since `(3t−1)² ≥ 0`.

The two-draw risk is `2 E a² − ‖π − u‖²₂`. To get the factor `1/K` at odd as well as even K, let h be the centered, integrated, role-averaged two-list error. Write `h(X,Y) = g(X)+g(Y)+b(X,Y)` with `g(X)=E[h|X]`. Conditional Jensen and convexity under role averaging give `V(h) ≤ 2 E a² − ‖π − u‖²₂`. The residual has zero conditional mean given either independent list. Therefore the terms are orthogonal, even for different pairs sharing one list. With `V(f)=E ‖f‖²` the mean over unordered pairs has risk

```text
4 V(g)/K + 2 V(b)/(K(K−1)) ≤ 2 V(h)/K ≤ 4 E a²/K.
```

The simple constant 9/8 leaves a small gap. The exact scalar supremum c is about 1.115912, giving `4c ≈ 4.46365` in place of 4.5. The stationary equation has one root in (0,1) with `t ≈ 0.223379` besides the removable point one. Indeed the second derivative of its left side minus its right side is `−(2t−1)(t−1)/t²`, its derivative vanishes at one, and the difference tends to negative infinity at zero. For a lower example on the **raw** two-draw estimator take `r=p=(ε,1−ε)`, `x=(t,1)`, `s≤t`. As ε decreases to zero, `E a²/ε → d(t,1)`, `KL(π ‖ r)/ε → t log t − t + 1` and `‖π−u‖²₂/ε → 0`. This rules out a uniform constant four via the raw two-draw moment alone. The [role-averaged analysis](sharp.md) recovers this missing factor.

### Choosing a Feasible Student

Set `h_i=r_i/p_i` and `m_i=clip(h_i/t,s,1)`. If the intervals `[h_i,h_i/s]` intersect, take the largest point of their intersection, giving `u=r`. Otherwise solve the continuous monotone equation

```text
s Σ p_i [log(ts/h_i)]₊ = Σ p_i [log(h_i/t)]₊
```

between `min h_i/s` and `max h_i`. This minimizes `KL(u ‖ r)` over feasible distributions. To see this put `ℓ_i=log(t m_i/h_i)`. Positive entries occur only on the lower face, negative entries only on the upper face. Hence `Σ p_i m_i ℓ_i = 0` and `Σ p_i x_i ℓ_i ≥ 0` for every feasible teacher. Normalizing and canceling a constant gives

```text
KL(π ‖ r) − KL(π ‖ u) − KL(u ‖ r) = Σ (π_i−u_i) ℓ_i ≥ 0.
```

This proves optimality and the risk bound. At agreement the student is feasible. A larger feasible t uses smaller multipliers for the student and can change the variance after conditioning. Normalizing `p m` consistently preserves unbiasedness for any deterministic feasible approximation. The stated risk inequality requires the projection or a separate divergence guarantee. Using just `u=p` also gives an unbiased label but loses the guarantee.

### A Lower Bound for the Same Tickets

Suppose one constant C bounds the risk by `C KL(π ‖ r)/K` for all positive real priors, floors, and students. Require unbiasedness on every teacher and access only to the union of these K independent lists. Then **C must be at least four**, matching the [sharp result](sharp.md) and within 12.5% of the simpler constant 4.5. The claim concerns the leading constant of a uniform inequality. It does not identify the optimal pointwise estimator or address samplers with another query law.

Take `p=r=(ε,1−ε)`. With `x=(s,s)` the label must be exactly p almost surely since the divergence is zero. With `x=(1,s)` the posterior first probability is `z=ε/(s+(1−s)ε)`. Unless a ticket discovers the first label, all observations are identical in the two worlds. Discovery has probability `P=1−(1−z)^K`. By Cauchy-Schwarz, the second moment of `Y−p` is at least `‖π−p‖²/P`, hence

```text
risk ≥ 2(z−ε)² (1/P − 1).
```

At fixed s and K, divide by `KL(π ‖ p)/K` and take ε down to zero. Since `KL(π ‖ p)=z log(1/s)−log(1+(1−s)ε/s)`, the limiting lower bound is `2(1−s)²/(log(1/s)−(1−s))`. This tends to four as s increases to one. A [different student](fixed.md) forces the same constant at every fixed floor. A fixed finite count format is not a continuum limit.

### Earlier Separation

Use the [same 256-action problem and nonnegative lower bound](../centering/oracle/proof.md#a-finite-risk-separation). Take `r=p`, so `u=p`. For any teacher multipliers `x_i ∈ [a,b]` (in any common units), let X and X' be independent draws of a multiplier under p. Then

```text
E a(i,j)² = E[(X − X')²/(X + X')] / (2 E X).
```

The integrand is convex in each argument separately. Replacing each independent variable by a draw on the endpoints with the same mean can only increase the bound. With mass q on b, the result is

```text
q(1−q)(b−a)² / ((a+b)((1−q)a + qb)) ≤ (√b − √a)²/(a+b).
```

The inequality follows by expanding `((1−q)√a − q√b)² ≥ 0`. With `K=4`, `a=16445005`, `b=17116138`, the risk is at most this last expression, below 0.000199967. The previous universal nonnegative floor above 0.0093814339 is more than 46.9 times this upper bound. Only the analysis uses the narrow box. Unbiasedness holds throughout the original wide box. These are bounds on label error, with no factor promised for training quality or speed.

### Shared Learning

In the [linear learner](learning.md), the feature difference has norm at most `2R`. Replacing `e_i − e_j` by `φ_i − φ_j` in the variance calculation bounds the conditional gradient variance by `9 R² KL(π ‖ r) / K`. This argument works for arbitrary coupling within each list. The [common-uniform construction](features.md) improves nine to eight for the integrated estimator and yields a sufficient constant step below `1/(2 R²)` at four lists. The realizability and fresh sampling assumptions are unchanged.
