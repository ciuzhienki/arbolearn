# A tolerance for ordered corrections with sharp risk

The [symmetric contrast](../pairs.md) has a denominator involving both
labels. We can replace it with a different **ordered** kernel. The
replacement below preserves the best uniform risk constants, even
though its output at a particular request can differ. It enables a
[finite separation](linear.md) and a linear algorithm at fixed bounds.

Fix a positive prior p and feasible scores m and x, a student u and
teacher π as in the [gradient](gradient.md). Write `r_i=x_i/m_i` and
`L_i=π_i/u_i`. Use the **gradient** sign throughout. Take a table q fixed
before planning, computable on any paid pair, satisfying

```text
w_ij = (r_j−r_i)/(r_j+r_i),      λ = 1/64,
r_j q_ij − r_i q_ji = r_j − r_i,
|q_ij − w_ij| ≤ λ w_ij².
```

On each of K ≥ 2 independent lists use the [common uniforms](../features.md#the-joint-law-available-from-tickets)
to obtain a student index and a teacher index. For each ordered pair
of **different** lists take the student's index i on the first and
teacher's j on the second. Average `q_ij (e_i−e_j)` over these pairs.
This is unbiased for `u−π` with mean squared error at most
`4 KL(π ‖ u)/K`. For features in a Hilbert ball of radius R replacing
the basis vectors, the bound becomes `8 R² KL(π ‖ u)/K`. Both are
[sharp at every fixed floor](../fixed.md). Conditional expectations
on the [compressed records](gradient.md) preserve the guarantees. So
do [balanced weighted graphs](../graph.md) with both orientations.

### A budget for the change

Use two independent lists `(i,j), (k,l)` and put
`X=q_il(e_i−e_l)`, `X'=q_kj(e_k−e_j)`, with analogous definitions
for features. The ordered edge `(i,l)` has law `u ⊗ π`. Conditional
on its unordered endpoints, the first balance equation makes the
expected vector identical to that from w. Its change has zero
conditional mean. In particular `E q² = E w² + E(q−w)²`.
All variances below concern the symmetric average `(X+X')/2`.

For a label with `t=L_i` put `c_i=|1−t|/(1+t)`. Use

```text
D = Σ u_i (t−1)²/(1+t),    S = Σ u_i |t−1| c_i² = S₋ + S₊
```

where the subscripts split deficits and surpluses. The triangle
inequality for log ratios and subadditivity of tanh on nonnegative
arguments give `|w_il|≤c_i+c_l`. Thus

```text
E w⁴ ≤ 8 Σ (u_i+π_i)c_i⁴ ≤ 8 S.
E q² ≤ D − D²/4 + 8 λ² S.
```

The second line uses the [distance identity](../sharp.md#slack-in-the-distance-bound).
With `v=TV(π,u)`, `D≥2v²` and `D≥S`.
For `H(t)=t log t−t+1`, the [deficit bound](../sharp.md#closing-the-bound)
and a surplus bound give

```text
KL(π ‖ u) ≥ D − Σ_(t<1) d_i (1+t)c_i²/6 + S₊/3,    d_i=u_i(1−t).
```

Indeed for t>1, `H(t)−(t−1)²/(1+t)=t(log t−2c_i)≥2t c_i³/3`
by the series for atanh. This is at least `(t−1)c_i²/3`.

### Labels

Use the marks and (2) of the [two-list proof](../sharp.md#what-exchanging-the-two-roles-saves).
The geometric inequality there holds for arbitrary signed edge
weights, with zero diagonal. Apply it to q, then lower bound each
marked square by `(1−λ)² w²`. The rest of the marked calculation
uses w only, with the sign of its mean reversed. Subtract the squared
mean and use `D²/2 ≥ v² D`. The resulting bound is

```text
V ≤ 2D + 16 λ² S − Σ_(t<1) [d_i² + a d_i (c_i−u_i)₊²],
a = (1−λ)² 3/(4+2v) + v² ≥ (1−λ)² 3/4 − 9/256 ≥ 11/16.
```

For the penultimate step use `3/(4+2v)≥3/4−3v/8` and complete
the square. Divide the bracket by `d_i c_i²`, put `y=u_i/c_i` and
`b=1+t`. The result is at least `b y+(11/16)(1−y)₊²`. For
`b≥11/8` its minimum is `11/16≥b/3+1/48`. Otherwise the minimum is
`b−4b²/11≥b/2`. Hence the saving beyond the deficit bound is at
least `S₋/48`. This and `2 S₊/3` cover `16 λ² S`. We obtain
`V≤2 KL(π ‖ u)` without needing any specific within-list coupling.

### Features

Use unit features after centering, scaling and augmenting as in
[the feature proof](../features.md#variance-saved-by-exchanging-roles).
Its projection step applies unchanged to q with the stated coupling.
Let `δ=E X`, `F_i=E[X|i]−δ`,
`a_i²=E_π q_il² ‖φ_i+φ_l‖²`. On a deficit `E_π w_il≥c_i` by
concavity. Also

```text
E_π w_il² ≤ E_u [(L_l−t)²/(L_l+t)] = 2 E_π w_il + t − 1.
```

This uses `L_l/(L_l+t)≤1`. Thus `E_π q_il ≥ (1−2λ)c_i`. Write
`F_i+δ=2φ_i E_π q_il−E_π[q_il(φ_i+φ_l)]` and use Cauchy-Schwarz.
For v>0 the combined saving obeys

```text
u_i a_i² + d_i ‖F_i‖²/2 + (d_i/v) ‖δ‖²
 ≥ 4(1−2λ)² d_i c_i² / (3−t+v).
```

Sum this over deficits. In `4 E q²` the additional `D²` saving
is at least `2v² S₋`. After paying for the KL deficit, the remaining
coefficient of `d_i c_i²` is at least

```text
4(1−2λ)²/(3−t+v) + 2v² − (2/3)(1+t)
 ≥ [4(1−2λ)² − 8/3]/3 − 1/8 > 32 λ².
```

Use `1/(3−t+v)≥1/(3−t)−v/4`, `2v²−v≥−1/8` and
`(1+t)(3−t)≤4`. This and the surplus term cover `32 λ² S`.
At v=0 every edge vanishes directly. Thus the two-list feature
variance is at most `4 KL(π ‖ u)` in unit radius. Apply the
[variance identity](../graph.md#variance-identity) in both cases
and restore the radius.
