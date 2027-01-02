# A Signed Label from Discovery Order

In the [ticket model](../../endpoints/discovery/README.md), only paid labels reveal their multipliers. Normalize the positive prior to `p`. Fix `n` multipliers `m_i ∈ [L,H]` with `0 < L < H`. Write `s = L/H`, `v = 1 − s`, and `x_i = m_i/H`. The target is `π_i = p_i x_i/Z` with `Z = ∑_i p_i x_i`.

Each independent ticket draws from `p` and stops its list independently with probability `s`. Concatenate `K ≥ 2` lists. The first `K − 1` form the pilot `P`. The complete discovery order `O` retains first appearances across all lists and discards boundaries.

The recursion gives `E[Y | P] = π`. Both scripts use positive integer priors and exact fractions to return the order probability and `Ŷ = E[Y | O]`. This projection preserves `E[Ŷ] = π` but can change the [mean given the pilot](#two-actions).

## A Predictable Imputation

At each nonempty discovery prefix `S`, keep known `x_i` and impute a common `c_S ∈ [s,1]` elsewhere. Choose it before seeing future tickets or list lengths. Multiply by the prior and normalize to obtain `b_S`. Write

```text
B = ∑_{i∈S} p_i           A = ∑_{i∈S} p_i x_i
G = 1 − vB                M = A + 1 − B
q = G/M                   W_S = A + (1 − B)c_S.
```

Here `W_S` normalizes the base and `0 < q ≤ 1` since `M − G = A − sB ≥ 0`. Return `π` for a complete menu. On the last list skip continuing repeats. A terminal repeat returns `b_S`. For a new label `i`, let `I` indicate continuation, `e_i` denote its unit vector, and `t_i = (1 − x_i)/v`. Return

```text
Y = λ b_S + α e_i + r Y_next
α = q (x_i − c_S)
r = q I t_i
λ = 1 − α − r.
```

Add `i` before continuing. The imputation may then change. Expanding `λ` gives

```text
λ = (A − sB)/M + q [(c_S − s) + s(x_i − s)/v + (1 − I)t_i] ≥ 0.
```

The coefficients sum to one and `r ∈ [0,1]`. Only `α` can be negative. Each output sums to one. Coordinate `i` receives at most one direct correction, attenuated by earlier continuations. Its lower bound is `−(1 − x_i)`, or `−max(0,c − x_i)` for constant `c`. Thus `c = s` gives nonnegative outputs.

## Conditional Expectation

Let `Y` denote the result starting at the current prefix. After skipping continuing repeats, each new `i` has probability `p_i/G` and a terminal repeat has probability `sB/G`. Given a discovery, `E[I] = v`. Induct from a complete menu, assuming mean `π` at every enlarged prefix. Then

```text
M (E[Y | current prefix] − b_S)
    = ∑_{i∉S} p_i (x_i − c_S)(e_i − b_S)
      + ∑_{i∉S} p_i (1 − x_i)(π − b_S)
    = Z(π − b_S) + (M − Z)(π − b_S)
    = M(π − b_S).
```

The first sum subtracts imputed weights from true weights. The second uses `∑_{i∉S} p_i (1 − x_i) = M − Z`. This proves the claim for every pilot. Separate predictable imputations also work if each direct correction uses its own label's imputation.

### Averaging over Histories

The [history calculation](signed.py) follows draws and stops, summing the geometric loop of continuing repeats. Given the order, pilot size, and final discovery's stop bit, evaluate the implemented rules from the right. All earlier discoveries after the pilot must continue. Average these histories given the order.

The [forward calculation](linear.py) counts stops. Index labels by discovery position. Write `B_r` for cumulative prior through position `r`, `G_r = 1 − vB_r`, and `t = v + sz`. For prefix length `h`, the coefficient of `z^(j−1)` in

```text
s t^(h−1) ∏_{r=1..h} p_r/(1 − B_r t)
```

is the probability of exactly this order in `j` lists. Each discovery contributes `p_r t` and its following repeats give `1/(1 − B_r t)`. The factor `s/t` forces the last stop.

Use `j = K − 1` for the pilot. Given pilot size `h < d` and its prefix, the probability of completing the specified order of length `d` is

```text
[s v^(d−h−1)/G_d] ∏_{r=h+1..d} p_r/G_(r−1).
```

For `h = d` the probability of no further discovery is `s B_d/G_d`. For `h < d` a continuing final discovery must likewise end without another discovery. Its conditional probability of continuing given the order and pilot size is `(v s B_d/G_d)/(s + v s B_d/G_d) = v B_d`.

At each `h` add the joint probability of this pilot size and order to incoming continuation mass. Apply the affine update once with `I = 1` until the final discovery, where `I` averages to `v B_d`. Release all remaining mass on the final base. With `ℓ_h` the mass released on base `h`, label `i` discovered at `r` receives

```text
p_i [∑_{h<r} ℓ_h c_h/W_h + x_i ∑_{h≥r} ℓ_h/W_h]
```

For unseen labels sum only the first term over all prefixes. Add direct corrections and divide by the order probability. Prefix and suffix sums take `O(n + Kd)` arithmetic operations for dense output with `d` paid labels. The unscaled generating function serves only for exact verification.

## Negative Mass

The convex function `N(y) = ∑_i max(0,−y_i)` measures negative mass. Base weights are nonnegative, so the negative correction magnitudes together bound `N(Y)`.

For the running minimum, each negative correction costs at most the decrease in that minimum. Hence `N(Y) ≤ min_pilot x − min_paid x ≤ v`. Let `f(t)` be the probability that one list's minimum exceeds `t`. Integrating the difference in tail probabilities and maximizing the integrand over `[0,1]` gives

```text
E N(Ŷ) ≤ E N(Y) ≤ ∫_s^1 f(t)^(K−1) (1 − f(t)) dt
                  ≤ v (K−1)^(K−1) / K^K.
```

The budget rule starts at `C_1 = 1`. At every prefix, even before the pilot ends, use

```text
c_h = min(mean(x_1..x_h), C_h)
C_(h+1) = C_h − max(0,c_h − x_(h+1)).
```

Since `C_(h+1) ≥ min(C_h,x_(h+1))`, the fill stays between prefix minimum and mean. Cap decreases cover all negative corrections. For pilot size `h`, `N(Y) ≤ C_h − s ≤ v`. The minimum rule's expectation bound need not transfer.

The integer budget uses multiplier units throughout the cap update. For `c="integer"`, let `J_h` be the remaining budget above `L`. Start at `J_1 = H − L` and process every prefix without resetting at the pilot boundary.

```text
f_h = min(J_h, floor(∑_{j≤h} (m_j − L) / h))
c_h = (L + f_h)/H
J_(h+1) = J_h − max(0, f_h − (m_(h+1) − L)).
```

The [history calculation](signed.py) instead caps the rounded mean of the full multipliers at `L + J_h`. The two calculations agree since `L` is an integer. The floor of a mean of integers still lies above or at their minimum. Also `J_(h+1) ≥ min(J_h,m_(h+1) − L)` since `f_h ≤ J_h`. Induction keeps every fill between the prefix minimum and mean. It depends only on the prefix, so the same conditional expectation proof applies.

Each negative correction has magnitude at most `(J_h − J_(h+1))/H`. Summing from any pilot size `h` gives `N(Y) ≤ J_h/H ≤ v`. Projection preserves the bound `v` by convexity. The integer rule can give a different label from the fractional budget rule. For instance, a prefix of multipliers `(1,4)` at bounds `[1,4]` imputes `2` instead of `5/2` before normalization.

The minimum and both budget rules give the following bounds before and after projection.

```text
−v ≤ Y_i ≤ 1 + v       ||Y||_1 ≤ 1 + 2v       ||Y||_2² ≤ (1 + v)² + v²
```

Positive mass equals `1 + N(Y)`. Convex averages over list transformations preserve these bounds. They are sharp for every fixed `K`. Give `K` labels prior `ε` each and a hidden label the rest. Condition on the light labels in order with `K − 1` high multipliers followed by one low multiplier. As `ε` tends to zero, the shortest word dominates, with one ticket per list. The final correction tends to `−v` and hidden mass to `1 + v`.

A separate cap rule recovers budget after attenuation. Keep the fractional fill and set `D_h = C_h − s`. For a new `i` with `t_i > 0` use

```text
D_(h+1) = min(v, (D_h/q − max(0,c_h − x_i))/t_i).
```

Otherwise set `D_(h+1) = v`. Since `c_h − x_i ≤ D_h` and `q ≤ 1`, the numerator is nonnegative. Backward induction bounds the remaining negative correction sum by `q [max(0,c_h − x_i) + t_i D_(h+1)] ≤ D_h`. This refinement has no empirical comparison here.

## Counterexamples

### Two Actions

Any fixed `c > s` can yield a negative coordinate. Take `p = (1 − ε,ε)` and `x = (1,s)`. One list misses label 1 with probability `a = (1 − ε)s/(s + vε)`. Order `(0,1)` has probability `1 − a^K − ε`. The joint probability with a pilot of size one is `a^(K−1)(1 − a)`. Their ratio tends to `1/(K − s)` as `ε` vanishes. On this branch `q` tends to `s` and the second coordinate tends to `−s(c − s)`. For a complete pilot it tends to zero. The projected coordinate thus tends to `−s(c − s)/(K − s)`.

Take prior weights `(7,1)`, multipliers `(2,1)`, `L = 1`, `H = 2`, `K = 2`, and constant `c = 1`. Then `a = 7/9` and order `(0,1)` has probability `175/648`. Given this order, the pilot contains only label 0 with probability `(7/9)(2/9)/(175/648) = 16/25`. Given such a pilot, the raw second coordinate averages `1/15` and equals `1/8` on a miss. Its mean on discovering label 1 is `(1/15 − (7/9)(1/8))/(2/9) = −11/80`. A complete pilot returns `π`. Hence

```text
Ŷ_1(0,1) = (16/25)(−11/80) + (9/25)(1/15) = −8/125
Ŷ(0,1) = (133/125, −8/125).
```

The prefix mean, minimum, and both budget rules also give `c = 1` at the first prefix here. Keep the **constant** `c = 1` for the next calculation. Given a pilot containing only label 0, the final order is `(0)` or `(0,1)`. Since `Ŷ_1(0) = 1/8`, conditioning again gives

```text
E[Ŷ_1 | pilot saw only 0] = (7/9)(1/8) + (2/9)(−8/125) = 83/1000 ≠ 1/15.
```

### An Unbounded Coordinate

The unprotected prefix mean admits no dimension-independent upper bound. For even `d > K`, give `d` labels prior `ε` each and a hidden label the rest. Condition on the light labels in order, half at `x = 1` followed by half at `x = s`.

For fixed `d`, repeats vanish in conditional probability as `ε` vanishes. Each adds a factor `ε` and the generating function is regular at zero after canceling `ε^d`. The `K − 1` early stops become uniform among the first `d − 1` gaps. Their maximum gives pilot length `h`. As `d` grows, the probability of `d/2 ≤ h ≤ 3d/4` tends to `(3/4)^(K−1) − (1/2)^(K−1)`.

Then at least `d/4` remaining discoveries have `x = s` with fill at least `s + v/2`. Earlier continuation factors tend to one. All bases concentrate on the heavy label, whose coordinate approaches at least `1 + vd/8`. Other histories contribute nonnegative heavy mass. This proves unbounded growth even for rare orders.

Every raw history satisfies `N(Y) ≤ vT` for last list length `T`. For `0 < θ < −log(v)/v`, Jensen's inequality and the geometric law give `E exp(θ N(Ŷ)) ≤ s exp(θv)/(1 − v exp(θv))` without clipping.

## A Finite Risk Separation

Use `n = 256` uniform actions, `K = 4`, `L = 6171993`, and `H = 45605201`. Require the correct mean everywhere in `[L,H]^n`. Evaluate squared risk `E ||Y − π||_2²` at any fixed vector in `[a,b]^n` with `[a,b] = [16445005,17116138]`. Only the analysis uses this narrower interval.

### Upper Bounds for Signed Labels

Let `Δ = (b − a)/H` and `u = (H − a)/(H − L)`. The running minimum, mean, and both budget rules keep the imputation in `[a/H,b/H]`. Expand each history as

```text
Y = ∑_j λ_j b_j + α.
```

Here `λ_j` weights base `b_j` and `α` collects direct corrections. Both incorporate earlier continuations. Since `r ≤ u`, successive direct magnitudes are bounded by `Δ u^j` from `j = 0`. Their coordinates are distinct, so

```text
||α||_2 ≤ Δ/sqrt(1 − u²) ≤ 3Δ/2
∑_j λ_j = 1 − ∑_i α_i ≤ R = 1 + Δ/(1 − u).
```

For the minimum rule the negative corrections telescope to at most `Δ`, so take `R = 1 + Δ`.

Write `1` for the vector of ones and `I` for the identity. The squared operator norm of `T = I − π 1ᵀ` is `n ||π||_2²`. For zero-sum `z_0`, `T(z_0 + t_0 1/sqrt(n)) = z_0 − t_0 sqrt(n)(π − 1/n)`. The triangle and Cauchy-Schwarz inequalities give the bound `1 + n ||π − 1/n||_2² = n ||π||_2²`. Equality holds for `t_0 = sqrt(n) ||π − 1/n||_2` with unit `z_0` opposite to `π − 1/n`, or any such unit vector of sum zero for uniform `π`.

With `μ` the mean multiplier, `m_i² ≤ (a + b)m_i − ab` implies

```text
n ||π||_2² ≤ ((a + b)μ − ab)/μ² ≤ (a + b)²/(4ab).
```

Let `w` have entries `p_i x_i` and let `w_j` be the corresponding imputed vector before normalization. Each difference `w_j − w` has norm at most `Δ/sqrt(n)` and `∑_i (w_j)_i ≥ a/H`. The identities `T w = 0` and `T Y = Y − π` give

```text
Y − π = T [α + ∑_j λ_j (w_j − w)/(∑_i (w_j)_i)].
```

Since `sqrt(n) = 16`, each history satisfies the bound

```text
||Y − π||_2² ≤ (a + b)² Δ²/(4ab) [3/2 + R H/(16a)]².
```

Convexity preserves the bound after projection or convex averaging for the same target. It is below `0.000613748` for the mean and both budget rules and below `0.000608479` for the minimum.

### A Lower Bound for Nonnegative Labels

One list misses a fixed label with probability `(n − 1)L/((n − 1)L + H)`. The expected number of distinct paid labels is therefore `nr ≈ 27.64116447`, where

```text
r = 1 − ((n − 1)L/((n − 1)L + H))^K.
```

Compare any nonnegative unbiased procedure with expected cost at most `nr` under the same [observation model](../../costfloor/lower.md). Define

```text
z = a/(a + (n − 1)b)       t = b/(b + (n − 1)a)
y = L/(L + (n − 1)a).
```

Each target coordinate lies in `[z,t]`. Changing multiplier `i` alone to `L` preserves histories missing `i`. Nonnegative outputs and the required alternative mean bound the contribution of misses by `y`. At query probability `q ∈ (0,1)` the variance between hits and misses is at least

```text
f(q) = max(0,(1 − q)z − y)²/(q(1 − q)).
```

Indeed the miss mean is at most `y/(1 − q)` against an overall mean of at least `z`. The positive branch `(z − y)²/q + y²/(1 − q) − z²` extends by zero at the zero-slope join to a decreasing convex function. Rate zero is impossible since `z > y`. Rate one gives bound zero. Jensen's inequality at average rate at most `r` with `(1 − r)z > y` gives total risk at least

```text
n ((1 − r)z − y)²/(r(1 − r)) > 0.0093814339.
```

The bounds compare expected query counts. Arithmetic cost, wall time, calibration, and learner performance remain separate questions.

### A Sharper Bound for a Constant Fill

Fix `c = 2^24/H`. After discovery `i` let `b'` have normalizer `W'`. Only one weight changes before normalization, so `b' − b_S = p_i(x_i − c)(e_i − b_S)/W'`. With `I` again indicating continuation,

```text
Y − b_S = q [(x_i − c)(1 + I t_i p_i/W')(e_i − b_S) + I t_i (Y_next − b')].
```

The direction coefficients after expansion are bounded in magnitude by `V u^j` with `V = max_i |x_i − c| (1 + u H/(na))`. Bound the maximum deviation by `max(b − 2^24,2^24 − a)/H`. Every base coordinate lies in `[z,t]`. The inner product of any two bases is in this interval too. Thus each direction has squared norm at most `1 − 2z + t`. For distinct labels the cross inner product lies in `[z − 2t,t − 2z]` and has absolute value at most `2t − z`. Summing the diagonal and cross terms gives

```text
||Y − b_initial||_2² ≤ V² [(1 − z − t)/(1 − u²) + (2t − z)/(1 − u)²].
```

Given the pilot, `b_initial` is fixed and `E[Y | P] = π`. The conditional variance cannot exceed the second moment about this base. Average over pilots before applying Jensen's inequality to the projection.

```text
E ||Ŷ − π||_2² ≤ E ||Y − π||_2² ≤ E ||Y − b_initial||_2² < 0.000126486.
```

This bounds overall mean squared error. It neither bounds every history about `π` nor assumes `E[Ŷ | P] = π`.

### Exact Checks

The [checks](check.py) compare both implementations over all orders of small test menus. They verify raw means by pilot prefix, norms before and after projection, protected caps, endpoints, integers near the limit, and finite risk certificates. They need no external files.
