# Two Minimax Updates from Partial Scores

On a fixed finite menu let `p_i > 0`, `P = ∑ p_i`, and `u_i = p_i/P`. We know the integer multipliers `m_i` on the paid set `S`. Every multiplier lies in `[L,H]`, with positive integer endpoints. Allow every independent completion on the remaining labels. A completion defines the exact teacher `π_i = p_i m_i / ∑ p_j m_j`. The update chooses one distribution `q` before seeing those missing multipliers.

Write `D(x||y) = ∑ x_i log(x_i/y_i)` in natural units. We maximize the minimum gain over completions under either of two objectives.

```text
F(q,π) = D(π||u) − D(π||q) = ∑ π_i log(q_i/u_i)
R(q,π) = D(u||π) − D(q||π) = ∑ (q_i − u_i) log m_i − D(q||u).
```

The first measures a decrease in cross-entropy against the full teacher. The second measures the change in expected log multiplier with a penalty for departing from the prior. Use the continuous convention for zero terms in `D(q||u)`. Any zero in `q` gives infinite loss in the first objective.

For nonempty `S`, let `B = ∑_S p_i`, `A = ∑_S p_i m_i`, and `τ = B/P`. On this set write `u_S = p_i/B` and `π_S = p_i m_i/A` for the conditional distributions. Define

```text
a = A/B
log c = ∑_S (π_S)_i log m_i
d = D(π_S||u_S) = log(c/a)
e = D(u_S||π_S) = log a − ∑_S (u_S)_i log m_i.
```

Both means lie in `[L,H]` and `c ≥ a`. Let `q(t)` normalize the known weights and the imputed weights `p_i t` outside `S`. Write `W(t) = A + (P−B)t` for their total and `τ_t = A/W(t)` for the paid probability. Equivalently add `log(m_i/t)` to the prior logits only on paid labels, then normalize.

## Forward Divergence

**The unique solution is `q(c)`.** At any completion the known corrections sum to zero under the teacher because `∑_S p_i m_i log(m_i/c) = 0`. The common gain is

```text
G = log(Pc/W(c)) = −log(1 − τ + τ exp(−d)) = D(q(c)||u).
```

The last equality uses the same cancellation under `q(c)`. To certify optimality when `c` is fractional, let `θ = (c−L)/(H−L)` for `L < H`. Mix the legal all-low and all-high completions with respective probabilities `(1−θ)W(L)/W(c)` and `θ W(H)/W(c)`. Their mean teacher is exactly `q(c)`. For every proposed `q` the worst gain cannot exceed this average.

```text
min_π F(q,π) ≤ ∑ q(c)_i log(q_i/u_i) = G − D(q(c)||q).
```

The divergence vanishes only at the stated solution. In particular, no assumption of continuous hidden multipliers is needed.

## Reverse Divergence

**The unique solution is `q(a)`.** It keeps every unpaid probability and the paid mass `τ`. Its ratio to `u` on the paid set is `m_i/a`. Substitution gives the same gain at every completion.

```text
R(q(a),π) = τ log a − ∑_S u_i log m_i = τ e = D(u||q(a)).
```

For `L < H`, choose the all-high completion with probability `log(a/L)/log(H/L)` and the all-low one otherwise. The average unpaid log multiplier equals `log a`. The normalization of each teacher cancels in the difference of divergences. Averaging the log multipliers therefore gives

```text
min_π R(q,π) ≤ R(q,q(a)) = τ e − D(q||q(a)).
```

This proves uniqueness. Reusing the forward mixture here would average probabilities where the objective requires logarithms.

### A Model Score Guarantee

For fixed scores `Q` the change in expectation under `q(a)` is

```text
E_{q(a)} Q − E_u Q = τ Cov_{u_S}(m,Q)/a.
```

Twice the covariance is the mean of `(m_i−m_j)(Q_i−Q_j)` for two independent labels from `u_S`. Thus the expected score cannot decrease if a higher paid score always gives an equal or higher multiplier. This allows ties from rounding. This concerns those model scores only. It gives no guarantee about actual environment rewards.

The forward solution can lower the predicted score by shifting mass away from paid labels. Take `p = (1,1,6)`, pay for the first two labels, and set `Q = (4/5,1,0)` and `m = (16,32,1) = 2^(5Q)`. Expected scores under `u`, `q(c)`, and `q(a)` are respectively `0.225`, about `0.22356349`, and `7/30`.

## Comparing the Guarantees

For the forward objective the arithmetic update gains `d` times the teacher's paid probability. Its minimum is `τ_H d`. Grouping the divergence by paid membership gives the exact gap

```text
G − τ_H d = (τ_c − τ_H)d + D(q(c)||q(a)).
```

The last term is the divergence between binary distributions with paid probabilities `τ_c` and `τ`. Conversely, `q(c)` puts at least as much mass as `u` on every unpaid label. Its worst reverse case therefore sets each unpaid multiplier to `L`. Relative to the imputation `a`, this reduces the gain by the extra unpaid mass times `log(a/L)`. Hence

```text
τ e − min_π R(q(c),π) = D(q(c)||q(a)) + (τ − τ_c) log(a/L).
```

Both gaps are strictly positive when unpaid labels remain and the observed multipliers differ. The score example even gives negative reverse gain for `q(c)` because `log m` is proportional to `Q`. Neither solution needs a prior over unknown values.

### Rational Certificates

For integer counts, compute rational lower bounds even when two multipliers differ by one near the integer limit. Write `E` for expectation under `u_S`. Taylor expansion at `a` cancels the linear term. The second derivatives of `m log m` and `−log m` are `1/m` and `1/m²`. Use their smallest values between `a` and each `m` to obtain

```text
d ≥ d₀ = E[(m−a)²/(2a max(m,a))]
e ≥ e₀ = E[(m−a)²/(2 max(m,a)²)].
```

Set `t = τ (1 − 1/(1 + d₀ + d₀²/2))`. Since `exp(d) ≥ 1 + d₀ + d₀²/2`, the forward gain satisfies `G ≥ −log(1−t) ≥ 2t/(2−t)`. The last inequality follows by comparing derivatives from zero. The reverse gain is at least `τ e₀`.

## A Different Positive Student

Replace the starting distribution `u` in the divergence differences by any fixed positive student `r`. Keep the teacher's unnormalized weight intervals `[l_i,h_i]` fixed, using equal endpoints for paid labels. Put `w_i = clip(z r_i,[l_i,h_i])`, `W = ∑ w_i` and `q* = w/W`. The two objectives select different scales.

- For the forward objective solve `∑ w_i log(w_i/(z r_i)) = 0`. On slots with distinct bounds the logarithm is nonnegative at a lower bound, nonpositive at an upper bound, and zero inside. Fixed slots never change. Replacing `w` by any feasible weights in the outer sum can only increase it. Thus the worst gain is at least `log(z/W) = D(q*||r)`. Independently interpolate each weight between its endpoints, then multiply each corner probability by its total weight divided by `W`. The mean teacher is `q*`, certifying the same upper bound and uniqueness.
- For the reverse objective solve `W = z`. At any feasible weights `v`, the gain exceeds or equals `D(r||q*)` because `∑ (q*_i − r_i) log(v_i/w_i) ≥ 0` by the same endpoint signs. Independently interpolate the **log weights** between their endpoint logs so their means equal `log w_i`. The resulting average gain at any `q` is `D(r||q*) − D(q||q*)`, again proving uniqueness.

Subtract the right side from the left in both equations. Both differences are continuous and never increase. They change sign as `z` ranges from near zero to sufficiently large. Away from breakpoints, the first derivative with respect to `log z` is minus the total weight of clipped slots. The second equation's derivative with respect to `z` is minus their student mass. A flat interval of solutions gives the same `q* = r` throughout.

## Limits

With no replies, the prior solves both original problems because a constant completion is possible. Equal observed multipliers also give the prior, including a single paid label or `L = H`. Full observations give the teacher. If restrictions rule out the endpoint completions, optimality may change.

The update need not be unbiased over random paid sets. With equal counts and multipliers `(1,2)`, either singleton returns the prior and a full set returns `(1/3,2/3)`. Any positive chance of missing a label biases the average. A minimax policy cannot replace an exact posterior draw or an unbiased derivative by assumption.

Run `python3 -BS crates/bench/compare/compute/parallel/projection/theory/check.py` for [high-precision checks](check.py) on integer completions, boundary cases, and the score counterexample.
