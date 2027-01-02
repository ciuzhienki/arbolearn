# A Student-Dependent Control for Policy Distillation

Take a finite menu with positive probabilities `p` and a fixed vector `s ≤ x_i ≤ 1` with `0 < s < 1`. Put `v = 1 − s`, `Z = Σ p_i x_i`, `π_i = p_i x_i/Z`. The student `r` is any positive probability vector fixed before independent tickets. A ticket draws `i ~ p` and independently ends its list with probability `s`. Only the union of distinct labels costs teacher queries. Use at least two lists. The last is for correction. All preceding lists form a pilot.

The following label has mean `π`, total mass one, negative mass at most `v` per sample, and vanishing noise at agreement. Its squared error in expectation obeys

```text
E ‖Y − π‖²₂ ≤ min(8, 440 Σ (√π_i − √r_i)²) ≤ 440 KL(π ‖ r).
```

The constant is conservative. It depends on neither menu size, prior floor, number of lists nor multiplier floor. The result is in real arithmetic. Query cost can still grow as the floor decreases. It does not assume a fixed maximum count of queried labels below menu size.

## Calibration

In each pilot list accept the first successful ticket. A terminal ticket succeeds. Others succeed independently with probability `(x_i − s)/v`. The accepted index `J` has law `π` since success at a ticket has mass `p_i x_i`. Set

```text
a_i = clip(r_i / (p_i x_i), 1, 1/s)
g²  = mean of a_J over pilot lists
m_i = clip(r_i / (p_i g²), s, 1).
```

A conditional average of each `a_J` given that list's discovery order works too. The [order calculation](integration/orders.md) uses only paid scores. Combine pilot estimates with fixed weights independent of their values. Use the same `m` throughout the correction. At agreement `g² = 1/Z` and `m = x` on every path. This step estimates the reciprocal normalizer. Taking the reciprocal of an average and averaging reciprocals differ for inaccurate students.

Write `L = Σ (√π_i − √r_i)²`. The projection defining `Z a_i` clips `r_i/π_i` to an interval containing one. By convexity of `(√t − 1)²`,

```text
E (g√Z − 1)² ≤ E (√(Z a_J) − 1)² ≤ L.
```

Define `F = Σ p_i (√x_i − √m_i)²/Z`. Projection towards the allowed range can only shrink each error. For `d = 1/(g√Z)` this gives

```text
F ≤ Σ (√π_i − d√r_i)² = (1 − d)² + d L.
```

When `d ≤ 11/9` this is at most `(11/9)² (g√Z − 1)² + (11/9)L`. Otherwise the first term in this bound alone exceeds `4/81`. Thus `E min(4/81,F) ≤ (220/81)L`. Jensen's inequality gives `L = 2(1 − Σ√(π_i r_i)) ≤ KL(π ‖ r)`.

### Correction

Start with all distinct pilot labels in `S` and a cap `C = 1`. Use the [predictable correction](../centering/oracle/proof.md#conditional-expectation) with a separate imputation per unseen label.

```text
B = Σ_S p_i       A = Σ_S p_i x_i      M = A + 1 − B
G = 1 − v B       q = G/M              η = (C − s)/v
c_i = s + η (m_i − s)
b = normalize(p_i times x_i on S or c_i elsewhere)
```

Skip continuing repeats. Return `b` on a terminal repeat or complete menu. At a new label `i`, let `I` indicate continuation, update the cap by subtracting `max(c_i − x_i, 0)` and add `i` to the set for the next step. Use the old prefix in

```text
w = q I (1 − x_i)/v
Y = b + q (x_i − c_i)(e_i − b) + w (Y_next − b).
```

Here `q ≤ 1` since `M − G = A − sB ≥ 0`. Each `c_i ∈ [s,C]`, so the new cap stays at least `s`. The coefficient of `b` is nonnegative by `q(x_i − s)/v ≤ 1 − w`. Only direct corrections can be negative, and their magnitudes when negative sum to at most the cap spent. Coefficients sum to one. The mean given the pilot is `π` by backward induction. After skipping repeats a discovery has mass `p_i/G` and the terminal repeat has mass `sB/G`. Multiply the conditional mean difference from `b` by `M`. Direct terms give `Z(π − b)` and continuation gives `(M − Z)(π − b)`.

### Error along a Path

Condition on the pilot. Let `δ = x − m`, `D = Σ p_i |δ_i|`, `U = Σ p_i δ_i²`, `R_t` be the product of earlier continuation coefficients, and `H = Σ R_t q_t |δ_i|` over discoveries on the last list. A final base without a discovery has `w = 0` and zero direct term.

Use `x − c = ηδ + (1 − C)(x − s)/v` and `b − π = Σ_{i outside S} p_i (x_i − c_i)(b − e_i)/Z`. Expand the error into the sum with weights `R_t` of

```text
(1 − w)(b − π) + q (x_i − c_i)(e_i − b).
```

The terms containing `ηδ` sum to at most `√2(D/Z + H)` in norm since the diameters of probability vectors are at most `√2` and `Σ R_t(1 − w_t) = 1`. The coefficient of `1 − C` at one step has form `a(b − u) + f(e_i − b)` for a probability vector `u` and `0 ≤ a,f ≤ 1 − w`. Indeed `(Z − s)/(v Z) ≤ 1` and `q(x_i − s)/v ≤ 1 − w`. Pair the common mass on `e_i − u`. The remaining mass is `|a − f|`, so the norm is at most `√2 max(a,f)`. Finally, the cap decreases by at most `|δ_i|`, and `w ≤ q`. Telescoping gives

```text
Σ R_t (1 − w_t)(1 − C_t) = Σ R_t w_t (C_t − C_{t+1}) ≤ H
‖Y − π‖₂ ≤ √2 (D/Z + 2H).
```

### Moments

After any prefix the direct charge `j = q |δ_i|` is zero on a terminal repeat. At an incomplete prefix `E j ≤ D/M`, `E j² ≤ U/M` and `E w = 1 − Z/M`. For the remaining sum `H = j + w H_next` use these bounds, `w² ≤ w` and induction from a complete menu.

```text
E H ≤ D/Z
E H² ≤ U/M + 2 D²/(M Z) + (1 − Z/M)(U/Z + 2 D²/Z²)
     = U/Z + 2 D²/Z²
E ‖Y − π‖²₂ ≤ 8 U/Z + 26 D²/Z².
```

Now `U/Z ≤ 4F` and Cauchy-Schwarz gives `D/Z ≤ (2 + √F)√F`. For `F ≤ 4/81` this gives `D²/Z² ≤ 5F`. For larger `F` the squared error is at most eight since the positive and negative masses of the difference are each at most two. This proves the conditional bound `162 min(4/81,F)`. Average over the pilot using `162 × 220/81 = 440`. Averaging multiple orientations with fixed weights preserves all claims by convexity.
