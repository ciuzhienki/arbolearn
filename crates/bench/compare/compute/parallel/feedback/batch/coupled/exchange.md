# Forget Which Role Arrived First

The [local result](tangent.md) assumes that the two unnormalized score vectors coincide at the limit. In practice the student and teacher often agree only **after** normalization. The following estimator attains the same local optimum at every such point, with no normalizing constants. The finite-contrast comparison is to the crossed statistic from the actual accepted pairs.

## Conditional Roles

Use the same K [coupled lists](joint.md). Write I for the student label and J for the teacher label in one list. Discard the role assignment and all other information on that list except the unordered pair of labels and their scores. If the labels coincide, both roles have the same label. Otherwise order the labels as i,j and let P be the probability that I=i. Define

```text
A = (m_i−x_i)₊ x_j + (x_j−m_j)₊ m_i
B = (m_j−x_j)₊ x_i + (x_i−m_i)₊ m_j
P = A/(A+B).
```

Exclude a zero denominator, an impossible pair. This formula is specific to the **ratio**. Indeed, with M=Σ p m, X=Σ p x and C=Σ p max(m,x), the unconditioned probability of (i,j) for i≠j is

```text
(p_i p_j/C) [(m_i−x_i)₊ x_j/X + (x_j−m_j)₊ m_i/M].
```

The first acceptance by just one role leaves an independent tail for the other. If both orientations have positive probability, exactly one denominator occurs across both orientations since both labels favor the same role. Otherwise one orientation is forced, including the case of a tie at one label. Hence P needs only four scores. The prior cancels. Different lists retain independent orientations given these pairs. This calculation **would change** if one conditioned further on the full query record.

### Two Updates

Let a list a have two ordered slots, arbitrarily numbering equal labels. Let `s_at` be twice the conditional probability that slot t is the student minus one. The two entries are opposites. Give a repeated label two zeros by randomizing its slot. For each list choose an independent uniform slot t. Write its label as `Y_a` and its signed probability as `h_a`. Average

```text
(1 − h_a h_b) X(Y_a,Y_b)
```

over **unordered** pairs a<b, using the [symmetric contrast](endpoints.md). This is the short version. It uses K selected labels before compression. The integrated version averages all four slot pairs with weight 1/4 within every edge. It touches at most 2K labels. Both fit after the same forward queries and take quadratic arithmetic in K.

For selected slots t,v on lists a,b the sum of the probabilities of the two role assignments in the crossed edge is `[(1+h_a)(1−h_b)+(1−h_a)(1+h_b)]/4`. Dividing this by two gives `(1−h_a h_b)/4`. Thus the integrated version is the exact conditional mean of the raw complete crossed statistic, and of the short version. Both are unbiased. Compress to b=⌊K/2⌋+1 entries shared across signs using the [optimal threshold](slots.md). By convexity of the minimum second moment Φ_b, the integrated version never has higher squared coordinate error than either other statistic with the same compression. The comparison holds at finite contrast. The conditional mean on the [usual record](../gradient.md) uses a different conditioning set. Neither set is assumed to contain the other.

### Agreement after Normalization

Fix a finite positive prior, a fixed real floor s in (0,1), m, and positive c. Let `x_i(ε) = c m_i (1+ε f_i)` be feasible as ε decreases to zero. Set `u ∝ p m`, `π ∝ p x` and `σ²=Var_u f`. At ε=0 both roles have law u. For c≠1 and distinct labels, P tends to 1/2 by substitution. For c=1, unequal labels have probability tending to zero and repeated labels have h=0. All edge factors are bounded by two.

The Y's are independent with law `(u+π)/2`, tending to u. Every edge contrast divided by ε tends to `(f_j−f_i)(e_i−e_j)/2`. Consequently the short version divided by ε converges in distribution to exactly the empirical centered statistic of the [equal-score case](tangent.md). The divided contrasts are uniformly bounded on this finite menu, Φ_b is continuous and homogeneous of degree two, and the mean gradient has the same derivative as at c=1. Apply the local second moment bound to obtain, for either compressed estimator G,

```text
limsup E‖G−(u−π)‖² / ε² ≤ 2 σ²/K.
```

Since `KL(π ‖ u) = ε² σ²/2 + o(ε²)`, this is the 4/K constant wherever the direction is nonconstant. A constant direction gives zero exactly. The [necessary cap](bounds/support.md) still applies uniformly over this family. No claim about a common neighborhood, the unmodified crossed estimate for c≠1 or a sharp global finite-contrast bound at this cap follows. For K=2 the [two-list certificate](certificate.md) and the comparison with the raw estimate already imply the global bound for the integrated version.
