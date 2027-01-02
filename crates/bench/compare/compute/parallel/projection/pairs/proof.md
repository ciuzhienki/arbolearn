# Two Couplings with Upward Moves

Let positive integer counts `p_i` give the prior `u_i = p_i/P`, where `P = ∑ p_i`. Fix the menu and its integer multipliers `L ≤ m_i ≤ H`, with `0 < L < H`. The mean multiplier `M = ∑ u_i m_i` gives the posterior `π_i = u_i m_i/M`. The first construction samples this posterior. The second samples a [projection](../theory/proof.md) given a paid set.

## Cancel Opposite Moves

Each ticket independently draws a prior label and a uniform integer in `[0,H)`. The list ends at the first integer below `L`. Let `I` be the first label and `J` the first label whose integer is below its multiplier. Such a success occurs by the terminal ticket. This is equivalent to stopping with probability `L/H` and accepting a continuing ticket at label `i` with probability `(m_i−L)/(H−L)`.

Summing over any number of failures gives `Pr(J=j) = (u_j m_j/H)/(M/H) = π_j`. If the first ticket fails, the remaining list starts afresh. For distinct labels `i,j` define

```text
a = (H−m_i)m_j,  b = (H−m_j)m_i,  k = u_i u_j/(H M).
Pr(I=i,J=j) = u_i (1−m_i/H) π_j = k a
Pr(I=j,J=i) = k b.
```

When the observed order is `(i,j)` with `a > b`, switch from `i` to `j` with probability `(a−b)/a`. An independent integer in `[0,a)` below `a−b` implements this choice. Otherwise stay at `i`, including equal labels. Call the result `T`. Only the two paid multipliers enter this extra step.

The new flows on that pair are `k max(a−b,0)` and `k max(b−a,0)`. Their difference stays `k(a−b)`. Summing net inflows at each label gives the same marginal `π` for `T` as for `J`. Since `a−b = H(m_j−m_i)`, every change strictly increases the multiplier. For a multiplier that never decreases as a model score rises, each change also increases that score. Neither a real reward guarantee nor an improvement over the raw winner on every draw follows.

The joint law matters. With equal counts, `m = (1,2)` and `H = 3`, substituting independent prior and posterior draws makes the probability of finishing high equal to `1/2 + (1/2)(2/3)(3/4) = 3/4` instead of `2/3`. Keeping the marginals alone fails. The cancellation also need not minimize all switching. With uniform counts and `m = (1,2,3)`, it switches with probability `2/9`. Moving mass `1/6` directly from the lowest to the highest label also produces the posterior.

## Estimate the Gain

Fix any vector `V_i` at each label. For the observed order write `D = V_J − V_I` and use `i = I`, `j = J` in the formulas above. Consider four estimators.

```text
X = D
Y = V_T − V_I
Z = E[Y | I,J] = max(a−b,0) D/a
U = E[X | {I,J}] = E[Z | {I,J}] = (a−b) D/(a+b).
```

Use zero for repeated labels or a zero denominator. Given the unordered pair, the two orders have probabilities proportional to `a,b`. Reversing the order flips both the sign of `D` and that of `a−b`. The conditional averages therefore agree. This argument integrates the list randomness, including its paid set. Further conditioning on list details can change these probabilities.

All four means are `∑ (π_i−u_i) V_i`. Choices include a scalar score, an action indicator vector, or fixed gradients such as `V_i = ∇ log u_i` at one parameter value. The latter estimates a difference of expected gradients with the teacher held fixed.

For a fixed unordered pair write `w = max(a,b)`, `l = min(a,b)`, `d = w−l`, and `v = V_j−V_i` in either orientation. The contributions to the four second moments, in order, are `k v vᵀ` times

```text
w+l   ≥   d   ≥   d²/w   ≥   d²/(w+l).
```

Indeed, only the order of weight `w` can switch, with probability `d/w`. Averaging that indicator before squaring gives the third term. Averaging over both orders first gives the fourth. With the same zero convention these inequalities include impossible pairs. Summing and subtracting the common outer product of the mean proves

```text
Cov(X) ⪰ Cov(Y) ⪰ Cov(Z) ⪰ Cov(U).
```

Every inequality is strict along a direction if some pair has `w > l > 0` and a nonzero difference in that direction. A pair with `l = 0` gives no reduction. The order applies to differences from the coupled starting value. The marginal variances of `V_T` and `V_J` coincide.

## Sample the Reverse Projection

Fix a paid set `S` and its replies. Draw a **fresh** label `I` from the prior. Keep any unpaid start. For a paid start `i`, let `B = ∑_S p_i` and `A = ∑_S p_i m_i`. For each such set and start, draw a uniform integer in `[0,A)`. Partition this range into blocks of lengths `p_j m_j` for paid labels `j`. Switch to the selected block's label only if its rank within that block, counting from zero, is at least `p_j m_i`.

The chance of switching from `i` to `j` is `p_j max(m_j−m_i,0)/A`. When all labels are paid this equals the conditional transition probability `k max(a−b,0)/u_i` from the first construction. For any paid `j`, sum the net flows over paid starts to get

```text
Pr(T=j | S) = p_j/P + ∑_{i in S} p_i p_j (m_j−m_i)/(P A)
            = (B/P) p_j m_j/A.
```

Thus the paid mass stays fixed and the distribution within it is the exact restricted posterior. Unpaid probabilities stay unchanged. The empty set gives the prior. Averaging these projections over random sets need not give the full posterior.

The start must have the prior law conditional on the paid information for this proof. For example, take `p = (1,2)`, `m = (1,2)`, `L = 1`, `H = 3`, and take `S` from the entire ticket list. The probability of seeing only label `i` is `u_i (L/H)/(1−u_i(1−L/H))`, giving `1/7` and `2/5`. Both labels appear with probability `16/35`. Given both, the first ticket starts low with probability `(1/3−1/7)/(16/35) = 5/12`. Reusing it gives high probability `1−(5/12)(1−2/5) = 3/4` instead of `4/5`. Even after averaging over sets, reuse gives `26/35` instead of `382/525`.

Run `python3 -BS crates/bench/compare/compute/parallel/projection/pairs/check.py` for [exact checks](check.py). They sum raw paths by removing loops that keep both the paid set and the winner unchanged. They also enumerate block ranks and verify the two counterexamples with incorrect joint laws.
