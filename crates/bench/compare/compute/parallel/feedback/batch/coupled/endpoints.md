# A Signed Pair per Two Lists

Fix both score functions before planning. For the student `u ∝ p m` and teacher `π ∝ p x`, the desired log-score gradient is `μ=u−π`. This result uses the [same information](../gradient.md) as the earlier sparse gradient. Each list gives a student and teacher slot via the [shared acceptance rule](joint.md). Lists are independent without conditioning on the request.

## Compress a Pair

For two lists (i,j) and (k,l), use the edges (i,l) and (k,j). The ordered contribution of edge (a,b) is

```text
d_ab = (m_a x_b − x_a m_b)/(m_a x_b + x_a m_b)
X_ab = d_ab (e_a−e_b).
```

Put `W=|d|`. The original estimate is the average of the two X. Instead pick one edge with probability proportional to its W. Return `sign(d) (e_a−e_b) (W_il+W_kj)/2`. Return zero when both vanish. This preserves the original average in conditional expectation. In particular it is unbiased for μ, since every cross-list edge has law u×π and conditioning on the unordered endpoints gives the contrast d. The estimate is identically zero at agreement, even if the two score functions differ by a common factor.

The squared Euclidean norm of this vector is twice the squared mass. For features in a Hilbert ball of radius R, the squared norm of the feature update is at most four times R² times the squared mass. Translation of the ball is harmless. The [mass inequality](certificate.md) bounds the expectation of the squared mass by `KL(π ‖ u)`.

Match K independent lists in advance for even K. Average the K/2 independent estimates G. With g denoting this average, Φ the linear map sending each basis vector to its feature and D the divergence above, we obtain

```text
E ‖g−μ‖²   ≤ (4D − 2‖μ‖²)/K
E ‖Φ(g−μ)‖² ≤ (8R²D − 2‖Φμ‖²)/K.
```

At most K coordinates need a backward pass. This costs **no additional forward queries**. The constants on D are sharp as uniform upper bounds on variance, by the [lower bound](../../fixed.md) for the same tickets. That lower bound allows dense outputs. It does not establish that K is the smallest possible support.

For odd K use the [balanced triangle and matching](../../graph.md) with independent compression on each edge. This uses at most K+3 coordinates. To see that the same variance bounds hold, condition on the list pairs before drawing the edge randomness. The extra noise is centered and uncorrelated across edges and with every term in the original statistic. It adds to the second-order variance component in the graph calculation. With uniform degree 2/K the sum of squared edge weights is at most 2/K, which gives the same bound. Dropping a fixed list instead gives K−1 slots and replaces K by K−1 in the bounds.

### Lower Error with the Same Signed Support Budget

For even K let z be the [complete conditional gradient](../gradient.md). It is also the conditional expectation of the compressed estimate after a uniform random matching. Every ordered pair then has the same coefficient. Retaining the terminal histogram and discovery blocks is enough. The following second estimator minimizes conditional squared coordinate error with at most K/2 positive and K/2 negative outputs.

Process the two signs separately. For positive magnitudes b with budget h=K/2, keep all entries if there are at most h. Otherwise choose λ so that `Σ min(1,b_i/λ)=h`. Keep entries ≥ λ. Among the remaining entries select exactly the remaining number of slots, with inclusion probabilities `b_i/λ`, giving each selected slot weight λ. One uniform offset in [0,1) and integer shifts across consecutive probability intervals suffice. The sum of probabilities is an integer and each interval has length below one. Thus each sign's total is deterministic and the update sums to zero. This applies [preservative sparsification](related.md) twice.

For any conditional competitor Y of mean z, let `q_i=Pr(Y_i>0)` on the positive indices of z. Cauchy gives `E[Y_i²] ≥ z_i²/q_i` since the mean positive part is at least `z_i`. Also `Σ q_i ≤ h`. The sum of these lower bounds is minimized at `q_i=min(1,z_i/λ)` by minimizing each `z_i²/q_i + λ² q_i` on (0,1]. The same holds for the negative indices. The construction attains the lower bound. Even occasional sign reversals cannot improve it. In particular the compressed matching above is an admissible competitor. This proves the same label bound. Coordinate optimality alone gives no corresponding comparison for arbitrary features.

### Necessary Support

For every fixed floor, [a missing class](bounds/support.md) forces at least ⌊K/2⌋+1 slots. Near equal scores that number [suffices locally](tangent.md) when both signs can share the entire budget and total mass can fluctuate. See the [finite tests](bounds/support-results.md) for limitations.
