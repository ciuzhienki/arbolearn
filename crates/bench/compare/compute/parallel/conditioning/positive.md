# Remove All Ticket History from the Backup

The [independent rational construction](exact/README.md) averages the [anchor](../gradients/bounded/proof.md) over everything except the paid set S. Alternating sums can lose most significant digits when S has tiny probability. The [second construction](positive.py) uses nonnegative terms throughout. It also checks the total release against an independent probability calculation. Neither calculation changes the four scored draws.

## Evaluate the Release

Use the notation from the rational construction. Let ν = 1−s, `M_H = D_H+A_H`, and `g_H = M_H−G_H = sum_H p_i(x_i−s)`. Hold out the last list. The other K−1 lists have union H. Symmetry makes the conditional mean of this single fold given S equal to the conditional mean of all the folds. We may start with the anchor in its original ticket order because permutations preserve S.

For any H ⊆ T ⊆ S require the held list to stay in T. Put `t = B_T−B_H`. If there are no occurrences outside H, the anchor receives all the mass. That event has probability `s B_H/G_H`. For a label i in T outside H, sum all incoming mass over appearances of i. Its first opportunity contributes `p_i/G_H`. Each earlier retained occurrence j multiplies incoming mass by `p_j(1−x_j)/M_H` after integrating the hits on H. The geometric sum gives `p_i M_H/(G_H M_T)`.

The suffix after i stays inside T with probability `s/G_T`. Under that condition a further outside occurrence has probability `νt/G_H`. The anchor retains the fraction `G_H(1−x_i)/(ν M_H)` when there is another such occurrence. Multiply incoming mass by the probability of a permitted suffix and the expected fraction released. The resulting mass, still weighted by the event, is

```text
p_i s (M_H − (1−x_i)t) / (G_H G_T M_T)
= p_i s (G_T + g_H + (x_i−s)t) / (G_H G_T M_T).
```

## Require Every Paid Label

Define L at B as the sum over B ⊆ T ⊆ S of `(−1)^(|S|−|T|) f(T)`. Multiplying f by the indicator that j belongs to T changes B to its union with j. Apply this identity to `G_T/G_T`, `M_T/M_T` and `M_T/(G_T M_T)`. With `U = L(1/G)`, `V = L(1/M)`, `W = L(1/(GM))`, and I the indicator of B = S, we get the following recurrences. Each sum ranges over j in S outside B. A plus sign in a subscript adds one element.

```text
G_B U_B = I + ν sum p_j U_(B+j)
M_B V_B = I + sum p_j(1−x_j) V_(B+j)
M_B W_B = U_B + sum p_j(1−x_j) W_(B+j)
    J_B = sum p_j W_(B+j).
```

Applying L removes all paths that missed any required label. Write C = H+i. The exact contribution for i is now

```text
(p_i s/G_H) [V_C + g_H W_C + (x_i−s)(p_i W_C + J_C)].
```

Split this mass between i and the pilot in the ratio `G_H x_i` to `g_H+s B_H(1−x_i)`. Split the pilot share in proportion to `p_j x_j` on H. The case without any outside occurrence contributes only when H = S.

## Account for the Pilot

Let Z_j(H) be the probability that j lists have union H. Start with Z_0 concentrated on the empty set. For a nonempty H let `R_i` denote H without i. Distinguish whether the last ticket starts a new list and whether it introduces a new label. Move the term for repeating a known label in a continuing list to the left.

```text
G_H Z_j(H) = s (B_H Z_(j−1)(H) + sum_H p_i Z_(j−1)(R_i))
             + ν sum_H p_i Z_j(R_i).
```

Multiply each held contribution by Z_(K−1)(H) and sum over H. The resulting masses sum to Z_K(S), so dividing by this probability gives the desired law.

For rare events avoid multiplying every small `p_i`. With `R = G_S`, `t_i = R+νp_i` and `h_i = p_i/t_i`, divide the forward array at H by `(s/R)^j product_H h_i`. Divide each upper array at B by the product of `h_i` on S outside B. Every edge that adds i now uses `t_i` in place of `p_i`. A step starting a new list uses R in place of s. In the release formula replace the leading `p_i s` by `t_i R`, leaving the other `p_i` unchanged. The full pilot term becomes `Z_(K−1)(S) B_S` in the scaled coordinates.

For d distinct replies the method needs `O((K+1)d 2^d)` operations and `O(2^d)` numbers. The reference limits d to twelve. Exact fractions avoid underflow at potentially high cost. The binary64 path retains mass checks and computes small differences in integer arithmetic. [Tests](test_positive.py) check both against the independent rational method. No finite collection of numerical checks proves accuracy for every menu.

## Which Shortcuts Preserve the Mean?

On the same fixed menu all [cut averages](../gradients/orbits/README.md), the anchor, and this estimator have the same conditional mean given S. A switch using only the prior, S, or replies on S preserves that equality. A switch on packet length, elapsed time or the realized estimate can change the mean. Even an S-based switch fails in general when the two estimators have different conditional means. The [three-action examples](exact/README.md) distinguish the conditional winner from the conditional anchor.
