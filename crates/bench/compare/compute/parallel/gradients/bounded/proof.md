# A Bounded Backup on the Same Draws

Use the common multiplier bounds and the independent [ticket lists](../proof.md). The sampler keeps its lists, random heights, scored actions, and their original order. The following two functions only change how we read the paid observations. Both estimate the posterior π on the paid coordinates. Applying either vector to the corresponding raw scores gives a bounded estimate of `π·Q`. The proofs require fixed scores. A new nonlinear operation on that estimate has its own bias question.

## Integrate Known Actions First

For one list, H contains all distinct labels in the other lists. Condition on those lists. Write B for the prior mass of H, D = 1 − B, A for the sum of `p_i x_i` on H, and `G = D + sB`. Normalize the weights on H to get the anchor distribution. A is positive. If H covers the menu, use that distribution immediately.

Keep only the occurrences **outside** H in the current list. Each ticket encounters such an occurrence with probability D or ends the search inside H with probability sB. Otherwise the same alternatives recur. Hence the probability of seeing an outside occurrence is `D/G`. After one, the probability of another is `c = (1−s)D/G`. The outside labels have independent probabilities `p_i/D`, independent of their count M.

If M is zero, return the anchor. Otherwise start with one unit of mass. On each outside occurrence i compute

```text
r_i = G(1−x_i) / ((A+D)(1−s))
d_i = G x_i / (A+D x_i).
```

Retain fraction `r_i` for the next occurrence if one exists. Release all remaining mass on the last occurrence. Give fraction `d_i` of each release to i and distribute the rest by the anchor. Since `A ≥ sB` and `s ≤ x_i ≤ 1`, both fractions lie in [0, 1]. Every realization is a probability vector.

The expected retained fraction given i is `c r_i`, and

```text
1 − c r_i = (A+D x_i)/(A+D)
(1 − c r_i) d_i = G x_i/(A+D).
```

Average the first line over outside labels. With Z the full normalizer, the expected release fraction is `Z/(A+D)`. The total expected incoming mass, conditional on seeing at least one outside occurrence, is therefore `(A+D)/Z`. The expected mass on outside action i is

```text
(D/G) (p_i/D) ((A+D)/Z) (G x_i/(A+D)) = p_i x_i/Z.
```

The anchor receives the rest, with mean A/Z. This proves the full vector identity before averaging over the held lists. It also shows why the anchor cannot depend on the scores of the current list alone.

To integrate over orders, first imagine releasing fraction `1−r_i` on every occurrence, even the last one. The remaining product of all retention factors belongs to the final occurrence. Each of the M occurrences is last with probability 1/M. Thus the mean release at occurrence j of action i is

```text
(1−r_i) integral from 0 to 1 of product over k != j of (1−u+u r_k) du
+ product over all k of r_k / M.
```

Use the same [subset recurrence](../gradient.py) as the signed correction on the reduced list. The integer implementation forms the unknown prior mass by subtracting integer totals. The scalar uses the ratio of the weighted sum to the actual floating mass. It rejects invalid weights and never clips the output.

## Integrate the Original List Boundaries

For a separate control, condition on all N unordered occurrences across K lists. Every positive composition of N into K lengths has probability proportional to `s^K (1−s)^(N−K)`. All orders are equally likely because the labels are independent of the stops. The average winner law is the conditional law of the first list's winner by symmetry.

The first list has at least j preceding tickets before its next occurrence with probability `S_j = binom(N−1−j,K−1)/binom(N−1,K−1)`. A particular occurrence i occupies that position with probability 1/N. The expected product of the j earlier failure factors is the mean `E_j` over all j-subsets excluding this occurrence. With `f_i = (1−x_i)/(1−s)`, its contribution summed over positions is

```text
sum over 0 ≤ j ≤ N−K of E_j (S_j − f_i S_{j+1}) / N.
```

Use zero survival beyond the last possible position. The first term counts reaching this position. Subtract the chance of continuing past it. [The implementation](label.py) uses two nonnegative reverse sweeps together. [Small exhaustive checks](test_label.py) enumerate the original orders and boundaries. This control is a conditional expectation of the original teacher. The anchor has a different conditional construction, so their error comparison needs measurement.

## Limits

Both estimates are nonnegative and supported on paid rows. Both face the inclusion bound `sum π_i² (1−d_i)/d_i`, where here `d_i` denotes the probability that action i was queried at least once. A good scalar average can coexist with substantial vector error. Neither construction makes the realized teacher an exact posterior. Neither licenses replacing independent lists with copies, ignoring repeated tickets, using a fixed ticket cutoff, or averaging over another game state.
