# Integrating the Ticket Outcomes

Only the first discovery order in each list is needed. A list can be reversed before forming this order. Independent tickets conditional on length are exchangeable and the stop position is the last index in the chosen orientation. The [compact plan](../../../../../../../examples/posterior/sampler.rs) retains first and last occurrences, so either order is available. The following calculations integrate over omitted repeats. Each orientation is valid separately. Their average uses no extra teacher evaluations.

## A Pilot List

For an ordered list of distinct indices, after each discovery let `S` contain that list's prefix, `B = Σ_S p_i`, `G = 1 − (1 − s)B` and `M = 1 − B + Σ_S p_i x_i`. A ticket at a newly discovered label must continue unless this is the final discovery. At the final discovery, the probability of no further discovery is

```text
s + (1 − s)sB/G = s/G.
```

Here the second term means continuing and eventually stopping on a repeat. Given no more discoveries, the probability this ticket itself terminates is `G`. The continuing branch has probability `(1 − s)B`. These probabilities depend on the prefix after including the new label.

Send incoming mass to that label's value `a_i` on success. For a continuing discovery the chance of success is `(x_i − s)/(1 − s)`. A terminal ticket succeeds with certainty. After a continued failure, the number of intervening continuing repeats has geometric continuation probability `(1 − s)B`, whether the next event is a discovery or a terminal repeat. The first successful intervening repeat assigns mass `p_j(x_j − s)/M` to each `j ∈ S`. To see this, sum the geometric factor `Σ_k (B − Σ_S p_i x_i)^k = 1/M`. Residual mass `G/M` reaches the next event. For a terminal repeat its conditional mean is `Σ_S p_i a_i/B`. This calculation of the conditional mean of `a_J` needs only prefix sums. Keeping the last two appearances alone would lose the forward order.

### The Last List

Here the initial set already includes the pilot. Remove all these labels from the last list's discovery order. Ignore continuing repeats, which make no update to either the set or the cap. All new discoveries except the final one must continue. At the final discovery replace `I` in the [affine recursion](../proof.md#correction) by its conditional mean `(1 − s)B` for the expanded prefix and finish on that prefix's base. For an empty order use the initial base. The same conditional expectation argument covers a menu completed during the list because `B=1` and the remaining base is exact. Negative mass and squared error are convex, so both bounds survive.

### Compressed Output

For a fixed pilot the imputed part of every base has weights

```text
p_i c_i = s (1 − η) p_i + η p_i m_i.
```

The two vectors are fixed over the correction. Each newly paid label switches from its affine weight to `p_i x_i` exactly once. A running pair of coefficients and a suffix sum of the released base masses divided by their normalizers therefore suffice for a dense label or a feature expectation. The direct corrections touch only discoveries. Cost is linear in the menu and the list lengths for one orientation. The student and predictors must be available before using the pilot. If learning from a logit gradient, treat the entire target as detached. Its negative entries preclude sampling actions from it. The proof covers fresh tickets at the current student. Feeding a past student's packets back into the same adaptive fit requires a separate argument.
