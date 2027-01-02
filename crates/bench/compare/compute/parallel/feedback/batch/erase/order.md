# One Order of Paid Labels Is Enough

Take the [K-list derivative](../gradient.md), with K≥2, known total prior count P and scores in [L,H]. Normalize counts to probabilities p, divide both scores by H and put s=L/H, v=1−s. The prior and scores are fixed before the request. A terminal label is the ticket where a list stops. The [current planner](../../../../../../../../crates/sampling/src/posterior.rs) draws K independent terminal labels from p first. It emits their distinct labels in first occurrence order, then the first appearances of other labels as it processes the nonterminal tickets in list order. Assume this exact law for O, the ordered paid slots. Arbitrary sorting or a device's reply order would change it.

## A Chain of Conditional Means

Start with the complete [crossed contrast](../coupled/endpoints.md) of the accepted labels, before sparsification. For each step take the conditional expectation of the previous answer, separately for every fixed set of scores.

1. Mean uses the record R. It contains the terminal histogram and the discoveries grouped by list. The gradient already [integrates](../scan.md) the missing decisions and terminal assignments.
2. Drop the list boundaries. Keep the histogram and one concatenated sequence of later discoveries.
3. Drop the multiplicities. Keep just terminal support T and that same sequence. Call this gradient A.
4. Retain only O. Compute `E[A | O]`. In particular discard how many of the first labels were terminal labels.
5. For a small-set reference retain only the set S underlying O.

The information at step 4 includes an order among the terminal labels, which was **absent** at step 3. The estimate A is already integrated over the histogram given T and is kept fixed when supplying that order. This construction is valid on the actual planner's probability space. Its fourth answer need not be the conditional expectation of the raw statistic or of Mean given O. On the other hand `E[E[A | O] | S] = E[A | S]` by nesting. Since S is available at step 3 and all earlier steps, the last answer also equals the conditional expectation of the original statistic given S.

Thus every step preserves unbiasedness. Jensen's inequality applies successively to **any fixed convex loss** on the full vector. It covers the second moment after a fixed feature map and the minimum second moment of [shared-slot compression](../coupled/tangent.md), considered separately. The latter result does not rank arbitrary feature errors **after** compression. Each step uses only paid scores by the recurrences below. These statements concern a single fixed query. The model trajectories after a stochastic update can differ.

### Mixing Possible Prefixes

Write `O=(i₁,…,i_D)`. For each feasible length `r=1,…,min(D,K)` put `T={i₁,…,i_r}`. When s=1 only r=D is possible. The probability that the initial K labels give precisely this ordered prefix is

```text
p_i₁ ⋯ p_iᵣ h_(K−r)(B₁,…,B_r),
B_j = Σ_(a≤j) p_iₐ,
h_n(w) = Σ_(Σ c=n) ∏_j w_j^c_j.
```

All repeats after discovering j and before the next discovery have total per-draw mass `B_j`. Summing their possible counts gives the complete homogeneous symmetric polynomial h. For an ordered vector w, `h_n(w)=h_n(tail)+w₁ h_(n−1)(w)`, with h₀=1. Multiply the prefix probability by the [probability of the remaining sequence](cuts.md). The nonterminal process depends on the first K labels only through T. Use these products as mixing weights after normalization. For the gradient inside each term use A for this T and suffix, **ignoring the internal order of T**.

### Moments given a Terminal Set

Let W(F) be the unconditional probability that the first one or two specified terminal positions take the labels in tuple F and the entire support is T. For k=K−|F|,

```text
W(F) = (∏_(i in F) p_i) k! [z^k] ∏_(j in T) [exp(p_j z) − 1{j absent from F}].
```

The product counts the remaining labeled positions, with at least one occurrence of each missing label. The [integer-count recurrence](terminal.py) interleaves the `c` copies of `j` with the previous `a` positions in `choose(a+c,c)` ways. Thus W(∅) is the probability of T. Divide W(i) and W(i,j) by W(∅) to fill one terminal and two distinct terminals respectively. The roles need not choose different **labels**. In the version retaining multiplicities `f_i`, use `f_i/K` and `f_i(f_j−1{i=j})/[K(K−1)]` instead.

Computing one W this way costs O(r K²) arithmetic. Computing all first and second moments directly costs O(r³ K²) per prefix, independent of D. Each [boundary calculation](cuts.md) costs O(K D²). Thus even the simple implementation is polynomial in the observed width and number of lists. The separate [unordered reference](set.md) still uses exponential work. The gradient needs no sampled move and no normalizer, only O, the corresponding counts and scores, P, L, H, and K.
