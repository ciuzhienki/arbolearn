# An unnormalized student can learn from a single sparse request

Take the [posterior plan](../../../../../../../src/root/_posterior.rs)
with K ≥ 2 draws, prior p from integer counts, and common lower and
upper bounds L and H. Exclude zero counts. Scale scores by H and write
`s=L/H`, `v=1−s`. The student and teacher must fix their **entire**
score functions m and x before the draw. Both lie in `[s,1]`. Only
requested entries need to be evaluated.

```text
u_i ∝ p_i m_i             π_i ∝ p_i x_i
∂ KL(π ‖ u) / ∂ log m_i = u_i − π_i
```

Return the following gradient on paid slots and zero elsewhere. Never
compute either normalizer. Negate the [pair correction](../pairs.md)
itself. Neither its baseline u nor the student's dense softmax is needed.
This matters for scoring a very large menu when only a few actions have
substantial prior mass. Treat the gradient as a detached signal. The
derivative is for log scores, with a fixed prior and teacher. Applying it
to a network requires its log-score Jacobian. Quantizing real scores to
integers changes the target. A derivative of a rounding operation is a
different object.

### What information is retained

Each list has a Geom(s) number of iid p proposals, counting the terminal.
Use the [common acceptance coupling](../features.md). Write A and B for
the first accepted student and teacher positions' labels. An ordinary
ticket i accepts for score f with probability `(f_i−s)/v`. A terminal
always accepts. A and B in the same list can be dependent. For different
lists they are independent before conditioning.

Keep the histogram of the K terminal labels. Initialize the known set
to its support. In list order record just **new** labels in each list's
nonterminal portion, adding them to the known set globally. Keep empty
blocks. The production plan has all this information. Ignore which
terminal belonged to which list, including the order in which terminal
labels first appeared. Slot order is only for routing the result.

Given this information, the terminal assignment is a uniform permutation
of the multiset. The nonterminal strings are independent between lists
and independent of the terminal assignment. Indeed each assignment has
the same prior product. The remaining event factors by list. Each
nonterminal string must have one prescribed sequence of discoveries
with arbitrary repeats of the known prefix in the intervening gaps.
The prefix at the start of every gap is already determined. The final
gap of each list ends with the stop. This is why using *all* terminal
labels to initialize the known set is important.

### Conditional probabilities in a list

For role f in {m,x} set `a_i^f=p_i(f_i−s)`. For the current known
prefix S put

```text
G = s + v (1−Σ_S p_i),    D_f = G + Σ_S a_i^f .
```

The probability of a gap of repeats followed by its specified event
is proportional to the product of `v p_i` over the repeats. Summing the
geometric series gives normalizing factor G. Conditional on reaching
this gap without accepting, the chance of accepting hidden i is
`a_i^f/D_f`. The probability of reaching the visible event is `G/D_f`.
This follows by summing the rejected repeats with total per-position
mass `Σ_S p_i(1−f_i)`.

In each list start reach z at one. Each gap contributes `z/D_f` to the
coefficient of every known `a_i^f`. Multiply z by `G/D_f`. At a discovery
i, assign `z (f_i−s)/v` directly to i and continue with
`z (1−f_i)/v`. After the final gap write the remaining terminal
probability as `r_l^f`. The nonterminal probability of label i is

```text
N_li^f = 0                       for l < o_i
         b_i^f                   for l = o_i
         a_i^f α_l^f             for l > o_i ,
```

where `o_i` is the discovery list, zero for initial slots. Lists are
numbered 1 through K. The sum of all gap coefficients in list l is
`α_l^f`. A new label gets its direct mass plus its `a_i^f` times the
suffix of gap coefficients after discovery, giving `b_i^f`. Use zero
for initial b. One forward and one reverse pass suffice.

### Erasing terminal assignment

Write `P_i` for the terminal histogram divided by K. For distinct slots
i,j, define W as the conditional expected number of **ordered** pairs of
different lists producing student i and teacher j. Put

```text
C_ij = Σ_{l≠k} N_li^m N_kj^x
M_i  = Σ_{l≠k} N_li^m r_k^x        X_j = Σ_{l≠k} r_l^m N_kj^x
T    = Σ_{l≠k} r_l^m r_k^x
W_ij = C_ij + P_j M_i + P_i X_j + P_i P_j K/(K−1) T .
```

The last factor uses sampling **without replacement**. Using independent
terminal draws would attenuate the gradient even on two singleton lists.
For each unordered paid pair add to gradient slot j and subtract from i

```text
[(W_ij + W_ji)/(K(K−1))] (x_i m_j−x_j m_i)/(x_i m_j+x_j m_i).
```

The sign follows from the derivative above. Every denominator is positive.
This is the conditional expectation of the complete [weighted
construction](../graph.md). Thus in real arithmetic it is unbiased, has
zero total mass and vanishes on agreement. Its mean squared error is at
most `4 KL(π ‖ u)/K`, or `8 R² KL(π ‖ u)/K` after mapping through
fixed features of radius R. For equal bounds the answer is identically
zero. See the [linear-space calculation](scan.md).
