# Finite separation without bias

The [ordered-kernel theorem](ordered.md) gives a way to remove the
quadratic loop over paid slots. All guarantees here use real arithmetic.
Work in the same experiment as the [conditional gradient](gradient.md).
No extra draws or scores are needed. The result is an unbiased
log-score gradient with sharp uniform risk. It can **differ** from the
symmetric kernel on the same record.

### A three-term expansion

Partition all possible ratios `r=x/m` by the **fixed** intervals
`[2^b,2^(b+1))`. The rule must be independent of the request. For a
pair let h be the lower endpoint of its lower interval. Write the
ratio from that interval as `u h`, the other as `v h`. Thus
`1≤u<2` and `v≥1`. In the same interval average the following two
choices of which ratio to designate u, using weight 1/2 each.

Let `a=3/2`, `z=(a−u)/(a+v)`, `P=z³`. Write `A=r_i/h`, `B=r_j/h`
in the **original** order, irrespective of which is u. Compute

```text
D = (1 + z + z²)/(a+v),
q_ij = (B−A)[D + P/(2B)].
```

The geometric series gives `D=(1−P)/(A+B)`. Both terms in the
mixture `(1−P)w_ij + P (B−A)/(2B)` satisfy ordered balance.
The mixing coefficient is symmetric after the tie convention above.
This proves exact balance. Also

```text
q_ij − w_ij = −P w_ij² (A+B)/(2B).
```

Since `|z|≤1/5`, `B≥1` and `(u+v)/(a+v)≤6/5`, the coefficient in
absolute value is at most `(1/5)² (1/2) (6/5)/2 = 3/250 < 1/64`.
This proves the hypothesis of the ordered-kernel theorem.
Dropping the P term in the evaluation of q would generally change
the mean. Adapting the intervals to the observed extremes can also
break the proof. Even conditional on a paid pair, the other observed
scores may say something about which endpoint came from which role.

### Applying the kernel

Write W for [the ordered pair masses](gradient.md#erasing-terminal-assignment)
before division by `K(K−1)`. Extend its formula to the diagonal by
using the same `P_i P_j K/(K−1)` there too, with P here the normalized
histogram. Those entries are artificial. Their contribution to a flow
is zero. For a separable term `f_i g_j` of q, the gradient contribution
before scaling is

```text
f ⊙ (W g) − g ⊙ (Wᵀ f).
```

Fix a lower interval. Use its slots as u and all slots above it as v.
Include the interval itself among the v slots with half weight. Do
this for each orientation. Powers `z^l=(a−u)^l (a+v)^(−l)`
are separable. Expanding the factor `B−A` gives at most eight
separable terms per orientation. Within the interval the two half
weights implement the tie rule. Every other ordered pair is used once.
For stability the numerator can be written `(B−c)−(A−c)` with a
common center c, chosen purely for arithmetic.

### Linear time per term

Let `N_f` be the K by D matrix of nonterminal probabilities for
role f, with D now the number of distinct paid slots. Write J for
the matrix of ones minus the identity on lists. For the full ordered
matrix use

```text
W = N_mᵀ J N_x + M Pᵀ + P Xᵀ + [K/(K−1)] T P Pᵀ.
```

Precompute M, X and T by the [positive scans](scan.md).
To apply `N_f` to a vector y, start with `Σ a_i^f y_i` over initial
slots. In list l multiply this running value by `α_l^f`, add
`Σ b_i^f y_i` over that discovery block and then include the new
`a_i^f y_i` in the running value. To apply `N_fᵀ` to t use

```text
(N_fᵀ t)_i = b_i^f t_(o_i) + a_i^f Σ_(k>o_i) α_k^f t_k.
```

Compute the suffix in reverse, omitting the first term for initial
slots. J uses exclusive prefix and suffix sums. The outer products
need only ordinary dot products. No K by D matrix is stored.

With B occupied intervals, total work is `O((D+K) B)`, after planning,
in `O(D+K)` extra space. One may scan the entire paid set for each
occupied interval. Grouping can use a dictionary, or the fixed table
of at most 128 intervals for nonzero u64 scores. In general
`B≤min(D,1+2 ceil(log₂(1/s)))`. This is linear at fixed bounds.
For small D an ordinary pair loop can be cheaper. Do not switch
between two individually unbiased formulas based on realized D.
Evaluating the **same** ordered rule by different arithmetic is safe
in real arithmetic.

### Relation to numerical linear algebra

[Moussa's Theorem 1](https://arxiv.org/pdf/1909.06911) characterizes
optimal pointwise relative approximation of the separated Cauchy
kernel. The [ADI shift routine](https://github.com/danfortunato/fast-poisson-solvers/blob/301519fbb3ce9bffe85fec93a48034e30c2b9aa2/code/adi/ADIshifts.m#L11-L23)
uses an elliptic construction for spectral intervals. Here a short
geometric expansion suffices because balance lets us assign its
residual to the ordered roles. A different option is the random
single-term difference in [Beatson and Adams](https://arxiv.org/pdf/1905.07006),
including Appendix B and [the authors' estimator code](https://github.com/PrincetonLIPS/randomized_telescopes/blob/506541538c0c00adeb5791d85dec8c81da285639/randomized_telescope.py#L11-L38).
Our residual is deterministic and finite. [Bakong et al., Proposition
2.2](https://arxiv.org/pdf/2602.14701) analyze propagation of variance
through randomized vector-Jacobian products. The bound here concerns
one fixed set of features at one training step. It makes no prediction
about multilayer training cost or statistical efficiency after fitting.
