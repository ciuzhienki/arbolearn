# Compute a Marked Gradient from One Discovery Record

Use the [one-list model](marks.md). Renumber the D paid slots in production order starting at zero. The terminal is 0. The other labels 1 through D−1 are first discoveries in the scan of nonterminal tickets. Each position k in the record has a following gap of repeats from `{0,…,k}`. Gap 0 precedes the first nonterminal discovery. Two copies of a label use the same fixed scores.

## The Conditional Law

Write `G_k=1−v Σ_(i≤k) p_i`. The probability of this record is

```text
s p_0 (∏_(k>0) v p_k) / ∏_k G_k.
```

To see this, fix the words in all gaps. Their joint contribution is a product of `v p_i` for their individual letters. Summing each geometric series gives `1/G_k`. Thus conditional on the record each gap is independent, and its word has mass `G_k ∏ v p_i`. This law does not use the unobserved scores.

For either role f, put `D_k(f)=G_k+Σ_(i≤k)p_i(f_i−s)`. Enter the first gap with scalar reach one. At an explicit discovery `k>0`, set `V_k=reach m_k/v` and multiply reach by `(1−m_k)/v`. Set `V_0=0`. For each gap, including the first, set `θ_k=reach/D_k(m)` on entry and `reach=G_k θ_k` on exit. Indeed the series for all earlier, unmarked letters of this gap has ratio `Σ_(i≤k)p_i(1−m_i)`. Marking a repeat i gives total mass `θ_k p_i m_i` and leaves a fresh copy of that same gap.

Scan backwards with tail distribution B initially concentrated on 0. At gap k compute the teacher distribution R on entering it, then prepend discovery k when k is positive.

```text
R_k(j) = [G_k B(j) + 1{j≤k} p_j (x_j−s)] / D_k(x)
B ← [(1−x_k) R_k + (x_k−s) e_k] / v.
```

The denominator sums the rejections in the teacher gap. Together the two scans give conditional marked masses

```text
W_ij = V_i R_i(j) + p_i m_i Σ_(k≥i) θ_k R_k(j).
```

These weights need **no row or global normalization**. Their sum is `E[C | record]`, which can differ from one. They average to `u_i π_j`. Return `Σ W_ij w_ij (e_i−e_j)`. A running vector of the suffix sums in W suffices to emit rows in reverse order, for O(D²) time and O(D) storage. Conditioning cannot increase squared error.

### Other Balanced Kernels

For a vector y use `B·y` and `R_k·y` in the backward scan. Maintain the prefix dot product of `p_i(x_i−s)` with y and the suffix weighted sum of `R_k·y`. This gives `Wy` in O(D) operations. Transpose this linear computation to obtain `Wᵀy` at the same cost. Both are implemented in [estimate.py](estimate.py).

Use the [ordered cubic kernel](../linear.md) q in place of w. The coefficients depend only on each ordered pair and fixed interval boundaries. Ordered balance and `E W_ij=u_i π_j` preserve the mean. The bound `|q−w|≤w²/64` implies that the uncentered second moment bound in [marks.md](marks.md) can be multiplied by `(65/64)²`. A separated term `a_i b_j` contributes `a ⊙ (Wb) − b ⊙ (Wᵀa)`. This gives O(BD) time for B occupied binary intervals. Use fixed bucket labels from the scores, independent of which other slots were paid. In the one-list calculation there is no factor `1/[K(K−1)]`.

### Keep Just the Set

Let S be the paid set. For any allowed subset T put `r=p(T)`, `G=1−vr`, `D_f=1−Σ_(i∈T)p_i(1−f_i)`. Then `Pr(S⊆T)=s r/G`. In the marked law, student failures confined to T before accepting i contribute `p_i m_i/D_m`. The rest must be a teacher list confined to T with endpoint j. Sum its initial failures. If the teacher ends at its terminal j the numerator is `s p_j`. Otherwise it is `p_j(x_j−s) s r/G`. Their sum divided by `D_x` is `s p_j (1−r+r x_j)/(G D_x)`. Grouping the opposite orientations gives

```text
E[G_vector 1{S⊆T}] =
  s/(G D_m D_x) Σ_(i<j in T) p_i p_j w_ij
                [(1−r)(m_i+m_j) + r(m_i x_j+m_j x_i)] (e_i−e_j).
```

Here `G_vector` is the raw gradient. Apply subset differences to both the vector and the probability, then divide at the observed S. The cost is exponential in D. This reference removes all discovery order noise. With two actions, only the joint set can give a nonzero answer, attaining the [binary optimum](../../one.md#attaining-the-bound-on-two-actions). That argument does not extend to all menus.
