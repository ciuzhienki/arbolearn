# One visit per pair of distinct paid slots

Use the notation of [the conditional gradient](gradient.md). Let D be
the number of paid slots. The following scan computes every needed
coefficient in `O(D²+K)` arithmetic and `O(D+K)` storage. No difference
of nearly equal probability products is necessary. The expensive
contrast can be computed once per paid pair. The list count does not
multiply that work.

### Terminal contributions

For each role f compute `R_l^f = Σ_(k≠l) r_k^f` by a prefix and suffix
sum. For the other role g keep a reverse running sum
`V_l^f=Σ_(k>l) α_k^f R_k^g`. For slot i discovered in l,

```text
Σ_k N_ki^f R_k^g = b_i^f R_l^g + a_i^f V_l^f .
```

Take only the second term at l=0. This gives all M and X in linear time
and `T=Σ_l r_l^m R_l^x`.

### Nonterminal contributions

For list l let `U_l^f=Σ_(k>l) α_k^f` and

```text
Z_l = Σ_{j,k>l, j≠k} α_j^m α_k^x.
```

Start at zero at K. Move one step back by adding
`α_l^m U_l^x + α_l^x U_l^m` to Z, then adding each α to its own U.
Save the result at each discovery block.

Take i before j in discovery order, counting the initial slots as one
block zero. Put `l=o_j`. For each role f let `E_i^f=Σ_(k<l) N_ki^f`
and `F_i^f=N_li^f`. On block zero take both as zero. At l>0,
F is either `b_i^f` on this block or `a_i^f α_l^f` on an earlier one.
Then

```text
C_ij = E_i^m (b_j^x + a_j^x U_l^x)
     + F_i^m a_j^x U_l^x
     + a_i^m U_l^m b_j^x
     + a_i^m a_j^x Z_l.
```

These terms come from the earlier slot using a list before l, using
list l, using a later list while j uses l, or both using distinct later
lists. Swap the roles for `C_ji`. All coefficients are nonnegative.

Scan blocks in increasing order. After a nonempty block add F to E on
its prefix. Group consecutive empty blocks by accumulating their αs
before the next nonempty block. Add each grouped α sum times a to E on
the old prefix once. Thus even when K is large there are at most D
updates of D entries. Each pair is visited once on its later block.

### Numerical boundary

When all inputs are integers, compute the two products for the contrast
in exact u128. Subtract the smaller product from the larger before
converting the magnitude to f64. Their sum can require **129** bits,
so add the converted products in f64 instead. Similarly compute the
remaining prior mass in integers. Use positive ratios for acceptance
and rejection separately. A prior of one count among a very large
total must not disappear by subtracting two rounded cumulative masses.
These precautions protect rare and nearly equal scores. The floating
point sums and divisions still introduce rounding error. A real-arithmetic
unbiasedness proof does not imply bit-exact floating point expectation.
