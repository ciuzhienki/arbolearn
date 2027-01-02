# A Sparse Estimate of Posterior Gain

Use the [discovery model](../../centering/oracle/proof.md). Normalize positive counts to a prior `p`. Independently draw each ticket from `p` and stop its list with probability `s = L/H`, where `0 < L < H`. Write `v = 1−s`. Fix multipliers `x_i = m_i/H ∈ [s,1]` and scalar or vector values `Q_i`. Only paid labels reveal these quantities. The posterior is `π_i = p_i x_i/Z` with `Z = ∑ p_i x_i`.

For any symmetric pair values `d_ij`, define `N_S = ∑_{i<j in S} p_i p_j d_ij` and let `N` use the full menu. Choosing `d_ij = (x_i−x_j)(Q_i−Q_j)` gives

```text
N/Z = [∑ p_i x_i Q_i − Z ∑ p_i Q_i]/Z = E_π Q − E_p Q.
```

With coordinate vectors `Q_i = e_i` the target is the increment `π−p`. No unseen coordinate needs a correction on the realized path.

## Last List

The first `K−1` lists form the pilot for `K ≥ 2`. Let `S` contain all discoveries so far. At each prefix define

```text
A = ∑_S p_i x_i     B = ∑_S p_i     G = 1−vB
M = A+1−B           λ = G/M         z_i = (1−x_i)/v.
```

Skip continuing repeats in the last list. A terminal repeat returns `N_S/M`. If a new label `i` appears, write `S' = S ∪ {i}`, and use primes for its quantities. Let `I` indicate that this discovery continues. Let `J` indicate another discovery after it in the same list, with label `j`. Omit terms with zero indicators. Return

```text
Y_S = N_S/M + λ [∑_{k in S} p_k d_ik + J G' d_ij/(2v) + I z_i Y_{S'}].
```

The continuation uses the same suffix that determines `J`. At a full menu return `N/Z`.

### Conditional Mean

Continuing repeats have total probability `vB`. The next event after skipping them is a discovery `i` with probability `p_i/G` each, or a terminal repeat with probability `sB/G`. Given discovery `i`, the probability of continuing and next discovering a particular new `j` is `v p_j/G'`. The continuation probability alone is `v`. Induct from the full menu, assuming the next estimate after continuing has mean `N/Z`. With `U` the unseen set,

```text
M E[Y_S | prefix] = N_S + ∑_{i in U, j in S} p_i p_j d_ij
                        + (1/2) ∑_{i≠j in U} p_i p_j d_ij
                        + ∑_{i in U} p_i (1−x_i) N/Z
                  = N + (M−Z) N/Z.
```

Each unseen pair occurs in both orders. Linearity handles dependence between the adjacent pair and the suffix. This proves the target mean for every pilot. Expanding the recursion yields nonnegative weights `w_ij` on paid pairs, each with conditional mean `p_i p_j/Z` by choosing a single pair as the input. Every estimate of a scalar gain is nonnegative if the values and multipliers agree in order.

## Average over Hidden Boundaries

Keep the first appearance order across all lists. Let its length be `d` and its pilot length be `h`. With `h = d` return `N_S/M` on that set. Otherwise all discoveries after the pilot except the last must continue. If the last discovery continues, the rest must stop without discovery. At the final prefix its probability of doing so is `s B_d/G_d`. Thus the final discovery continues with conditional probability

```text
(v s B_d/G_d)/(s + v s B_d/G_d) = v B_d.
```

Average over pilot sizes using the joint masses of the specified order and pilot size. The [reference](exact.py) instead enumerates the two final stop cases through individual list transitions. Conditioning on order preserves the overall mean and cannot increase covariance. The pilot and order reveal different information, so the conditional mean given the pilot can change.

Given list lengths, the ticket labels are independent with law `p`. Reversing the entire ticket stream preserves that law, so the same order estimator on a backward scan has the same mean and covariance. Averaging the two scans cannot increase covariance. The backward discoveries follow **last** occurrences in reverse. Simply reversing a list of first appearances can bias the result.

## A Bound on Every Path

Let `W = ∑_{i<j} w_ij |x_i−x_j|`. We prove `W ≤ 1+s`. This also bounds the absolute scalar gain divided by the score range. For the estimated increment `D`, each component has magnitude at most `W`, the sum is zero, `||D||₁ ≤ 2W`, and `||D||₂² ≤ 2W²`.

Write `c_i = 1−z_i` and `C = ∑_S p_i c_i`. Then `M = G+vC`, so `λ ≤ 1`. Use `|c_i−c_j| ≤ c_i z_j + z_i c_j`. In units of the current prefix's incoming weight, the known pairs contribute at most `(1−λ)(B−C)`. The pairs from the new label to known ones contribute at most

```text
λ v [c_i(B−C) + z_i C] = λ c_i v(B−C) + (1−λ) G z_i.
```

An adjacent pair adds at most `λ G' (c_i + z_i c_j)/2`. Charge its second part to the next prefix, whose incoming weight includes the factor `r = I λ z_i`. This works because adjacency requires continuation. The resulting charge from the preceding pair at the current prefix is at most `G c_i/2 = λ M c_i/2`. The combined local bound is

```text
(1−λ)(B−C+G z_i) + λ c_i [v(B−C) + (M+G')/2]
≤ (1+s)(1−λ) + λ c_i
≤ (1+s)(1−r).
```

Indeed `B+G ≤ 1+s`, and the square bracket equals `1−v(C+p_i)/2`. A terminal prefix without discovery has only the known term and zero carry. Summing with the incoming weights telescopes to the asserted bound. Averaging histories or scans preserves it.

### Second Moments

For `b_ij = e_i−e_j`, weighted Cauchy gives

```text
D Dᵀ ⪯ W ∑_{i<j} w_ij |x_i−x_j| b_ij b_ijᵀ
E[D Dᵀ] ⪯ (1+s) ∑_{i<j} (p_i p_j/Z) |x_i−x_j| b_ij b_ijᵀ.
```

The sum on the second line is the second moment of the [upward move](../pairs/proof.md) in coordinate space. This bound alone does not order their covariances. The expected absolute flow `g = E[W]` satisfies

```text
g = ∑_{i<j} p_i p_j |x_i−x_j|/Z
  ≤ (1−Z)(Z−s)/(v Z) ≤ (1−√s)/(1+√s).
```

Apply the known pair bound `vC(1−C)` to the full menu, then maximize at `Z = √s`. The mean squared error is at most `2(1+s)g − ||π−p||₂²`.

### A Narrow Range

If all `x_i ∈ [a,b]` with `a > s`, put `δ = b−a`. The known pairs have numerator at most `δ B²/4` by rescaling to the unit interval and maximizing the product of complementary masses. This is zero when `δ = 0`. Including both new terms bounds the direct contribution by

```text
δ [B²/4 + G (B + G/(2v))]/M = δ [1/(2v) + B²(1−2v)/4]/M.
```

Also `M(1−r) ≥ G(a−s)/v + B(a−s) = (a−s)/v`. Telescoping gives

```text
W ≤ δ [1/2 + v max(0,1−2v)/4]/(a−s).
```

On the [narrow integer menu](../../centering/oracle/proof.md), `v ≥ 1/2`. Combining this bound with `g ≤ δ/(4a)` gives mean squared error below `0.000667`. This bound uses the range for analysis only.

## Limits of Sparse Updates

Let `q_i` be the chance of paying for label `i`. Here `1−q_i = [s(1−p_i)/(s+v p_i)]^K` by summing lists missing it. Any unbiased increment that vanishes on unpaid labels satisfies

```text
E ||D−(π−p)||₂² ≥ ∑ (π_i−p_i)² (1−q_i)/q_i
E ∑ max(0,−p_i−D_i) ≥ ∑ max(0,(1−q_i)p_i−π_i).
```

The first follows from Cauchy on hits. For the second, misses alone contribute `(1−q_i)p_i` to the mean positive part. As `p_i` tends to zero with `x_i=s` and all other multipliers one, `π_i/p_i` tends to `s` while the miss rate tends to one. Thus no such increment can always give a probability vector after adding the prior.

For counts `(1,10)`, multipliers `(1,2)`, `L=1`, `H=2`, and four lists, order `(1,0)` has probability `6085/14256`. Even with both labels paid, the first coordinate after adding the prior is `−11/8519`. Run `python3 -BS crates/bench/compare/compute/parallel/projection/flow/exact.py` to check this example, pilot means, bounds, and reverse scans.
