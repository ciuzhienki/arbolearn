# Evaluating the Two Stages

Use the notation of the [probability argument](proof.md). The [Rust readout](../../../../../../../examples/posterior/sampler/improvement.rs) processes four lists as a single sequence. It averages a forward scan and a backward scan. Each direction retains first discoveries in that direction, before discarding repetitions. Reversing only the distinct labels changes their distribution. Use the last occurrences of the original tickets in reverse order. The [endpoint representation](../../endpoints/discovery/README.md) preserves this information.

## Boundary Weights

Number a discovery order from 1 to `d`. At prefix `h` write `B_h` for paid prior mass, `A_h` for the sum of paid prior times normalized multiplier, `G_h = 1−v B_h` and `M_h = A_h+1−B_h`. Put `r_h = G_d/G_h` and `b_h = v B_h`. The chance of a specified list extending prefix `t` to `h > t` is

```text
s/(v G_h) ∏_{j=t+1..h} v p_j/G_(j−1).
```

Here the last new label can itself end the list or be followed by repeats to its end. Without new labels the probability is `s B_t/G_t`. Factor out the product over **all** discoveries and four copies of `s/(v G_d)`. The remaining weight of a list ending at `h` is `r_h`, with an additional `b_h` for no extension. Consequently the unnormalized prefix masses for the first three boundaries are

```text
P₁(h) = r_h
P₂(h) = r_h (∑_{t<h} P₁(t) + b_h P₁(h))
P₃(h) = r_h (∑_{t<h} P₂(t) + b_h P₂(h)).
```

All sums start at 1. Normalize by `∑_{h<d} P₃(h) + b_d P₃(d)`. This scaling avoids multiplying a long chain of small probabilities. It also avoids raising `s/v` to a power.

## Integrating the Third List

Let `P_h` now denote the unnormalized vector of **prior** probabilities on prefix `h`, including zeros elsewhere. Keep an accumulated release vector `U` for the posterior divided element by element by `x`, and a continuation mass `V`. Both start at zero. At discovery `i=h` use the prefix just before the discovery to set

```text
a = (V + P₂(h−1))/M_(h−1)
l_h = a (A_(h−1)−s B_(h−1))/A_(h−1)
d_h = a G_(h−1) (x_i−s)/(v x_i)
V = a G_(h−1) (1−x_i)/v
U = U + l_h P_(h−1) + d_h e_i.
```

At the empty prefix `P₂(0) = l_1 = 0`. Accumulate the excesses in the numerator of `l_h` directly. For a third list ending here, the last discovery continues with conditional probability `b_h`. The closed vector, before applying `r_h`, is

```text
c_h = (V + P₂(h)) b_h / A_h
f_h = V G_h / x_i
D_h = U + c_h P_h + f_h e_i.
```

The term with `P₂(h)` covers a third list with no new labels. The two terms with `V` release its remaining mass under each final stop case. Each earlier pilot leaves exactly the same conditional transition after reaching a given prefix. This is why a single continuation suffices.

## Pairing the Prior

For score vector `Q` define the bilinear form

```text
K(u,w) = ∑_ij u_i w_j α_ij (x_i−x_j)(Q_i−Q_j).
```

Use the split rule from the proof. For `h<d` the last list supplies `v P_h + G_h e_(h+1)`. At `d` its no-discovery weight times `P_d/B_d` gives `v P_d`. Since `r_h G_h = G_d`, the answer before normalization is

```text
∑_{h=1..d} v r_h K(D_h,P_h) + ∑_{h=1..d−1} G_d K(D_h,e_(h+1)).
```

Within one pair of bins, `α` is constant. Four moments suffice for each vector, weighted by `1, x, Q, xQ`. Expand the two differences to get the four products. For each bin of the first vector, pair with half the matching prior bin plus all lower bins. Process bins in increasing multiplier order. Subtracting a common multiplier and score origin leaves the form unchanged. The production fast path takes `O(t + g d)` work for `t` retained tickets and `g ≤ 64` occupied bins. It stores `O(d+g)` words. Only one or two bins are usually active on the development inputs.

## Rounding and Explicit Pairs

If a direction is close to zero, the [alternative evaluation](../../../../../../../examples/posterior/sampler/edges.rs) subtracts integer multipliers before converting to floating point. It uses

```text
D_h[i] = d_i + p_i (c_h + ∑_{k=i+1..h} l_k) + 1[i=h] f_h    for i ≤ h.
```

For `i<j` the ordered weights are

```text
w_ij = v p_j ∑_{h≥j} r_h D_h[i] + G_d D_(j−1)[i]
w_ji = v p_i ∑_{h≥j} r_h D_h[j].
```

A reverse scan keeps the suffix sums of `r_h` and `r_h(c_h + ∑_{k=j+1..h} l_k)`. While visiting earlier labels, accumulate the intervening releases. Each pair then costs constant work. This fallback needs `O(d²)` time and `O(d)` storage. The trigger is `64 d` times binary64 epsilon times `v` and the observed score range. It is a rounding heuristic. It does not bound the relative error. Equal multipliers or scores return zero directly.

Scaled scores avoid losing a very small product before division by the order normalizer. Two equal prior counts, `H=2⁶⁴−1`, `L=H−1`, multipliers `(L,H)` and scores `(0,2⁻⁹⁰⁰)` give about `1.83 × 10⁻²⁹¹` on full orders. The unscaled calculation gave zero.

The [rational comparison](crosscheck.py) checks both absolute error and error relative to the sum of absolute edge contributions. Four of 1,204 coordinates rounded to zero despite a nonzero reference, at most `3.17 × 10⁻²⁰` in magnitude. The fast path alone also returned a positive `2.71 × 10⁻²⁰` for a negative `1.47 × 10⁻³⁹`. The fallback returned zero. These cases involve opposing transfers.

Combining the two directions has a separate limitation. Take equal counts, bounds `[1,7]`, multipliers `(7,4,7)`, scores `(0,0.5+2⁻⁵³,1)` and singleton lists `(0),(1),(2),(2)`. The two order estimates are about `±0.000313`. Their exact average is `−(46604955/417942448) 2⁻⁵³`. The binary64 result was positive, about `4.12 × 10⁻¹⁸`. The scores disagree with the multiplier order here. Do not treat the sign near zero as a decision certificate. The integer draws use none of these floating readouts.
