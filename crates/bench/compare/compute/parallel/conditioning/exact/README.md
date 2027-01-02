# Condition the Anchor on the Paid Set

The [rational reference](support.py) computes the mean of the [bounded anchor](../../gradients/bounded/proof.md) given the union S of all paid labels. It removes the remaining randomness in the [ticket counts](../../gradients/orbits/README.md). Keep the original lists and acceptance draws for play.

Use `condition(prior, low, high, k, answers)`. Supply every positive integer prior. The keys of `answers` are exactly S and each value is the corresponding integer multiplier before applying the prior. The result maps those labels to rational masses. Multiply by the original returns and sum for a scalar backup.

## What the Set Reveals

Fix a finite menu, normalized positive prior p, multipliers, and raw returns Q. Write `s = low/high` with 0 < s < 1 and `x_i = multiplier_i/high` in [s, 1]. Each of K ≥ 2 independent lists draws independent labels from p and stops after each ticket with probability s, independently of its label.

For any subset T of S write

```text
B_T = sum over i in T of p_i
A_T = sum over i in T of p_i x_i
D_T = 1 − B_T
G_T = D_T + s B_T
ρ_T = s B_T / G_T.
```

Summing over all positive lengths shows that ρ_T is the chance one list lies entirely in T. Given this event for nonempty T, its labels are independent draws from the prior restricted to T and its stopping probability is G_T. The probability of exactly S across all K lists and that of exactly H across the other K−1 lists follow by inclusion and exclusion.

```text
W_S = sum over T ⊆ S of (−1)^(|S|−|T|) ρ_T^K
P_H = sum over T ⊆ H of (−1)^(|H|−|T|) ρ_T^(K−1).
```

Every nonempty S has positive probability. By symmetry we can hold out the first list. The other lists form a nonempty pilot H.

## Integrate the Held List

Fix H and restrict the held list to T containing H. Put `C = B_T − B_H`. If C is zero the pilot gets all the mass. Otherwise an outside occurrence arrives before a stop inside H with probability `C / (B_T G_H)`. Indeed, at each ticket the two terminating alternatives have probabilities `C/B_T` and `G_T B_H / B_T`. After an outside occurrence the chance of another is `c = (1−s) C / G_H`. Outside labels have probabilities `p_j/C` for j in T outside H.

For such a label j the anchor retains fraction r if another occurrence exists. It gives fraction d of the release to j.

```text
r = G_H (1−x_j) / [(A_H+D_H)(1−s)]
d = G_H x_j / (A_H+D_H x_j).
```

The mean retention per occurrence, including the chance of continuing, is `[C−(A_T−A_H)] / (A_H+D_H)`. Summing the geometric series gives total expected incoming mass `(A_H+D_H)/(A_T+D_T)` given a first outside occurrence. The expectation on j multiplied by the probability of the restriction is therefore

```text
ρ_T [C/(B_T G_H)] [p_j/C] [(A_H+D_H)/(A_T+D_T)] (1−c r) d
  = p_j x_j F_T [1 + D_T (1−x_j)/(A_H+D_H x_j)]
F_T = s / [G_T (A_T+D_T)].
```

The calculation uses an ordered held list. Permuting its outside occurrences preserves the event that the union equals S, so integrating their orders first gives the same expectation.

## Impose the Exact Union

Define `f*(U)` as the sum of `(−1)^(|S|−|T|) f_T` over U ⊆ T ⊆ S. Applied to the restricted expectations above, this cancels held lists that miss any required label outside U. Given H, the chance of the exact union is `ρ*(H)`. For j in S outside H, the joint contribution to j from this event is

```text
U = H ∪ {j}
M_j(H) = p_j x_j [F*(U) + (1−x_j) (DF)*(U) / (A_H+D_H x_j)].
```

Here DF denotes the pointwise product. The first restriction already requires j for a nonzero contribution to j. Give the remaining mass `ρ*(H) − sum over j outside H of M_j(H)` to the pilot labels in proportion to `p_i x_i / A_H`. Average these vectors with weights P_H and divide by W_S.

Each contribution is an integral of a nonnegative release on the exact union event. The unnormalized total is `sum over H of P_H ρ*(H) = W_S`. Thus each result is a probability vector on S. Taking its expectation over S gives the original posterior proportional to `p_i x_i`. Its scalar lies between the paid returns and has mean equal to the posterior expectation of Q over the whole menu. The only information about unpaid labels in these formulas is their total prior mass.

The code keeps integer prior and multiplier scales. It uses three alternating sums over containing sets for ρ, F, and DF. With b paid labels it uses order `b 2^b` rational operations plus powers of ρ. Denominators can become very large. The reference accepts up to twelve paid labels. Direct floating point subtraction can lose the small probabilities entirely.

## Why Counts Retain Variance

For any fixed projection, the decrease in squared error from conditioning the count estimate on S equals the expected variance of that estimate given S. Constant projections give equality. For two labels i and j with different projection values, consider S containing only these labels and K+1 tickets. Both count patterns (1,K) and (K,1) have positive probability.

Let a be the normalized posterior on these two labels. When only j is in the pilot the mass on i is `d_i = G x_i / (p_j x_j + D x_i)`, where `D = 1−p_j` and `G = D + s p_j`. Then `δ_i = d_i − a_i > 0` since `G > D ≥ p_i`. Swap i and j for `δ_j`. If `q_m` is the chance all m occurrences of a label are in the first list, the count estimate on i is

```text
a_i + δ_i q_(count of i) − δ_j q_(count of j).
```

Here `q_1 = 1/K`. Only one list has length two, so `q_K = 0` for K ≥ 3 and `q_K = 1/6` for K = 2. The two estimates differ by `(δ_i+δ_j)(q_1−q_K) > 0`. This proves strict improvement in expectation for every K ≥ 2 whenever the projection varies across the menu. It gives no minimum practical effect.

## The Two-Action Limit

On a two-action menu, let a and b be the probabilities `ρ_{0}^K` and `ρ_{1}^K` of the two singleton supports, and `c = 1−a−b`. Consider any unbiased scalar with the same support law that always lies between the observed returns. It must return the corresponding score on each singleton. For posterior value V the conditional mean on the pair is forced to be `(V−aQ_0−bQ_1)/c`. The variance is at least

```text
a(Q_0−V)² + b(Q_1−V)² + [a(Q_0−V)+b(Q_1−V)]²/c.
```

The reference attains this bound by returning a constant given each support. With equal priors, factors 1 and 2 at their bounds, returns −1 and 1, and K = 4, it assigns 53/79 to the high label on the pair. Its unconditional scalar variance is 176/6399.

## Three Actions Can Reverse the Ranking

Compare the anchor with the first accepted winner, both averaged conditional on the exact same support. Use a uniform three-action prior, K = 4, returns ±1, and integer endpoints 6171993 and 45605201. Conditional on every list lying in T, with h high and l low labels there, the chance of a high winner is `[h/(h+l)] / [1−(1−s)l/3]`. Each high ticket wins immediately. A low ticket wins only when it ends the list. Multiply by `ρ_T^4` and apply inclusion and exclusion to compute the winner law for each exact support.

| Menu | Anchor Value MSE | Winner Value MSE |
|---|---:|---:|
| One high and two lows | 0.0052530450 | 0.0052259879 |
| Two highs and one low | 0.0001399015 | 0.0009570346 |

Both methods are unbiased and bounded. The variance guarantee above compares successive conditional means of the same estimator. It leaves room for either starting estimator to win.

The [tests](test_support.py) independently propagate support probabilities one ticket at a time. They also enumerate ordered held paths through length five with a total remaining probability of exactly `(2/257)^5`. Run them from the repository root with Python 3.11 or later.

```sh
python3 -BS -m unittest discover -s crates/bench/compare/compute/parallel/conditioning/exact
```
