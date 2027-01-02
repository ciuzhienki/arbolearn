# A Variance Guarantee for the Hidden Deadline

With an accurate indicator, the absolute risk estimate under each of the three guided schedules has **more than 15% lower variance** than independent simulation at the same width. With an uninformative or reversed indicator it has **higher variance** than unguided selection at the same checkpoints. These are finite-width statements for the [specified simulator](protocol.md) and independent multinomial draws. They leave execution time, acceptance decisions, normalized estimates, and the fixed quota control open.

## Three Quantities Close the Recursion

Assume width N, retention `0 < s < 1`, indicator accuracy `0 ≤ a ≤ 1`, and alert multiplier `g ≥ 1`. Fix selection times strictly between start and deadline. Every child uses independent continuation and indicator draws, even when sharing ancestry. Once resolved, a request stays resolved. Let `m = 1/N` and `r = 1 − m`.

At a selection time t write `p = sᵗ`, let X be total mass on unresolved paths, and let M be total mass. Use three scaled moments.

```text
u = E[X²] / p
v = E[XM] / p
d = E[sum of squared masses of unresolved labels] / p
```

Here a label refers to a current slot. Thus `u − d` counts weighted pairs of distinct unresolved slots. The difference `v − u` counts weighted pairs with one resolved and one unresolved slot in a fixed order. Both are nonnegative. At the first selection the slots are independent, so `u = τ = m + rp`, `v = 1`, and `d = m`.

Let B be the indicator that the hidden request is unresolved. The guide b equals g on an alert and one otherwise. Put `cᵢ = E[b | B=i] E[1/b | B=1]`. For a block of further length L let `q = sᴸ`. The [two-child identity](analysis.md#repeated-selection) reduces to

```text
j = d + c₁(u − d) + c₀(v − u)
u′ = r q u + m j
v′ = r v + m j
d′ = m j
```

Indeed, j is `E[μ(b) μ(B/b)] / p`. Before drawing the new indicators, condition on **all** current private states and masses. On the diagonal the guide factors cancel. For distinct slots only the fresh indicator draws factor. This step never assumes independent ancestral states or masses. A further block preserves unresolved status with probability q. Distinct children contribute two such factors to the second moment of X and one to the cross moment. The common child contributes one factor to both. Divide by `pq` to obtain the update. At the deadline with risk P, the variance is `P(u − P)` because the estimate has mean P.

With just one selection, subtracting the direct variance gives exactly

```text
r m p q [p(c₁ − 1) + (1 − p)(c₀ − 1 + q)].
```

## A Limit on Weak Indicators

Always `c₁ ≥ 1`. Also `c₀ = (g − (g−1)a)²/g`. With `g > 1` and `a ≤ √g/(1 + √g)`, both factors are at least one. Thus `j ≥ v` and v stays at least one. Flat has `g = 1`, `v = j = 1`. Induction gives at least the Flat variance under the same schedule. For `g = 4` this covers accuracies through `2/3`.

Flat itself increases variance over Direct for N greater than one and any nonempty schedule. One update starting at τ exceeds the next direct moment `m + rpq` by `mrq(1−p) > 0`. Later updates preserve the excess. For `g > 1` in the weak range, the inequality against Flat is strict as well. At the first draw both off-diagonal terms are positive and at least one factor exceeds one, including at the threshold. An empty schedule or N equal to one gives equality with Direct.

## Reliable Indicators

Now fix `g = 4`, `a = 15/16`, `N ≥ 32`, and `s ≤ 29/32`. Require every block, including the first and last, to last at least eight steps. Then `p,q < 1/2`, `c₁ = 1159/1024`, and `c₀ = 361/1024`.

Suppose `u ≤ τ` and `v ≤ 1`, which hold at the first selection. Since `1 − c₁ ≤ 0` and `c₁ − c₀ > 1/2`, we have

```text
j + q(1 − τ) ≤ c₀ + q + (c₁ − c₀ − q)τ
             ≤ 32655/32768 < 1.
```

The expression increases with q and τ over this range. Substitute `q = 1/2` and `τ = 33/64` for the second bound. Thus `v′ ≤ 1`. Also `u′ − (m + rpq) ≤ m[j + q(1−τ) − 1] < 0`. This proves the induction for any nonempty such schedule.

All three registered schedules end with a selection at step 24. In that last block `q ≤ (29/32)⁸ < 91/200`, `p = q³ < 1/10`, and `τ ≤ 41/320`. The same bound tightens to `3477871/4096000 < 17/20`. The saving in variance therefore exceeds `0.15 P/N`, more than 15% of the direct variance `P(1−P)/N`. The result does not require estimating P online.
