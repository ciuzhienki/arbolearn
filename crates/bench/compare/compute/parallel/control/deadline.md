# A Control from Pairs of Independent Requests

For the [hidden deadline](../twisting/protocol.md), an algebraic cancellation gives a control without extra trajectories. It relies on a constant retention probability over equal blocks, permanent resolution, and symmetric independent indicator errors. The [conditional branch construction](README.md) has different assumptions.

## An Observable Zero

Take N independent complete trajectories from the original simulator, with `N ≥ 2`. Use three binary alerts Y at successive block ends and a terminal failure F at the fourth. Each trajectory has the same unknown block retention u and accuracy a. Put `ρ = 2a − 1` and `p = u⁴`. These parameters enter only the proof.

```text
Zₜ = 2Yₜ − 1
A = Y₁ − Y₂
D = Y₂ − Y₃
C(i,j) = Dᵢ (Z₁ᵢ + Z₃ⱼ) − 2 Aᵢ Fⱼ Z₁ⱼ
C = sum of C(i,j) over i ≠ j, divided by N(N−1)
```

An unresolved request at block t has probability `uᵗ`. Thus `EA = ρu(1−u)` and `ED = u EA`. The private indicators can change from unresolved to resolved only once. A change between the second and third blocks implies the first private indicator was unresolved. Independent sensor errors therefore give `E[D Z₁] = ρ ED`. Similarly `E[F Z₁] = ρ p` and `E[Z₃] = ρ(2u³−1)`. Independence across distinct requests yields

```text
E[C] = ED × ρ(2u³−1) + ρ ED − 2 EA × ρ p = 0.
```

The [one-pass sum](control.py) uses products of sums and removes every diagonal term. Its arithmetic is linear in N with constant accumulator count. It reuses recorded indicators and outcomes. Pairing clones or retaining diagonal terms can spoil the cancellation. For cross-fitting, both members of every pair must be held out together.

## How Much Can It Help?

For `0 < u < 1`, conditioning on `Fᵢ = 1` gives `E[C(i,j) | Fᵢ = 1] = 0`. All three private indicators were unresolved. Conditioning on `Fⱼ = 1` gives `2ρ(ED−EA) = −2ρ²u(1−u)²`. All other trajectories are independent. Thus the covariance of the ordinary failure mean with C is `−K/N` for `K = 2pρ²u(1−u)²`. Add a positive multiple of C to the ordinary mean. Sufficiently small coefficients reduce variance even for a reversed indicator. As accuracy approaches one half K vanishes while the variance of C stays positive. No positive coefficient works uniformly.

For an exact ceiling, symmetrize C(i,j) into a kernel h. Write `g(x) = E[h(x,X′)]` for an independent trajectory X′. Let `V₁ = Var(g(X))` and `V₂ = Var(h(X,X′) − g(X) − g(X′))`. The remainder has zero conditional mean given either input. Consequently two remainders sharing just one trajectory have covariance zero. Expanding this [order-two statistic](https://doi.org/10.1214/aoms/1177730196) gives

```text
N Var(C) = L = 4V₁ + 2V₂/(N−1)
N Var(ordinary mean + λ C) = p(1−p) − 2λK + λ²L.
```

If L is positive, the largest fractional variance saving at fixed sample count is `K²/[p(1−p)L]`. For perfect indicators and `u = 1/2`, exact summation gives `V₁ = 5/1024`, `V₂ = 27/512`, and `K = 1/64`. The ceiling is `1/30` at width two, `8/51` at width 16, and approaches `16/75`. An independent pilot's coefficient error adds `L E[(λ − K/L)²]` to the scaled variance. Charge that pilot and the summation. No coefficient was fitted.

## Opportunity on the Specified Deadline

Use the four [retention rates](../twisting/protocol.md), `u = s⁸` and `a = 15/16`. The first column gives `256 × s`. The last two give the ideal percentage savings from pairing at widths 32 and 128, using a separate optimal coefficient per cell. The [exact enumerations](test_control.py) require no collection or fitting.

| Retention Numerator | First Information | Second Information | Third Information | Pairs at 32 | Pairs at 128 |
|---|---|---|---|---|---|
| 220 | 1.36% | 4.59% | 15.42% | 0.1353% | 0.1362% |
| 224 | 2.02% | 5.87% | 17.08% | 0.2610% | 0.2632% |
| 228 | 2.91% | 7.35% | 18.57% | 0.4763% | 0.4820% |
| 232 | 4.10% | 9.01% | 19.80% | 0.8095% | 0.8244% |

For fractional savings R, the added cost relative to independent simulation must stay below `R/(1−R)` to improve variance times work. Even the best cell allows under 0.84% for computing the contrast and estimating its coefficient. Defer pair trials until both the structure and this cost margin are credible. The identity requires independent complete paths. It cannot justify pairing descendants after copying a shared ancestor.

The first three percentages measure information available to a [conditional branch](README.md#how-much-can-be-saved) from the preceding checkpoint. Write `rⱼ = Uⱼ/[p(1−p)]` for the information fraction in alert j. The prefix remains active with probability `uʲ⁻¹`. On an active prefix the alert has probability `w = au + (1−a)(1−u)`. Its covariance with the new hidden bit is `ρu(1−u)`. For a binary alert, the conditional expectation of this bit is affine in the alert. Its variance is the squared covariance divided by `w(1−w)`. Multiply by the active probability and the squared remaining survival probability to get

```text
rⱼ = ρ² u^(5−j) (1−u)² / [w(1−w)(1−u⁴)].
```

One independent sibling costs eight of 32 steps. Even an ideal predictor saves at most half the corresponding information. Breaking even needs 40% information. The best cell permits a sibling cost below `r₃/(2−r₃)`, about 11% of a path, to improve on independent simulation. One sibling at each alert saves at most 16.46% against the required 42.86%.

For **any fixed counts** totaling two or more siblings per path, the three information fractions sum to less than one third. Even unlimited siblings cannot save that much variance. Extra work of at least half a path requires at least one third. This comparison counts transitions with divisible budgets and no overhead. [Selective branching](gate.md) changes which prefixes pay for a sibling.

## Where the Identity Fails

With block-dependent survival probabilities, let `pₜ` be the probability of remaining unresolved after block t. Under the same independent sensor model,

```text
E[C] = 2ρ² [p₃(p₂−p₃) − p₄(p₁−p₂)].
```

For retentions `(1/2, 1/2, 1/2, 1/4)` and perfect sensors this is `1/64`. With constant retention but a single shared error bit per trajectory, the mean instead becomes `(1−ρ²)(u²−u³)`. At `u = 1/2` and `a = 3/4` it is `3/32`. Both cases shift the adjusted estimate by λ times that mean.

At `a = 1/2` with independent errors, the alerts give no information on u. The terminal observations still identify p. Conditional on the number of failures, their order and the alerts are independent of p. Conditioning an unbiased estimator on the count cannot increase variance. Its conditional mean must equal the ordinary failure fraction because their difference has zero expectation for every p in the open unit interval. Dividing the binomial expansion by `(1−p)ᴺ` gives a polynomial in `p/(1−p)` with every coefficient zero. Hence no estimator unbiased for every p can improve on the ordinary mean using just these observations in this case.
