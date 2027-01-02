# Classifying a Noisy Menu with Two Possible Predictions

## One Observation

The three returns are Y = (X₁, X₂, 0). The last action is safe. Each risky action pays −1 or +1. Its chance of paying −1 is (1 + d)/2. Under the main law the two outcomes are independent. A single sign of d applies to all n observations of a problem. We compare d = δ and d = −δ with equal probability, where δ = 1/32. Across observations the draws are independent conditional on that sign.

Let r be the probability of unlike signs within a pair. Independence gives r = (1 − d²)/2. We also use correlated pairs with the same marginals. The probabilities of two negative outcomes, a mixed pair, and two positive outcomes are (1 − r + d)/2, r, and (1 − r − d)/2. All subsequent formulas for mean labels also apply to an observed sample by replacing r and d with its mixed fraction and the excess fraction of double losses over double wins.

For a target distribution define F as its safe probability minus the mean probability of a risky action. Its safe probability is (1 + 2F)/3.

## Two Labels

For K actions and a fixed positive bound B on every within-row return range, use the affine target

```text
Aᵢ = (1 + (Yᵢ − mean(Y)) / B) / K.
```

These entries are nonnegative and sum to one. The expectation of each difference Aᵢ − Aⱼ equals (E Yᵢ − E Yⱼ) / (K B). The same identity holds for empirical means. With B = 2 and K = 3 this gives F = d/6. It holds for any dependence within the row. It requires a common bound across draws of this state. Estimating B separately on each row generally changes the ordering.

For the conventional target use softmax of βY with a common inverse temperature β ≥ 0. Write z = tanh(β/2). In order of the three outcomes above, the safe margins are

```text
2z/(3−z),   −2z²/(3+z²),   −2z/(3+z).
```

For instance the mixed pair assigns safe mass 1/(1 + exp(β) + exp(−β)). Weighting the three margins gives

```text
F = 6 d z / (9 − z²) − 2 z² (12 r − 3 − z²) / ((9 − z²)(3 + z²)).
```

For r > 1/3 and 0 ≤ z ≤ 1, the first term is at most 3 max(0,d) z / 4. The denominator of the second term is at most 32 and its positive numerator is at least 8 z² (3r − 1). Maximizing the resulting quadratic over all nonnegative z gives

```text
F ≤ 9 max(0,d)² / (16 (3r − 1)).
```

This includes both uniform and greedy labels. For independent pairs with 0 < d ≤ 1/8 the bound is at most (72/61) d². Substituting z = 3d/2 in the exact expression gives F = d²/2 + O(d⁴). Thus the best safe margin has quadratic order as d tends to zero. The constant in the bound can be loose. The affine margin shrinks linearly. Both targets can have the right order. A margin bound alone says little about decisions.

For negative β replace (d,z) by (−d,−z) without changing F. A bound valid for both signs of β uses d² in place of max(0,d)². Using max(0,d) for negative β can fail when d < 0.

## A Finite Model

The complete set of available logits is (0, 0, u) with u either +h or −h, h = 3/8. Pick the code with lower total cross entropy and choose the negative code at an exact loss tie. Deploy the largest logit. The code always distinguishes safe from risky. The two risky actions have identical expected rewards, so use the first one on a tie. There is no stochastic optimizer.

Put f(u) = log(2 + exp(u)). At safe label mass s, the loss is f(u) − u s. The positive code wins exactly when

```text
F > θ = (3 (f(h) − f(−h)) / (2h) − 1) / 2.
```

[Integer checks](certificate.py) prove 0.002573 < θ < 0.002575. To check either side, compare exp(4h(θ + 1/2)/3) with x(x + 2)/(2x + 1), where x = exp(h). Each argument of exp lies in (0,1). Sum terms through degree 12 and bound the rest by the degree 13 term divided by 1 minus the argument over 14.

For the positive sign of d, d/6 exceeds the upper threshold and the quadratic bound is below the lower threshold. For the negative sign both targets select risk. This is a separation in the population optimum of a **specified two-code class**. A network free to select any real logit can resolve a much smaller positive gap.

### Dependence on the Output Codes

For the population separation we need the largest conventional margin on the positive law to be at most θ(h), with θ(h) < δ/6. The output restriction sets that threshold. Put g(h) = f(h) − f(−h). For x = exp(h) > 1,

```text
g″(h) = 2x ((2+x)⁻² − (1+2x)⁻²) > 0.
```

Since g(0) = 0, the slope g(h)/h is strictly increasing for h > 0. So is θ(h) = 3g(h)/(4h) − 1/2. Near zero θ(h) = h²/54 + O(h⁴). At h = 0 the codes would coincide.

The [endpoint checks](test_affine.py) use the same bounds on exp as above. For **1/4 ≤ h ≤ 1/2**, we have 0.001150 < θ(h) < 0.004536. The population bound 9δ²/(8(1 − 3δ²)) is below 0.001103, and δ/6 exceeds 0.005208. This interval suffices for separation. It gives no uniform finite-sample accuracy claim.

At **h = 1/8**, θ(h) < 0.000290. With z = 3/64 the ordinary three-class margin on the positive law exceeds 0.000490, and on the negative law it is negative. Both decisions recover at the same fixed β. These checks probe sensitivity to h after the original calculation. They leave the comparison at h = 3/8 unchanged.

## Finite Samples and the Strongest Direct Control

Let a, c, b count double losses, mixed pairs, and double wins. Set T = a − b and use d = T/n and r = c/n in the margin formulas. Under the two possible signs, the likelihood ratio in favor of the positive sign is (33/31) raised to 2T. Given either sign a mistake costs δ in expected return. Choosing safe precisely when T > 0 achieves the largest possible balanced accuracy from these observations. An equal number of wins and losses gives no evidence either way.

Several inexpensive procedures attain this bound.

- Pool the two risky actions and compare their mean with zero. This is an integer sign check.
- Fit the pooled mean by squared loss to either of two symmetric action gaps. The positive and negative gap codes have equal squared magnitude, so only the sign matters.
- Collapse the known equivalent risky actions to their row average before applying **binary** softmax. Its safe margin over the single risky class averages to (T/n) tanh(β/2). A symmetric binary logit pair has threshold zero. Every fixed β > 0 achieves the direct result in exact arithmetic.

For the three-class affine target the decision threshold is T > 6nθ. The two rational bounds on θ give the same integer cutoff at each reported n. At n = 1, 8, 32 the smallest winning T is one, just as for the pooled decision. At n = 128, 512, 1,024 it is 2, 8, 16 respectively, so the affine decision loses accuracy against pooling.

To upper bound three-class softmax even with an inverse temperature selected from the observed sample, put C = 0.002572. For every positive T satisfying

```text
c > n/3    and    9 T² ≤ 16 n (3c − n) C
```

the quadratic bound guarantees a risky decision for β ≥ 0. On this event d > 0 and r > 1/3. For β < 0 both terms contributing to F are negative, so the decision remains risky. The bound on accuracy therefore covers **one real β shared across the n rows**, including limiting temperatures. Its selection may inspect all the observations and use independent randomness. It receives no extra evidence about the hidden sign. A different β on every row or a rescaled label falls outside this guarantee.

A rule cannot outperform the direct decision elsewhere in conditional expected accuracy. Subtract half the probability difference between the two laws on these unavoidable errors from the direct accuracy. This gives `soft_upper`. At n = 1 and 8 the excluded event is empty. The upper bound alone then proves no gain. The separately calculated `soft_grid` is the best accuracy among 15 settings, each fixed before sampling. The difference between those columns need not be attainable.

The exact calculation weights each triple (a,c,b) by its multinomial coefficient times 33² raised to a, (2 × 33 × 31) raised to c, and 31² raised to b. Divide by 64 raised to 2n. Swap a and b for the other sign. The [integer calculation](certificate.py) tests the inequality directly at each feasible positive count until it first fails. The separate [floating-point calculation](counts.py) takes an integer square root for the cutoff, conditions on c and uses binomial tails to check the results. The [small exhaustive test](test_affine.py) optimizes both code losses directly over ordered sequences.

## Rescaling the Small Signal

Consider the stronger label

```text
H = U + (softmax(βY) − U) / (2β),   U = (1/3, 1/3, 1/3).
```

For every score vector of range at most two the smallest softmax entry is at least exp(−2β)/3. Since exp(−2β) ≥ 1 − 2β, H is a distribution. The derivative at β = 0 gives the affine label in the limit. The [implementation](family.py) uses `expm1` before subtracting the mean.

For one softmax entry pᵢ the second derivative equals pᵢ times the difference between its squared centered score and the score variance under p. The squared centered score lies in [0,4]. The variance is at most one by bounding the mean squared distance from the midpoint of the range. The magnitude is therefore at most four. Taylor's formula bounds the difference between each H entry and A by β and their margin difference by 2β. Use β = 2⁻²⁰. For every reported n, even the two integer counts nearest the decision boundary are farther than this from θ.

Rounding each completed label to nearest `f32` changes each coordinate by at most ε = 2⁻²⁵. Normalizing the summed labels before comparing the two losses changes the margin by at most 6ε/(1 − 3ε). This is below 0.00000018, leaving room between C and θ. Both population decisions on 1/4 ≤ h ≤ 1/2 survive this error.

For the six reported sample sizes a narrower interval **0.37495 ≤ h ≤ 0.376** preserves the same integer decisions for A and H and the same exclusion bound for ordinary softmax. The endpoint checks give 0.002573 < θ(h) < 0.002588. At every n the nearest T/(6n) on either side lies farther from this entire interval than 2β plus the rounding bound. Also C plus the rounding bound is below 0.002573. These checks assume exact aggregation and loss comparison after rounding the completed labels. They provide no guarantee for finite optimizer steps, device arithmetic, or rounding the intermediate softmax before rescaling. The floating calculation also rejects an amplified threshold within 10⁻⁶ of an integer T as a numerical precaution.

There is a different precision failure if a program stores only the final expected distribution. Take δ = 2⁻¹⁴ with independent outcomes and the positive sign. Even the largest possible positive softmax margin is below 5 × 10⁻⁹. The safe and risky probabilities at that upper margin round to the same single precision value as 1/3. Smaller positive margins also round to that value, and a negative margin cannot become strictly positive by common monotone rounding. The affine probabilities remain distinct. This example concerns rounding **after** averaging. It does not describe storing individual training rows.
