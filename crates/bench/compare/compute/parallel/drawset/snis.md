# Prior Proposals at the Same Expected Row Count

Use the prior p to draw positions independently with replacement. Pay for each distinct successor once. Retain every multiplicity Cᵢ in the label

```text
Yᵢ = Cᵢ vᵢ / Σⱼ Cⱼ vⱼ,      πᵢ = pᵢ vᵢ / Σⱼ pⱼ vⱼ.
```

This is self-normalized importance sampling (SNIS). The label is biased in general. It can also supply one scored action sampled from Y. Repeated draws from the same Y share a random distribution. They do not satisfy the contract for K independent samples from π.

## Budget and Action Quality

With r proposals the expected distinct cost is `c(r) = n − Σᵢ (1 − pᵢ)ʳ`. For n > 1 and 1 ≤ B < n take the largest m with c(m) ≤ B. Use m+1 proposals with probability `γ = (B − c(m)) / (c(m+1) − c(m))`, otherwise m. Choose the count before observing the proposals. The increments of c decrease, so linear interpolation between integers gives a concave function. Jensen's inequality shows this mixture uses the fewest expected proposals among independent counts reaching B. The expected number of proposals can be huge. Include generation, storage, packing, and repeated-label work in any time comparison. The cost equality concerns only distinct rows.

For B = n > 1 no finite count suffices. Report the dense limit separately. One action always needs just one draw. The [implementation](snis.py) works with the exact rational missing mass n − B. It encloses powers of each miss probability by repeated squaring with directed decimal rounding, then searches by binary digits in O(n log m) operations. Exact integer powers are restricted to small operands. An unresolved boundary raises an error after 256 digits of precision.

If v never decreases as raw Q increases, the mean action score increases weakly from the prior value to the full teacher value. To prove this, fix r ≥ 2 positions with multipliers w and total T. Delete one position uniformly and renormalize. Relative to the distribution before deletion, the average probability ratio at position i is

```text
(T/r) Σⱼ≠ᵢ 1/(T − wⱼ).
```

This decreases with wᵢ, so its covariance with Q under the original weights is at most zero. Averaging over the positions gives the comparison between r−1 and r proposals. Bounded convergence gives the limit. The claim survives monotone rounding and concerns model scores.

With m = 1 the single proposal has zero gain. To preserve very small γ, multiply the two-draw gain by γ directly. A pair of different labels i and j has probability 2pᵢpⱼ. Subtract its arithmetic mean score from its weighted mean. With Q in the original model units the resulting lift is

```text
γ Σᵢ>ⱼ pᵢ pⱼ (vᵢ − vⱼ)(Qᵢ − Qⱼ) / (vᵢ + vⱼ).
```

## Integrate Out Every Count

Write aᵢ = vᵢ/min(v) and let eᵢ denote unit vector i. For t ≥ 0 set

```text
uᵢ(t) = pᵢ aᵢ exp(−t aᵢ)
f(t)  = Σᵢ pᵢ exp(−t aᵢ)
b(t)  = Σᵢ uᵢ(t) (eᵢ − π)
d(t)  = Σᵢ uᵢ(t) aᵢ ‖eᵢ − π‖².
```

For each r in {m, m+1}, all integrals below run from zero to infinity.

```text
E Y          = r ∫ f^(r−1) u dt
E(Y − π)     = r ∫ f^(r−1) b dt
E ‖Y − π‖²   = r ∫ t [f^(r−1) d + (r−1) f^(r−2) ‖b‖²] dt.
```

Use the Laplace integrals of 1/T and 1/T² with T now the sum of scaled multipliers. In the squared numerator there are r diagonal terms and r(r−1) ordered cross terms. Independence supplies the remaining factors of f. Omit the cross term when r = 1. Mix the integrals before squaring the bias. Centering avoids subtracting two large second moments.

## Numerical Check

Use t = exp(z)/m, taking z = j/5 for j from −250 through 20. For any realized list, its mean and squared-error integrands are nonnegative multiples of unit-integral kernels `g(z) = (d exp(z))^s exp(−d exp(z))` with s = 1 or 2 and `1 ≤ d = T/m ≤ 6000`. Here the multiplier ratio is at most 3000.

With step h = 1/5 and angle A = 1.35, the infinite trapezoid error is at most `2 sec(A)^s / (exp(2π A/h) − 1)`. Indeed, sum copies of the kernel at spacing h. The integral gives its constant Fourier term after multiplication by h. Shifting the contour by ±A bounds each nonzero harmonic k by `sec(A)^s exp(−2π |k| A/h)`, since the shifted absolute integral is `sec(A)^s` and both ends decay. Sum the geometric series. The omitted left tail is at most `h (6000 exp(−50))^s / (exp(sh) − 1)`. The decreasing right tail is bounded by its integral from z = 4, at most `(1 + exp(4)) exp(−exp(4))`. Combined relative integration errors for the mean coordinates and MSE are below 5 × 10⁻¹⁸ and 1.6 × 10⁻¹⁷ respectively in exact arithmetic.

The bias vector has absolute integration error at most ε √MSE, where ε = 5 × 10⁻¹⁸. Indeed, each list contributes the first kernel times Y − π. Apply the triangle inequality and bound the mean norm by its root mean square. Thus the error of `bias2` is at most `2 ε √(bias2 × MSE) + ε² MSE` using the true moments.

These bounds exclude floating point rounding. Very small coordinates may round to zero and relative bias error can be large near zero. The calculation centers small differences before integration. If every term of f vanishes in floating arithmetic, it computes log f from shifted log weights.

Run `python3 -BS test_snis.py -v` here. The [tests](test_snis.py) compare the mean coordinates, MSE, squared bias, and lift against 48 small enumerations within 13 decimal places. An independent 80-digit binomial recursion checks the mix, MSE, squared bias, and signed lift at over 46 trillion proposals to relative tolerance 2 × 10⁻¹². A budget of 1 + 10⁻²⁰ also tests a positive lift of 5 × 10⁻²¹.

## Interface

`snis(prior, multipliers, q, budget)` takes positive integer priors, positive multipliers, and integer scores in billionths. Supply `vᵢ = roundEven(2²⁴ exp(β qᵢ / 10⁹))` for the desired β. Use a `Fraction` budget when the distinction from full cost would disappear in a float. The result gives `m`, `mix` (γ), `queries` (B as a float), `mean`, `bias2`, `mse`, and `lift` relative to p in original q/10⁹ units. In the dense limit `dense_limit` is true and m and mix are `None`. Keep the exact input budget for reproduction. For comparisons with the [prefix controls](baselines.md), use the same rational budget and distinguish this raw lift from the β-scaled lift in effective score units.
