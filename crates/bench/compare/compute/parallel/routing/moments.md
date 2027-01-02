# Why Fixing the Number of Model Calls Changes the Update

## Two Different Targets

For one decision, draw n independent action labels aᵢ from p. Each of B slots chooses a uniform index and asks for an independent return R in [0, 1] at that label. Condition on the labels but draw fresh assignments. Write

`m = B/n`, `Y = L(R − 1/2)`, `x(a) = E[Y | a]` and `y(a) = E[Y² | a]`.

Assume L > 0 and m > h = L/2. Multiply `1 + Y/m` into the chosen label's weight. Each weight W starts at one. The lower bound on m makes every factor positive. If no slots visit a label, its final weight is one. All assignments precede all model replies. The result fits a length B vector of indices and returns with a segmented reduction. No policy update changes these requests.

With independent Poisson(m) counts, the expected product at a label is `exp(x)`. This follows by summing the Poisson probabilities times `(1 + x/m)ᵏ`. Related [Poisson estimators](https://arxiv.org/pdf/0710.4245#page=11) use positive random weights in filtering. The [residual ratio implementation in Tungsten](https://github.com/tunabrain/tungsten/blob/master/src/core/grids/VdbGrid.cpp#L328-L357) uses a product with a control in a volume renderer. Their problems have different output laws.

Condition those independent counts on a total of B. For counts k summing to B their probability becomes `B! / (nᴮ ∏ kᵢ!)`. This is exactly the distribution of the assignments above. The expectation of each product changes. The labels also become statistically dependent through their weights.

Let f be any bounded measurement of an action with values in [0, 1]. The score of **one request** is `X = Σ Wᵢ f(aᵢ) / Σ Wᵢ`. The score after **pooling** an increasing number of independent requests at one state converges almost surely to `E[W f] / E[W]` by the strong law. Averaging the normalized scores instead converges to E[X]. In a learning problem, pooling unnormalized targets also gives different states different total influence. Even the correct label for every state need not produce the best fitted policy.

## Exact Moments

For two different labels, a single slot multiplies at most one weight. Taking expectations over the slot and then the product over slots gives

```text
A(x)     = E[W | a]               = (1 + x/B)ᴮ
U(x,y)   = E[W² | a]              = (1 + 2x/B + n y/B²)ᴮ
J(x,x′)  = E[Wᵢ Wⱼ | aᵢ,aⱼ]      = (1 + (x+x′)/B)ᴮ
J/(AA′)  = (1 − zz′)ᴮ,     z       = x/(B+x).
```

The conditional covariance is negative for means on the same side of 1/2 and positive for opposite sides. It vanishes when one mean is 1/2. Reusing the same rollout in several slots changes even A. For example, two factors evaluated on the very same random return have expected product `(1 + x/m)² + Var(Y | a)/m²`.

Define Z = Eₚ[A], ν(da) = p(da)A/Z and `Dᵤ = Σ Wᵢ u(aᵢ) / (n Z)`. The binomial expansion gives an exact variance for any bounded real u.

```text
Var Dᵤ = (Eₚ[U u²]/Z² − ν(u)²) / n
       + (1 − 1/n) Σₖ₌₁…ᴮ (−1)ᵏ binom(B,k) ν(u zᵏ)².
```

The first term of the sum is zero or negative. For |u| ≤ 1, the total of the positive terms before multiplying by `1 − 1/n` is at most `cosh(B(h/(B−h))²) − 1`. Use `binom(B,k) ≤ Bᵏ/k!` and sum the even powers. This bound is O(B⁻²) for fixed L. It can be loose at small budgets.

## Pooling and Approximation

The desired distribution π weights p by exp(x). The multiplier A is increasing in q and depends only on its mean. Consequently any strict ordering survives in the **expected weight per proposal**. This includes comparisons between deterministic and noisy actions. The prior can still put most of its mass on bad actions. Fixed has this order property too, with A evaluated at capacity m instead of B. Series has expectation proportional to the degree m Taylor sum at `Lq`, since each product of k distinct returns has mean qᵏ.

The multiplier A/exp(x) lies in [exp(−d), 1], where `d = −h − B log(1 − h/B)`. Differentiate its log to find the maximum at zero and the minimum at −h. Normalizing the two distributions gives

`|ν(f) − π(f)| ≤ tanh(d/4).`

For a proof, let the multiplier have mean s under π and let a = exp(−d). Bound its positive excess above s by the chord on [a, 1]. Dividing by s gives `(1−s)(s−a)/(s(1−a))`, largest at `s = √a`. For fixed L the error is O(1/B). A small error in this bound does not imply a useful chance of proposing a rare action.

Let `a² = Var D_{f−ν(f)}` and `b² = Var D₁`. Since `X − ν(f) = D_{f−ν(f)} − (D₁−1)(X−ν(f))` and the absolute score error is at most one, the root mean square error around ν(f) is at most a + b. Taking expectations and applying Cauchy--Schwarz bounds the absolute bias by b(a + b).

## Leading Error of One Request

Fix m and L as B grows through multiples of m. Put `Z₀ = Eₚ[exp(x)]`, `τ = π(f)`, `g = f − τ` and `C(u) = Eₚ[exp(2x + y/m) u] / Z₀²`. Then

```text
B Var(X)    → m C(g²) − π(gx)²
B(E[X] − τ) → −π(g (x−π(x))²)/2 − m C(g).
```

Here is a derivation that keeps the random denominator. Use `M = Σ Wᵢ gᵢ / (n Z₀)` and `D = Σ Wᵢ / (n Z₀) − 1`. Uniformly for bounded t, `(1+t/B)ᴮ = exp(t)(1−t²/(2B)) + O(B⁻²)`. For a single squared weight the leading term is exp(2x+y/m). Separate equal and unequal indices in the second moments. The equal-index frequency is 1/n = m/B. Use π(g) = 0 and the expansion of J to obtain

```text
B E[M]   → −π(gx²)/2
B E[M²]  → m C(g²) − π(gx)²
B E[DM]  → m C(g) − π(x) π(gx).
```

To justify the remainder, both M and D have fourth moment O(B⁻²). Expand four factors using centered individual variables `Wᵢ gᵢ/Z₀` or `Wᵢ/Z₀ − 1`, centered under the limiting weight law. For any multiplicities rⱼ on distinct indices, the conditional joint moment of the weights is

`(1 + Σⱼ E[(1+Yⱼ/m)ʳʲ − 1 | aⱼ] / n)ᴮ.`

For four distinct indices the constant and 1/B terms of the expansion after centering cancel. Each monomial in the first correction involves at most two indices, leaving at least one untouched centered factor of integral zero. With three distinct indices the constant term vanishes for the same reason. Such tuples have frequency O(1/B). Those with at most two indices have frequency O(B⁻²) and bounded moments. The finite expansions are uniform because m, L and the multiplicities are fixed.

Now `X−τ = M−DM+D²(X−τ)` and `|X−τ| ≤ |M| + |D|`. Hölder's inequality makes both the remainder in the expectation and the difference between E[(X−τ)²] and E[M²] of order O(B⁻³ᐟ²). The squared bias is lower order. This proves the limits. The [independent tests](test_audit.py) check the collision coefficients and cancellations on finite rational examples.

For Bernoulli returns y = h² everywhere. Only the factor `m exp(h²/m)` in the leading variance depends on m. Its unconstrained minimum is h². This also minimizes an upper envelope for the other return laws since y ≤ h². At L = 2, m = 1 would permit zero weights. The screen uses m = 2. A noiseless constant return of 1/2 leaves all products equal. Shifting it to one keeps the same target policy but gives weights `(1+h/m)ᵏ` for random counts k, adding avoidable noise. Fixed gives equal weights on both laws.

## One Decision Can Reverse the Order

On Noise let r of the n labels lie in the upper region of prior mass p. Their weights equal one. The fraction `r/(r+S)` is convex in the sum S of the other weights for r > 0. With `A = (1 − L/(8B))ᴮ`, its conditional expectation is at least `r/(r+(n−r)A)`. This also holds at r = 0. Subtract r/n, bound the denominator by n² and average over the binomial count. Expected upper mass exceeds the prior by at least `(1−A)p(1−p)(1−1/n)`.

On Reverse at B = 4, n = L = 2, one good and one bad proposal leave the good label's weight W random and the other weight one. Each slot contributes 1, 1/2 or 3/2 to W with probabilities 1/2, 19/80 and 21/80. Its expected weight exceeds one. Yet concavity of `w/(1+w)` penalizes its variability. The [independent enumeration](audit.py) integrates over both the proposals and the slots. It gives 0.475436 for the expected upper mass of one decision and 0.512420 after pooling. A rule that preserves order after pooling can still lose expected return to direct sampling.
