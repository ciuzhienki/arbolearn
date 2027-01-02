# How Much Can an Extra Descendant Tell Us?

## The Two Decisions

The root actor can stop for a payoff s or enter and observe one of M equally likely labels h. The next actor sees h. At that label the actor can take zero or receive a sign Y with mean μ_h in [−1, 1]. All payoffs use the same units. The model exposes a label and fresh signs on request. It never gives the conditional probabilities to the estimator. The table of means is fixed and arbitrary. Labels carry no assumed relation to other rows.

Use the same [reverse KL objective](../factor/semantics.md) at each decision, with equal positive priors and penalty t > 0. For first and second action values a and b, let μ = b − a. Differentiating the objective gives `t(x − 1/2) = μ x(1 − x)` for the second probability x. Strict concavity and the barrier at both ends give the unique solution. Propagate the raw expected payoff.

```text
x(μ) = (1 + μ / (t + √(t² + μ²))) / 2
f(μ) = μ x(μ) = (μ + √(t² + μ²) − t) / 2
value = a + f(μ)
F = mean_h f(μ_h)
root policy = (1 − x(F − s), x(F − s))
root value = s + f(F − s)
```

The greedy and modal choices both enter exactly when F > s under the tie rule. Sampling the policy has a different payoff. This benchmark scores a greedy action against an oracle that continues with the specified conditional policy. It does not score playing an estimated child policy after entry.

## A Width Limit Independent of the Number of Labels

Allow at most n independent signs at each distinct label, even across revisits. Further actions, stopping, and choosing parents can depend on all observations and independent random bits. The estimator Z of F may be any integrable real number. Define

```text
e_n = min over polynomials P of degree at most n of max_{−1 ≤ μ ≤ 1} |f(μ) − P(μ)|.
```

**For every finite M the smallest possible worst absolute bias over tables is exactly `e_n`.** This result concerns `max |E Z − F|`. A small bias can coexist with large sampling error.

- **Upper bound.** Estimate each power μʲ in P by a product of j distinct signs at that label, with the empty product equal to one. Average the resulting estimates over labels. By linearity and conditional independence the bias is at most `e_n`. A uniform sample of labels independent of the signs suffices for the same bias bound.
- **Lower bound.** By [Wu and Yang, Section 2.2, Equation 2.9](https://arxiv.org/pdf/2104.07317#page=15), two laws A and B on μ can match moments through n while their expectations of the continuous function f differ by `2e_n`. Draw a table once with independent rows from A, or once from B. For any specified vector of n signs at a label, its probability given μ is `∏ᵢ (1 + Yᵢ μ)/2`, a polynomial of degree at most n. The whole precomputed sign table has the same distribution in both cases. Reading it adaptively cannot distinguish the laws. Thus Z has the same mean under both, while the means of F differ by `2e_n`. Some fixed table must incur absolute bias at least `e_n`.

The same proof applies to arbitrary known outer masses summing to one. It requires an unrestricted table class. A known parametric predictor linking labels, explicit chance probabilities, or an uncapped stream at a label changes the problem. For the local value function, `e_n` is positive for every finite n since a polynomial square cannot equal `t² + μ²` for t > 0. For k ≥ 1, `e_(2k+1) = e_(2k)`. Subtract μ/2 and symmetrize any polynomial approximation of the remaining even function. The error cannot increase. This argument requires 2k ≥ 1 to retain the linear term. At degree zero the range gives `e₀ = 1/2`. At degree one the best constant approximation to the even part gives `e₁ = d/4`, with d defined below. An odd extra observation can still reduce variance.

## A Sharp Bound for Two or Three Signs

Write `c = √(1 + t²)` and `d = c − t = 1/(c + t)`. The secant `t + d u` lies below `√(t² + u)` for u in [0, 1]. Differentiating gives a maximum gap `d³/4` at `u* = d(c + 3t)/4`. At either endpoint the gap is zero. Taking u = μ² and centering the residual gives

```text
P(μ) = (μ + d μ²) / 2 + b
b = d³/16.
```

The signed errors P − f are +b at 0 and ±1 and −b at ±√u*. Take A with mass 1 − u* at zero and u*/2 at each of ±1. Take B with equal mass at ±√u*. Both have zero first and third moments and second moment u*. The gap in expected f is exactly 2b. This directly proves `e₂ = e₃ = b`. The sample mean and `((Σ Y)² − n)/(n(n−1))` estimate μ and μ² without bias. These formulas use only a count of positive signs.

## An Action Can Still Be Wrong

For n = 2 or 3 only, put s midway between the two expectations of F. Under A and B the **means** of F are s − b and s + b. The realized order of F and s need not follow the mean on a finite table. Let D in [0, 1] be the probability of entering given the data. Greedy regret relative to the better true root action is

```text
R = max(F,s) − s − D(F − s).
```

Under A use `max(F,s) ≥ s`, giving `E R ≥ b E D − Cov(D,F)`. Under B use `max(F,s) ≥ F`, giving `E R ≥ b(1 − E D) − Cov(D,F)`. The two expectations of D are equal by the matching argument. Since f increases over an interval of values of length one, independent table rows give `Var F ≤ 1/(4M)` under either law. Also `Var D ≤ 1/4`. Averaging and bounding both covariances proves

```text
worst expected regret over fixed tables ≥ b/2 − 1/(4√M).
```

At t = 1 and M = 65,536, s is about 0.09911165 and the bound is above 0.00124430. At M = 2 this lower bound is negative and gives no information. The [comparison](protocol.md) uses M = 2 and s = 1/8.

## A Computable Correction at Larger n

Take `K = floor(n/2) ≥ 1`, `ρ = 1/c²` and `z = 1 − μ²`. The binomial series gives positive coefficients

```text
a₁ = 1/(2c)
aⱼ = ρ (2j−3) aⱼ₋₁ / (2j)       for j ≥ 2
√(t² + μ²) = c − Σ_{j≥1} aⱼ zʲ
           = t + d μ² + Σ_{j≥2} aⱼ (z − zʲ).
```

At z = 1 the coefficients sum to d. Each omitted summand in the last expression is nonnegative. The residual through K is bounded by both the secant gap and the coefficient tail. Use

```text
T_K = d − Σ_{j=1}^K aⱼ ≤ a_(K+1) / (1 − ρ)
B_K = min(d³/4, T_K) / 4.
```

For j disjoint pairs of signs take the product of `1 − Yᵢ Yₖ` over the pairs. The expectation is zʲ. Average over all orderings of the observed signs. With S positive signs, a nonzero product requires one sign of each kind in every pair. Each order of a pair is possible and each such pair contributes two. This gives the recurrence

```text
W₀ = 1
W_(j+1) = Wⱼ 4(S−j)(n−S−j) / [(n−2j)(n−2j−1)]
Z_h = [mean(Y) + d (1−W₁) + Σ_{j=2}^K aⱼ (W₁−Wⱼ)] / 2 + B_K.
```

The factor one half on the square root and centering give `|E Z_h − f(μ_h)| ≤ B_K`. At μ = 0 and ±1 the residual vanishes and the bias is +B_K. Thus B_K is the exact worst absolute bias of this estimator. It reaches the smallest possible worst bias for n = 2 or 3 only.

**Why the guarantee changes at four signs.** For K ≥ 2, the residual `R_K(z) = Σ_{j>K} aⱼ (z − zʲ)` is zero at both endpoints. In the interior it is strictly below T_K since each difference is less than one. It is also strictly below the original secant error since the positive second term has been removed. By continuity its maximum is strictly below `min(T_K, d³/4)`. Adding a quarter of that maximum in place of B_K would strictly reduce the worst absolute bias. This observation came after the comparison. The [frozen rule](protocol.md) kept the simpler offset throughout. At t = 1/4 it gives the same B_K from n = 2 through 7.

The recurrence needs O(n) arithmetic and constant extra storage after counting. There is no pairing draw. At n = 2 with opposite signs the empirical Q values are both zero, yet the corrected estimate is `−d/2 + b`. Use it only to estimate the population value. It cannot represent a posterior average of those two Q values.

## Variance, Coverage, and Dependence

Each ratio with a positive previous W and m remaining signs is at most `m/(m−1)`. Over j steps the product is at most `∏_{i=1}^j 2i/(2i−1) ≤ j+1`, using `2i/(2i−1) ≤ (i+1)/i`. Changing one observation affects a fraction 2j/n of orderings. Conditional on its partner, the changed factor differs by at most two and the remaining average product is at most j. Hence the change in Wⱼ is at most 4j²/n.

In twice the estimate, the absolute coefficient of W₁ is `a₁ + T_K` and those of Wⱼ for j ≥ 2 are aⱼ up to K. Moving tail mass to index one only lowers the weighted sum of squared indices. Differentiating the generating series `c(1 − √(1−ρx))` twice and once at x = 1 yields

```text
Σ_{j≥1} j² aⱼ = 1/(2t) + 1/(4t³)
change in Z_h ≤ G/n,     G = 1 + 1/t + 1/(2t³).
```

For a fixed table and independent signs at every label, the variance of the mean of M such estimates is at most `G²/(4Mn)`. Indeed, reveal the Mn signs in order. The successive changes in conditional expectation are orthogonal and each has conditional range at most G/(Mn). For m independent uniform label draws with fresh blocks add `(1 + 2B_K)²/(4m)` to `G²/(4mn)` for variation in the conditional means. Sampling distinct labels uniformly without replacement can only reduce that additional term. Fresh blocks on a revisited label can exceed the per-label cap in the lower bound.

At t = 1/4 the variance bound for two labels with 32 signs each is 5.34765625. Such a loose check cannot establish numerical correctness. The bound describes how variance scales at fixed positive t. The bias bound decreases geometrically at fixed positive t. As t falls toward zero, ρ approaches one and G diverges. These bounds give no uniform rate for a changing penalty such as one proportional to the inverse square root of the sample count. If descendants share the same realized sign, multiplying them gives one even at μ = 0. Shared prefixes are allowed only with fresh independent suffixes for these products. A shared stream across labels can invalidate the variance reduction. Determining n from the observed signs can invalidate the correction.

At the root, `|x′| ≤ 1/(4t)` bounds the mean squared policy error by the entry mean squared error divided by 16t². Bias bounds alone do not pass through the nonlinear root update. At a nonzero true gap g, a greedy error needs absolute estimation error at least |g|, so expected regret is at most the smaller of |g| and the entry mean squared error divided by |g|. Neither bound orders two methods by their bias alone.
