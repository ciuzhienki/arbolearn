# How Much Structure Can Three Observations Reveal?

## A Price Turns Forecast Error Into Lost Return

Use the [terminal contract](protocol.md). Conditional on the five observations, write g for the conditional mean of the next sign. The uncertain contract has value p = (1 + g)/2. A decision that accepts it when the uniform price is below b earns

```text
p b + (1 − b²)/2.
```

The best threshold is p. The loss is `(b − p)²/2`, or `(ĝ − g)²/8` when the forecast ĝ lies in [−1, 1] and b = (1 + ĝ)/2. The exact decision boundary matters. A positive rescaling can preserve the sign of a forecast and still reduce return.

Every earlier action has the same information in this model. The learner knows its chosen action and observes its outcome, so can recover the sign U without error. Choosing a different action changes the encoding of the observation but leaves the conditional law of U unchanged. This property would fail if an action concealed its outcome, changed future evidence, or gave access to an extra observation.

## Hidden Signs and a Single Scalar

In law H let the initial hidden sign be uniform. Write `Zₜ₊₁ = Zₜ Dₜ` and `Uₜ = Zₜ Eₜ` for independent random signs D and E with means ρ and r respectively. The hidden signs are persistent but can reverse. Each episode has its own fresh initial sign and noises.

Starting with g = 0, predict U from the preceding signs. After observing u, update the mean for the following decision by

```text
g ← (ρg + a u)/(1 + g u)       with a = ρr².
```

Indeed, if m is the prior mean of Z, then g = rm. Bayes' rule gives a posterior mean `(m + ru)/(1 + rmu)` for Z. Multiply by ρr to predict the next observation. Thus the recurrence uses one changing scalar. The two constants can be fixed for the episode. Only the current sign and the old scalar are needed. At a fitted r² of one, use ρu even if the preceding state would assign this observation zero probability.

This calculation assumes a specific law. [Stochastic models of evidence accumulation](https://arxiv.org/abs/1505.04195) derive nonlinear discounting for changing alternatives. [Inference of the change rate](https://arxiv.org/abs/1607.08318) examines uncertainty in volatility. Here we estimate parameters once from independent records. Keeping a posterior distribution over possible transition rates would require separate cost accounting.

## Two Observable Alternatives

Write q = r². For time separation k ≥ 1 the correlation of observed signs is `qρᵏ`. Let a = qρ and b = qρ². All odd moments vanish by sign symmetry. When a > 0 the hidden family therefore gives ρ = b/a and q = a²/b. If a = 0, a vanishing persistence and a vanishing measurement signal can give identical observations. Near zero, even small errors in the two moments can destabilize their ratios. [Research on identification in hidden models](https://arxiv.org/abs/2106.12936) and [the boundary near independent observations](https://jmlr.org/papers/v26/24-2230.html) considers more general families.

Estimating these two moments identifies the parameters **within H**. It does not identify the family. For signs x, y, z the three-step law is

```text
P(x,y,z) = (1 + axy + ayz + bxz)/8.
```

### Pair Uses Two Observations

Generate a fair first sign. After x predict ax. After x and y predict `(a y + b x)/(1 + a x y)`, using only the last two signs thereafter. This is the conditional mean from the displayed three-step law. It leaves the pair distribution unchanged, so every consecutive triple agrees with H. Pair is a valid process with no hidden sign.

The forecast is also linear in the two observed signs. Its coefficients on the newer and older signs respectively are

```text
a(1 − b)/(1 − a²),     (b − a²)/(1 − a²).
```

### Linear Uses the Whole Prefix

For the hidden family H, the best affine predictor of the next sign has a scalar recurrence. Set g = 0 and P = q. For each observation u update as follows.

```text
K = P/(P + 1 − q)
g ← ρ ((1 − K)g + K u)
P ← ρ² P(1 − K) + q(1 − ρ²).
```

To derive it, let X = rZ. Its one-step innovation `Xₜ₊₁ − ρXₜ` has variance `q(1 − ρ²)` and is orthogonal to the past and current observations. The measurement noise U − X is orthogonal to X and earlier observations and has variance 1 − q. If g is the least-squares prediction of X and P its error variance, the observation residual u − g has variance P + 1 − q and covariance P with X − g. Project onto that residual and propagate one step. This proves the recurrence by induction. Symmetry makes the intercept zero.

For ρ and q in [0, 1], P remains nonnegative and K lies in [0, 1] whenever defined. With q = 1 take K = 1. The forecast is ρ times a convex combination, always in [−ρ, ρ]. Thus the optimal affine forecast needs no clipping.

Now **generate** the next sign from this linear conditional mean. Its two probabilities are (1 ± g)/2. This gives a different law, Linear. Suppose all second moments of earlier observations match H. Under Linear the correlation of any earlier observation with the new one is its correlation with g. Under H the affine projection errors are orthogonal to all earlier observations, so the correlation is identical. Each new sign has square one. Induction gives every pairwise moment at every separation. Both processes are symmetric under sign reversal, so every three-sign marginal agrees too, even at nonconsecutive times. Higher moments under Linear can still change across time.

The distinction matters for history lengths. An unlimited number of independent records of three consecutive signs cannot resolve either alternative against H. Nonconsecutive observations at fixed positions can distinguish Pair through lag three. Even those triples agree between H and Linear. Overlapping windows from the same episode, or positions chosen in response to other outcomes, can provide different information.

## What First Changes at Four Steps?

Let Γ be the expectation of the product of the four signs. Under H, `Γ = a²`. The lag-three correlation is `b²/a` for positive a. Expand the fourth conditional mean of Pair with its two coefficients above. If D denotes H's lag-three correlation minus Pair's, this gives

```text
D = (b − a²)²/[a(1 − a²)]
Γ_Pair − Γ_H = a D.
```

For Linear the lag-three correlation already agrees. The covariance matrix of the first three signs has rows (1,a,b), (a,1,a), and (b,a,1). The affine projection for the fourth sign has right-hand side `(b²/a,b,a)`. To obtain Γ, take its inner product with (a,b,a) after multiplying by the inverse covariance matrix. Equivalently solve first for the vector corresponding to (a,b,a). Its outer entries are `a(1−b)/(1+b−2a²)` and its middle entry is `(b+b²−2a²)/(1+b−2a²)`. This yields

```text
Γ_Linear − Γ_H = 2(b − a²)²/(1 + b − 2a²).
```

A four-sign probability is the expectation of `product_i (1 + uᵢUᵢ)/16`. The variation distance between H and Linear is thus half their absolute difference in Γ. Against Pair the probability difference is `D u₁u₄(1 − a u₂u₃)/16`. Its variation distance is D/2. With a = 0 all three laws agree. When a > 0 and b > a², four observations distinguish H, Pair, and Linear in distribution. A single record need not make the choice reliable.

This is a result about the three named mechanisms. For example, start a new process with the first three signs of H in distribution, then use H's next-sign rule conditioned on only the last three signs. Every consecutive four-sign record has the distribution under H. After five positive signs the next prediction nevertheless differs when 0 < ρ < 1 and 0 < q < 1. The positive-sign update is strictly increasing and sends zero to a positive value, so five iterations give a larger prediction than three. The same construction applies to any fixed record length by keeping one fewer sign.

## Bounds on Terminal Regret

Draw the mechanism once with equal probability from H and one alternative. Evaluate a single deployment episode after the independent training records. Earlier deployment episodes would also supply longer histories and must be charged and included in the information set. Give the learner both possible laws, including the numerical parameters. Write p and s for their probabilities of a particular five-step deployment history and g and h for their forecasts after that history. Given independent training triples the mechanism probabilities after deployment observations remain proportional to p and s. The best terminal forecast is `(pg + sh)/(p + s)`. It uses both models as a reference calculation. The smallest possible expected loss relative to knowing the mechanism is

```text
R₀ = sum_histories [p s/(p + s)] (g − h)² / 16.
```

This is an average over the stated prior, hence also a lower bound on the worst case. An algorithm seeing only the training triples and this deployment history cannot improve on that average. It may prefer one mechanism and lose more on the other.

Now let P and Q denote the two laws of one four-step training record. For m independent such records and a given joint training outcome, replace p and s in the expression by `Lp` and `Ms`, where L and M are the two likelihoods of the training outcome. Sum over all training outcomes. The function `xy/(x+y)` increases in both arguments and is homogeneous of degree one. Thus the new loss is at least R₀ times the sum of the smaller joint likelihood at each outcome.

Let B = sum √(P Q) denote their affinity for one record. For m records the affinity is Bᵐ. Applying the Cauchy inequality to the sum of `|√L − √M| (√L + √M)` bounds the joint variation distance by `√(1 − B^(2m))`. The sum of the smaller likelihoods is one minus this distance. In total,

```text
R₀ [1 − √(1 − B^(2m))] ≤ Rₘ ≤ R₀.
```

The upper bound follows by ignoring the new training information. The lower bound allows even an unrestricted learner. It does not say that any particular method achieves the lower endpoint. [The calculator](visibility.py) rounds the individual square roots for B down on a grid of width 10⁻²², then bounds the outer square root from above. It rounds the final displayed lower endpoints down.

## Strict Improvement in the Known Pair

The preceding lower bound alone would allow equality with R₀. The [supplement](supplement.py) checks a stronger conclusion for the two named alternatives. Use the same notation. Summing the squared change of the optimal conditional forecast gives

```text
R₀ − Rₘ = sum_histories sum_training
  [(p s)² (L − M)² (g − h)²] / [16 (p + s)² (Lp + Ms)].
```

This follows by subtracting the two optimal conditional means `(pg + sh)/(p+s)` and `(Lpg + Msh)/(Lp+Ms)` and weighting their squared difference by the joint probability divided by eight. Both conditional means minimize squared loss, so the cross term with the new residual vanishes. All histories here have positive mass. If the two four-step training laws differ and some common deployment history gives different forecasts, the difference in risks is strictly positive for any positive number of those records. This is an information result for a learner that knows the candidate laws.

For quantitative upper endpoints apply `xy/(x+y) ≤ √(xy)/2` to the expression for Rₘ. The training likelihoods then factor. With the sum now over deployment histories only,

```text
Rₘ ≤ Bᵐ sum_histories [√(p s) (g − h)²] / 32.
```

Round every square root upward by adding one grid unit to its lower approximation. Cap the affinity at one, use rational arithmetic for all products and powers, and round displayed upper endpoints up. The supplement also sums the exact risks for one four-step record. The lower bound depends on both R₀ and affinity. Comparing lower endpoints across mechanisms cannot establish which pair is easier to distinguish or which has lower regret.
