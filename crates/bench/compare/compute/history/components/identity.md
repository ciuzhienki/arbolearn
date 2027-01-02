# Which Weight Can Old Observations Identify?

## Training with Two Draws

Use the [protocol notation](protocol.md). Subtract the prior mean of the feature at each state. This changes the state intercept and leaves all score differences unchanged. Assume the conditional mean after this centering is B + θ x. Given the state, draw the two actions independently from p and sample their rewards independently, even when the actions match. Freeze one scalar ρ in [0, 1] using only earlier pairs.

Minimizing the sum of the following losses plus c t² gives the fitted slope in the protocol.

```text
(Z − t D)² + ρ (W − t M)²
```

Here D and M are half the feature difference and sum, while Z and W are the analogous reward quantities. The identity for two squared residuals gives ordinary regression at ρ = 1 and free state intercepts at ρ = 0, up to constant scaling. In the [earlier binary example](../contrast/proof.md), distinct draws always gave M = 0. The three-action example allows D and M to contribute on the same pair.

## Identifying the Two Moments

Write S for the mean conditional noise variance across actions under p at this state. Draws of the same action have identical conditional means and independent noises. Conditioning on the state gives

```text
E[R₁ R₂] = (E[R])² = B²
E[1{a₁ = a₂} Z² / p(a₁)] = sum over a of p(a)² Var(R | a) / (2 p(a)) = S / 2.
```

All terms use actions on the prior support. The probability correction matters when noise varies by action. A duplicate average alone weights actions in proportion to p(a)². If the prior feature mean is unknown, the first identity measures the squared mean reward including the average feature contribution. A feature of mean one with θ = 1 and B = 0 gives a product expectation of one. Centering it moves that one into the intercept. Correlated simulations can also spoil both identities. Reusing the very same noisy draw for a duplicate would make Z vanish.

History uses one pseudo-observation of 1/2 for each moment. It clips the accumulated offset estimate below at zero only when computing a weight. A ratio of estimated moments is generally biased. At a fixed stationary law with independent states, finite moments, and positive noise, averages of both observable terms converge to their expectations. Large variance can delay useful adaptation. For example, the second moment of the noise observation is the sum of the conditional fourth moments of Z over supported duplicate actions. It can grow with the size of the action set even when typical rewards stay bounded.

## What the Local Calculation Measures

Let ν = E[x²] under the prior at a state. For the protocol, ν is fixed across states of a population, S = s² is the same for all actions, and B² = b². The estimating equation contribution g at t and its negative derivative H are

```text
g = D (Z − t D) + ρ M (W − t M)
H = D² + ρ M².
```

At t = θ the mean of g is zero even conditional on the past. At a given weight, the expected H is ν (1 + ρ) / 2. The noise terms in the half difference and half sum have variance v = S / 2 and zero covariance. Thus

```text
L(ρ) = Var(g) / E[H]² = 2 [v + (v + b²) ρ²] / [ν (1 + ρ)²]
ρ* = v / (v + b²).
```

For a constant chosen across the two equally likely offset sizes, replace b² with its mean. At fixed history length we average L over the distribution of past weights. This describes the next estimating equation at the truth. An actual slope uses a random denominator, a penalty, and a sequence of earlier weights. Even exact knowledge of L leaves its policy performance undetermined.

## Extension After the Development Calculation

The following extension and [exact examples](test_identity.py) were added after computing the tables. They do not change the evaluated rule.

Allow ν, S, and B to vary by state. Allow noise to vary by action, with mean zero given the action and state. Write A = E[x² ε²] within a state, u = (1 − ρ) / (1 + ρ), and ξ = B + ε. At the true slope,

```text
4 g / (1 + ρ) = x₁ ξ₁ + x₂ ξ₂ − u (x₁ ξ₂ + x₂ ξ₁).
```

The two noise sums have zero covariance by independence and centering, with variances 2 A and 2 ν S. The remaining term is (1 − u) B (x₁ + x₂). It has zero covariance with either noise sum. Averaging over states gives

```text
L(ρ) = E[A + ν S u² + ν B² (1 − u)²] / (2 E[ν]²)
ρ* = E[ν S] / (E[ν S] + 2 E[ν B²]).
```

This needs E[ν] positive and at least one nonzero variance term in the last denominator. For fixed ν, action-dependent noise changes A but leaves the optimal formula based on S valid. With varying ν the two original means can be insufficient.

For a small counterexample, give half the states features ±1 and half features ±3 under equal action weights. Take S = 2 everywhere. Give one group B² = 4 and the other zero. The two original population moments imply ρ = 1/3 in either assignment. The true optimal weight is 5/7 if the offset affects the smaller features and 5/23 if it affects the larger ones. Multiplying both observed moments by the state's known ν before accumulation identifies the two expectations needed here. It requires that extra prior feature moment. It establishes no finite-history gain for a policy.

## What Longer Histories Could Buy

This is a second analysis after the development screen. It considers only the bounded stationary laws in the protocol, a constant positive penalty c, and either History or a constant weight. It does not assume that 16 observations are enough for the asymptotic result to approximate the policy.

Condition on the true slope and the history's b. The weights approach a limit r almost surely by the law of large numbers for the two past moments. For History, r is the optimum for that b. For a fixed rule it is the chosen constant. Let Gₙ be the sum of g at the true slope over n pairs and Hₙ the sum of H. The slope error is (Gₙ − c θ) / (Hₙ + c).

- Each g has conditional mean zero because the weight precedes both draws. Cross products between times vanish in expectation. Boundedness and convergence of the weights give E[Gₙ²] / n converging to the one-pair variance at r. Also E[Gₙ⁴] grows at most as n². Expand the fourth power one step at a time. The cubic term in the previous sum vanishes by conditioning. The remaining increment in expectation is bounded by a constant times one plus the previous second moment.
- Hₙ / n converges to ν (1 + r) / 2. Replacing each weight by r changes the average by a vanishing amount because M² is bounded. The probability that Hₙ / n falls below ν / 4 decreases exponentially since each H is at least D², whose independent bounded draws have mean ν / 2. On this exceptional set the positive penalty bounds the absolute slope error by a constant times n.
- On the complementary set the scaled inverse denominator n / (Hₙ + c) is bounded and converges to a constant. The fourth-moment bound permits taking expectations of squared errors after scaling by n. The exceptional set contributes a vanishing amount. Thus n times slope mean squared error tends to L(r). The same bounds give n E[|t − θ|³] tending to zero.

For the deployed Gibbs rule, differentiating expected utility with respect to t gives λ (θ − t) Var under the deployed policy of x. The derivative of that variance is bounded for these finite features. Taylor expansion at θ therefore makes the limiting expected utility loss times n equal to (λ / 2) times the mean variance of x under the true Gibbs policy times L(r).

The two feature orientations give the same average curvature for either true slope. Compare History with the strongest single constant for this limiting criterion in each population, averaging the two offset sizes equally.

| Population | Mean Gibbs Variance | Reduction in L | Limit of n Times Utility Gain |
| --- | ---: | ---: | ---: |
| Source | 499/504 | 4/45 | 0.030501 |
| Shift | 998516/938961 | 162/1105 | 0.054033 |

The positive limits imply an eventual average advantage on these laws. Its leading size decreases as 1/n. The limits neither locate the first improvement nor bound a finite-history loss. They compare the same one-slope estimators. A learner that knows the discrete likelihood has different information and can avoid much of this estimation error.
