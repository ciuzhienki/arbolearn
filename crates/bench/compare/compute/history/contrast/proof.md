# What the Difference Identifies

## One Improvement Step

Let p be a fixed prior on a finite legal action set, S its positive support, Q the conditional mean reward for a fixed state and continuation, and λ positive. A policy that puts mass outside S has infinite relative entropy to p. On S, expanding the logarithm gives

```text
J(π) = Eπ Q − KL(π || p) / λ
π*(a) = p(a) exp(λ Q(a)) / Z
J(π*) − J(π) = KL(π || π*) / λ.
```

This is the exponential tilt in [`improved_policy`](../../../../../../src/root/_prior.rs). The [recursive search example](../../parallel/readout/README.md) instead penalizes KL(p || π), which gives a rational update. For a constant Q on S the exponential tilt leaves p unchanged. The limit as λ tends to zero also returns p.

Parameterize a correction f, so the deployed logit on S is log p + f. The difference of two log policy ratios to p equals the difference of the two corrections. If the model emits full logits, subtract the prior logit difference before regressing. Omitting this term would fit equal logits for equal rewards and lose a nonuniform prior.

Draw actions i and j independently from p. Given the actions and state, observe independent rewards with means Q and finite variances σ². For e = f − λ Q, the population loss satisfies

```text
E[(f(i) − f(j) − λ(Rᵢ − Rⱼ))²] = 2 Varₚ(e) + 2λ² Eₚ σ².
```

The cross terms vanish by conditioning on the pair. For an unrestricted model any minimizer has f = λ Q plus a state constant on S. A connected comparison graph identifies all differences on S. A disconnected graph allows a separate constant per component. Actions without samples have no individual constraint. An equal-action draw contributes a random constant to the loss and no gradient. A correction learned across contexts can still predict a value there by assumption. These are statements about one update with a fixed continuation. Changes to future actions, selection of labels after seeing returns, or biased bootstrap targets need separate analysis.

[Gao and colleagues, REBEL, Algorithm 1 and equations 2 through 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/5df1d92b478716877f774b82943477b3-Paper-Conference.pdf#page=3) give this relative regression and allow the reference draw to come from the current policy. We use the single-step case with independent noisy observations. An additive action-independent effect also occurs in [a contextual bandit model with confounding](https://proceedings.mlr.press/v80/krishnamurthy18a.html). We make no online regret claim.

## How This Relates to Centering

Let u and v be the two residuals between predicted corrections and scaled rewards. Fitting a free context intercept d gives

```text
min_d [(u + d)² + (v + d)²] = (u − v)² / 2.
```

Thus a two-observation fit with one free intercept per context gives exactly the same solutions as Pair. With a penalty, the scaling must also match. At population level, centering both predictions and targets under p removes exactly the squared mean residual. Ordinary squared loss per observation retains this term. An unrestricted model can fit both, but a restricted one may use shared capacity to approximate the offset. Subtracting just the mean label leaves a constraint on the predicted mean. Losses other than squared error, anchoring the absolute value, and averaging under a different distribution also change the problem.

## Repeated Actions Can Carry Information

Use the [protocol's quantities](protocol.md). The identity DZ + MW = (x₁R₁ + x₂R₂) / 2 gives Direct. With the training features ±1, each distinct pair contributes only DZ, each duplicate only MW. Conditional on the shared slope, both contributions have expectation θ in this model. Their variances are 1 and 1 + b² because each noise has variance two and the common offset cancels only in DZ. With K distinct pairs in n contexts the conditional variance for the estimator without a penalty, wherever its denominator is positive, is

```text
[K + ρ² (n − K)(1 + b²)] / [K + ρ (n − K)]².
```

For mixed histories, inverse variance gives the minimum variance unbiased linear combination of these contributions at ρ = 1 / (1 + b²). With that weight the effective precision is H = K + ρ (n − K). Adding c in the denominator gives mean squared error (H + c²) / (H + c)² since θ² = 1. This is minimized at c = 1. Neither optimization guarantees the best policy utility. A duplicate gives no evidence about relative rewards when the state intercept is completely free. Its usefulness here relies on the offset law.

For the posterior control, use the likelihood of both raw rewards given both observed features, summing over the unknown offset sign. The action law is independent of θ. Conditional expected reward on a fresh context has slope E[θ | history], so the Gibbs identity gives the optimal conditional policy for J. This upper bound depends on the entire specified law. The discrete noise can make the wrong sign impossible after just one observation. It provides no distribution-free advantage guarantee.

## Counterexamples

- **Equal true rewards.** Take one pair, a uniform prior, θ = 0, and the same two-sign noise. Pair moves away from the prior with probability (1/2)(1 − 6/16) = 5/16. The sampled actions must differ and the noises must disagree. Mean reward stays zero. Expected utility drops strictly below the prior because the divergence is sometimes positive. Population identity gives no finite-sample guarantee.
- **Noisy probability targets.** Take λ = ln 2, equal prior masses, one action paying +4 with probability 1/4 and −1 otherwise, and a second action paying zero. The first action has mean +1/4. Its expected probability from normalizing a single noisy observation of each action is (16/17)/4 + (1/3)3/4 = 33/68, below one half. The exponential tilt of the mean favors that action.
- **An offset correlated with features.** Draw s from ±1 equally, give action a = +1 prior mass 3/4, and let x = s × a for actions ±1. For Q = −4s + x, regression through the origin fits E[xQ] = 1 − 4 E[a] = −1. Differencing within a state gives slope +1.
- **Shared capacity.** Take two equally likely states, features ±1, priors on the positive feature of 1/2 and 1/4, and true slopes +14 and −14. The shared contrast minimizer weights slopes by p(1 − p), so t = (4 × 14 − 3 × 14) / 7 = 2. At λ = ln 2 the positive-feature probabilities become 16/17 and 16/19. Mean reward falls from 7/2 to 448/323 even with exact population targets. J falls further after charging the divergence.
- **Policy mode.** With true rewards +1 and −1, prior masses 1/8 and 7/8, and λ = ln 2, the optimum gives the better action probability 4/11. The mode still picks the worse action. Greedy selection by correction alone solves a different problem.
