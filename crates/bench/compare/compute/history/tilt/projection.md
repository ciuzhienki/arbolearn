# A Correct Ranking Can Change During a Fit

## Which Objective?

Let actions come from a finite legal menu, with reference probabilities pᵢ > 0. Let μᵢ be their mean returns, and define νᵢ proportional to pᵢ exp(μᵢ / τ) for τ > 0. Write q for the student's softmax and z for its logits. All expectations below use a fixed distribution of states. Treat the prior, sampled returns, and target labels as constants during an update.

For a nonnegative row W of total mass M, the derivative with respect to z of the weighted cross entropy is `M q − W`. Conditional expectation at a state gives `Z(q − v)` where Z = E[M] > 0 and v = E[W]/Z. With random labels, first add weights for all occurrences of the same action. A row can be processed once. Recurrence of that exact state is unnecessary for an unbiased gradient of this **mass-weighted** objective. Rescaling each row by its own random total changes the expected gradient. Dividing a batch by its random total can change it too.

For exact exponential weights v = ν, the objective up to a constant is the state average of `Z KL(ν || q)`. The [routing expansion](../../parallel/routing/moments.md) instead yields a polynomial tilt. We fix one label at each of two actions and use a uniform prior. For a mean r, its expected weight is

```text
Aₖ(r) = [1 + L(r − 1/2)/k]ᵏ.
```

Here k is the total call budget B for independent uniform routing and k is the count per action m for deterministic replication. The slot expectations multiply by independence. The expected weight remains strictly increasing for L > 0 and m > L/2. Even that property can fail to produce the best shared action.

## Necessary and Sufficient for a Shared Binary Decision

Suppose one probability vector serves every state. Let d be the difference between the two true action means at a state and g the conditional expected difference in label weights. With positive aggregate mass, the optimal cross entropy decision uses the sign of E[g]. The best common greedy action uses the sign of E[d]. Preserving these signs **including ties for every mixture of states** with both signs available requires and suffices that `g = c d` for one positive constant c.

To see necessity, single states require the right signs and zero at ties. Mix any positive and negative example in the unique proportions that make E[d] zero. Equality of E[g] to zero forces the two ratios g/d to coincide. Holding one example fixed covers every other example of the opposite sign. Sufficiency follows by linearity. For separate weights A applied to arbitrary means in [0, 1], all secant slopes must therefore agree. Only affine A can satisfy the universal property.

The same argument applies to arbitrary pairs of actions if the requirement is preservation of every pairwise order. If their means can vary independently and the menu is fixed, adding differences around a triangle forces the proportionality constant to be common across pairs. A common additive offset in all expected coordinates of a state cancels. This says nothing about general nonlinear models with state-dependent logits. Even labels calibrated at every state need not give the best policy in a restricted class.

## Exact Reversals

Use the [two equally likely states](protocol.md#fixed-cases). The advantage of the first action is 0.03 before and after adding 0.55 everywhere. Under L = 2 and B = 4, the following are exact expected differences in weights. Neither outcome noise nor repeated observations of the same state cause the reversals.

| Label | Original | Shifted |
| --- | ---: | ---: |
| Fixed, k = 2 | −0.0004 | +0.0326 |
| Random, k = 4 | −0.009969475 | +0.0038336 |

For the exact exponential, **one common shift across all states** multiplies all weights by the same constant. Its shared first-action probability stays near 0.493578 at both prices. It makes the wrong decision even with exact means. Shifts that differ by state can also change that decision. For example, adding 0.55 only in the first state reverses the sign of the expected exponential difference.

Normalizing the exact exponential at every state removes the extra mass weighting but still projects using `KL(ν || q)`. For the second mixture in the protocol the average mean gap is 1/30. Yet the expected difference in normalized probabilities is `[tanh(1) − 2 tanh(0.45)] / 3 < 0`. Thus the exact minimizer of this label loss makes the wrong greedy decision. In contrast, with constant uniform p, minimizing the state average of `KL(q || ν)` over a single common probability gives `q₁ = sigmoid(E[d]/τ)`. It ranks the actions correctly. The gain in greedy return in this example is 1/30. The soft return gap equals 1/30 times the difference in the probabilities of the first action. A lower label loss and a higher expected payoff are separate goals.

## A Unit-Mass Target Without the Partition Function

The following uses the other parameter order. The distinction between [both KL objectives](https://www.jmlr.org/papers/v23/21-054.html) is established in policy optimization. Our construction concerns the interface to a normalized cross entropy loss. Since ν uses a fixed prior and fixed mean returns,

```text
τ KL(q || ν) = τ KL(q || p) − q · μ + τ log Σⱼ pⱼ exp(μⱼ/τ).
```

The last term has zero policy gradient. Let ℓᵢ = log(qᵢ/pᵢ) and D = Σ qᵢℓᵢ. For one action A sampled from the current q and its fresh outcome R in [0, 1], form the detached target

```text
Tᵢ = qᵢ + α [R(1[A = i] − qᵢ) − τ qᵢ(ℓᵢ − D)].
```

Assume pᵢ ≥ p₀ > 0 on all allowed menus and choose `α = 1/(1 + τ log(1/p₀))`. The bracket sums to zero. Its coordinate i is at least `−qᵢ(1 + τ log(1/p₀))` because D ≥ 0 and qᵢ ≤ 1. Thus T is a probability vector. At exactly the same q, the cross entropy gradient q − T has conditional expectation α times the gradient of `τ KL(q || ν)`. This follows from the softmax derivative `∂qⱼ/∂zᵢ = qⱼ(1[i = j] − qᵢ)`. It is an equality for a first derivative at one iterate. It does not identify two losses globally or imply the same Adam step after a change of scale.

For a complete menu replace the sampled reward term by `qᵢ(Rᵢ − q · R)`. This gives an [expectation across actions](https://arxiv.org/abs/1706.05374), with a single return per action or their empirical means. Correlation across actions is allowed for the first moment. The bounds above still hold. A common shift within the menu cancels exactly. This version requires all action returns, while the single-action form requires a probability calculation over the menu but only one return.

### Why the Scale Must Be Global

Setting the lower bound separately for each state changes its weight in the shared update. Use two equally likely states with two and three legal actions respectively. Start at uniform q = p in each, set τ = 1/2, and increase the first logit while decreasing the second by the same amount. For the two-action state let the first two reward means be 0.41 and 0.59. For the three-action state use 0.65 and 0.35 with third mean 0.50. The two reward derivatives are −0.09 and +0.10. The average is positive. Scaling them separately by `1/(1 + τ log K)` makes the average negative. A common p₀ = 1/3 retains the correct sign.

The chosen denominator of α is conservative. To see its margin, set x = qᵢ and a = (1 − pᵢ)/pᵢ for a menu of at least two actions. Splitting off coordinate i in D gives

```text
ℓᵢ − D ≤ (1 − x) log(a x/(1 − x)).
```

Equality holds when the other coordinates of q are proportional to those of p. With u = (1 − x)/x the right side is `u log(a/u)/(1 + u)`. Its maximum is the unique positive u solving `u exp(u) = a/e`, by differentiation. Substituting the maximum for log(1/p₀) using a = (1 − p₀)/p₀ gives the sharp global scale for this **single-action** construction over all such priors and policy probabilities. A coordinate outside the sample with R = 1 attains the constraint. No numerical root is required to use the conservative scale.

## Boundaries of the Equivalence

- **Support.** A prior zero on a legal action excludes it from the finite reverse KL objective. A policy zero prevents the action from being sampled on policy. Work on a shared positive support or define a different prior explicitly. No label can recover an unobserved payoff without another assumption. A fixed proposal ρ can replace q for sampling if its support covers q. Multiply the reward contribution by q(A)/ρ(A). If that ratio has a known global upper bound C, use α = 1/(C + τ log(1/p₀)). Very small prior probabilities or a very large C can leave little signal at f32 precision.
- **Reward scale.** For a known common range width H > 0 use `R − lower` in [0, H] and replace the first 1 in the denominator by H. A fixed state-specific lower bound is allowed when the width is common. Subtracting a constant changes the variance of the sampled term but leaves its expectation unchanged. Unadjusted negative rewards can give a negative probability at the sampled action. A baseline independent of the chosen action gives the correct expectation, but a signed advantage alone does not guarantee a valid target. If rewards are divided by a common positive factor, divide τ by that same factor to preserve ν.
- **Stale labels.** At τ = 0, understood as the direct reward limit, α = 1 and T = (1 − R)q + R eₐ. Evaluating this fixed label later at q′ adds `(1 − R)(q′ − q)` to the gradient of the raw weighted row R eₐ. An exact update therefore requires the same policy, masks, stochastic layer behavior, and precision when forming and consuming T. Multiple epochs over frozen labels change the algorithm.
- **Cost.** Direct use of a [policy gradient with an entropy term](https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/a2c/a2c.py#L143-L166) is a strong implementation control. For a uniform prior this gives the same basic policy gradient when the baseline and entropy coefficient match. Clipping and optimizer choices affect the actual step. Encoding that gradient as a probability target does not create more information. In [Burn](../../../../../burn/src/planning/_indexed.rs), public targets require a legal unit-mass policy. The [private CPU loss](../../../../../burn/src/_loss/host.rs) computes mass times the normalized prediction minus the target. The [joint trainer](../../../../../burn/src/planning.rs) adds a value objective. Scaling just the policy component changes the relative contribution to any shared trunk. A second policy projection costs work if q is not already available. The formula uses one forward policy at deployment and O(K) temporary label storage for K legal actions. It provides no basis for a new public optimizer.
