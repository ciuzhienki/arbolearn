# From Scored Actions to a Training Gradient

## What Is Exact?

Let p be the normalized positive integer prior. An action i has a fixed hidden multiplier `m_i` in [l, h], with `0 < l < h`, and a bounded score `Q_i`. The two integer envelopes for [the existing sampler](../drawset/draw.py) are the prior weights multiplied by l and h. Use the same bounds on **every** coordinate. Write

```text
x_i = m_i/h,   s = l/h,   Z = sum p_i x_i
π_i = p_i x_i/Z,          V = sum π_i Q_i.
```

The integer comparison returns exact scored draws from π under independent uniform random inputs. The next construction leaves those draws alone. Its outputs are a signed estimate Y of π and a scalar estimate of V. The identities concern their **expectations** in real arithmetic. Neither output recovers an unknown full menu in a single packet. The scalar is the raw expected payoff of this one improvement operator. No claim covers an entropy bonus, optimal play, or another nonlinear backup.

Each ticket first picks an action with law p. It is terminal independently with probability s. One uniform integer implements both choices because the terminal band occupies exactly fraction s of every prior interval. The lists are independent, include their terminal tickets, and have no length cap. The paid union is fixed before reading the hidden scores. This also explains why [sharing a random length](identities.md) or replacing an independent list with a copy can break the result.

## One Fold

Hold out a list. Build M and T from the **other** lists as in the [protocol](protocol.md). Their values are fixed conditional on these lists. Put `B = sum p_i M_i`, `b_i = p_i M_i/B`, and `v = sum b_i T_i`. The following residual is zero on every action known to the pilot.

```text
R_i = (x_i − M_i)(e_i − b)
S_i = x_i(Q_i − v) − M_i(T_i − v)
f_i = (1 − x_i)/(1 − s).
```

For one list in its original order, let D be the sum of residual pairs with each term weighted by the product of previous failure factors. Include the last term. Conditional on the other lists, the renewal equation is

```text
D = (R_i, S_i) + C f_i D'
E(R_i, S_i) = Z (π − b, V − v)
E(C f_i) = 1 − Z.
```

Here C indicates continuation, and the suffix D′ is an independent copy. Each factor is in [0, 1]. Bounded scores and the geometric length give finite second moments, even at the lower endpoint. Solving the equation gives conditional mean (π, V) for `(b,v) + D`. The mean of the K folds has the same expectation. The folds share pilots. Their variances cannot generally be divided by K.

## Remove Order Noise

Given the multiset of each list, each ordering of its **occurrences** is equally likely. Other pilots use only the sets. To average the weight of occurrence j, assign independent uniform priorities and condition on its priority u. Every other occurrence precedes it independently with probability u. Its expected weight is therefore

```text
A_j = integral from 0 to 1 of product over t != j of (1 − u + u f_t) du.
```

The entire averaged packet is the conditional expectation of the original corrected packet. Conditional variance decomposition shows that no fixed linear projection of the output has higher variance. This comparison uses the *same* pilot. It says nothing about the ordering of biased methods. Preserve the original ticket order and independent acceptance heights for the actual actions.

Let `E[n,k]` be the mean product over subsets of k of the n factors. For a predecessor count k − 1, the average predecessor product is the mean over subsets of that size excluding j. The count is uniform from 0 through n − 1. Since `k binom(n,k) = n binom(n−1,k−1)`, the weights are the partial derivatives in the factors of `sum_{k=1}^n E[n,k]/k`. [Python](gradient.py) and [Rust](worker.rs) reverse a triangular recursion using nonnegative terms in quadratic time and space. The [independent reference](rational.py) expands a polynomial over the integers. A quadrature rule exact through degree n − 1 also suffices. Numerical checks remain necessary.

## A Strict Separation at Equal Expected Cost

This example requires the [black-box observation model](../costfloor/lower.md). All algorithms must be unbiased for **every** independently variable multiplier vector in [l, h]. One paid coordinate may reveal both its multiplier and its score. All other observations, including any initial root prediction, remain fixed when a single coordinate changes. Charge the union of the queried coordinates. A known narrower box, a cache, a correlated oracle, or a biased label changes the problem.

Consider n = 256 uniform actions and K = 4. The [integer factors](../boards/positions.py) for β = 1 at scores −1, −0.02, +0.02, and +1 are

```text
l = 6171993,   a = 16445005,   b = 17116138,   h = 45605201.
```

In the rest of this example b is the upper endpoint of the **evaluation** range [a, b]. Write β₀ for the normalized pilot vector. Evaluate at any fixed menu in this range. A given action is absent from one list with probability `(n−1)l/((n−1)l+h)` by conditioning on the first ticket. The expected union size is `n r = 27.64116447`, with

```text
r = 1 − ((n−1)l/((n−1)l+h))^K
z = a/(a+(n−1)b),  t = b/(b+(n−1)a),  y = l/(l+(n−1)a).
```

Both π and β₀ have every coordinate in [z, t]. On a miss, the unconditional contribution to the mean of a nonnegative unbiased estimate of coordinate i is at most y. Change just its hidden multiplier to l. The observations on a miss are indistinguishable, and the entire mean there is at most y. Given a query probability q, the variance between hits and misses is thus at least

```text
g(q) = max(0, (1−q)z − y)² / (q(1−q)).
```

The positive part equals `(z−y)²/q + y²/(1−q) − z²`. It decreases convexly to zero with zero slope. Continue it by zero, including at q = 1. At q = 0 a required change in mean would be impossible. Jensen's inequality at a mean rate of at most r gives total squared risk **at least 0.00938143** for the entire nonnegative unbiased class.

For the signed estimator, the sum of absolute scalar coefficients on `e_i − β₀` in a fold is at most

```text
ρ = ((b−a)/h) (h−l)/(a−l).
```

This follows from the residual magnitude and a geometric series with ratio at most `(h−a)/(h−l)`. Also `||e_i − β₀||² ≤ 1 − 2z + t`. Conditional variance about the true mean is bounded by the second moment about the fixed pilot. Averaging the folds by convexity therefore gives total squared risk **below 0.003180**. This requires no independence between folds. It holds for every evaluated menu in the range, including those with unequal weights.

## Does the Difference Survive a Learning Step?

For a fixed student with logits w and probabilities P, the exact logit gradient of cross-entropy is `P − π`. The signed version is `P − Y`. They differ by a mean-zero vector when the packet is fresh. If a single update uses a fixed step η, let `q*` and `qY` be the resulting student distributions. Write H for cross-entropy. Subtracting the linear part of the log partition function gives

```text
E[H(π,qY) − H(π,q*)] = E KL(q* || qY).
```

The discarded linear term has expectation zero. For `D = Y − π`, the right side equals the expectation of

```text
η² integral from 0 to 1 of (1−u) Var_{q(u)}(D) du,
q(u) = softmax(w + η(π − P + uD)).
```

Here the variance samples a coordinate under `q(u)`. The largest eigenvalue of the categorical covariance matrix is at most 1/2 by the absolute row sums. Hence the expected excess is at most `η² E||D||²/4` at any fixed logits. An upper bound alone cannot rank two updates.

For the uniform example start at equal logits and require the competing label to be in the probability simplex. Now D sums to zero. The variance lies between `min(q)||D||²` and `max(q)||D||²`. For the lower bound minimize the weighted squared distances to a constant, then use the smallest weight and minimize the unweighted distances. For the upper bound take the constant zero.

Let `d = t−z`. The range of the signed estimate is at most `R = d + ρ(1+d)`, using the range of each correction direction. For `0 < η ≤ 2` the largest probability along its segment is at most `exp(2R)/n`. On the competing segment the smallest probability is at least `exp(−2((1−u)d+u))/n` since a probability label has range at most one. Average this bound under density `2(1−u)` and use Jensen's inequality with mean u equal to 1/3.

The [rational check](separation.py) uses `(1−x/16)^16 ≤ exp(−x)` for `0 ≤ x < 16`. Combining the risk bounds with the respective curvature bounds gives the following limits on expected excess divided by η².

| Update from Uniform Probabilities | Bound in Natural Units |
| --- | ---: |
| Signed estimate | ≤ 0.000006962 |
| Any admissible unbiased simplex label | ≥ 0.000009269 |

Even the choice of step can be separated on one small family. Give half the actions multiplier a and half multiplier b in any order. The squared exact gradient norm at the start is `G = ((b−a)/(b+a))²/n`. A simplex update has expected gain at most `ηG − Lη²` through step two, where L is the lower coefficient above. At two this is negative. Expected gain is concave in the fixed step for each rule and vanishes at zero, so larger steps cannot help. Its best nonnegative step gains at most `G²/(4L)`.

For the signed update use the fixed step 0.1. The exact teacher step gains at least `ηG − η² exp(ηd) G/(2n)` by the upper curvature bound along the exact segment. Subtract the signed excess. Using the unrounded rational bounds, expected gain is **at least 8.6566 × 10⁻⁸**, versus **at most 6.5807 × 10⁻⁸** for the simplex competitor. The absolute difference is small. The example proves existence. It does not justify a practical learning rate.

## Limits

The comparison excludes biased estimators, steps selected after seeing the packet, other transformations of the gradient, and a learner that can exploit knowledge of the evaluation range. The proof gives no ranking for shared parameters, Adam, or repeated updates on the same observations. Negative entries can make cross-entropy against an individual signed vector unbounded below. Use the derivative at the current student, as in the [one-pass check](student/protocol.md). A projection, clipping, or another nonlinear transformation can destroy the expectation. The [counterexamples](identities.md) also show why an estimated scalar outside the original range cannot be inserted into a bounded score interface.
