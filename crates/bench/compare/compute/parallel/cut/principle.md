# What Does One Reply Tell Us?

The true optimal value at a decision is at least the value of any one reply for that mover. An unvisited reply could still attain the optimum. This inequality can help when the two forecasts have comparable error scales and a single reply can be arbitrarily poor. Its usefulness for the [actual ranking](README.md) depends on where the errors occur.

## Project the Two Predictions

In the mover's units, let u predict the parent value and q predict one reply including the known reward and discount. Minimize the sum of squared adjustments to the two forecasts subject to the corrected parent being at least the corrected reply. If u ≥ q leave both alone. Otherwise their closest ordered values both equal their average. The parent estimate is

~~~text
P(u, q) = u + max(q - u, 0)/2.
~~~

This is a one-constraint case of [order-restricted estimation](https://link.springer.com/article/10.1007/s00180-026-01824-5). It supplies a point estimate. A noisy q can exceed the true optimum and spoil a correct u. With no other legal action, equality holds and the corresponding projection always averages the pair. A change of mover in a constant-sum game reverses the comparison in root units.

## A Model Where P Is Optimal

Suppose an unobserved action attains the unknown optimum θ. The first reply has true value θ − g. Its gap g equals zero or G with equal probability. Write u = θ + e and q = θ − g + h. Each error takes values ±1 with equal probability. Their correlation is ρ and the pair is independent of g. These assumptions must hold **after selecting the reply**. Put d = 1 − ρ.

Consider rules using only u and q that preserve a common shift and positive change of units. Translating u to zero and scaling the difference to +1 or −1 shows that every rule has form u + a(q − u) on the positive side and u + b(q − u) on the negative side. Equal inputs must return u.

Fix ρ below 1 and let G range over all values at least two with no upper bound. Any nonzero b incurs unbounded worst-case squared risk. With b zero, a positive difference requires g = 0 and (e,h) = (−1,1), with probability d/8. On that event the error changes from −1 to −1 + 2a. The unique optimum is a = 1/2. Thus P minimizes worst-case mean squared error in this class. Perfectly shared errors leave the positive slope unidentified. A known range, a prior, or another forecast changes the information available.

For G ≥ 2 the [exact enumeration](test_review.py) checks the following population risks. These controls know the law. The [empirical controls](protocol.md) learn their weights on other starts.

| Rule | Mean Squared Error |
| --- | --- |
| T, M, W after one reply | 1 − d/2 + G²/8 |
| P | 1 − d/8 |
| Best single weight on q | 1 − d²/(2d + G²/2) |
| Best single weight after adding the known offset G/2 to q | 1 − d²/(2d + G²/4) |
| Best two slopes at this G | 1 − d/8 − 9d²/(24d + 8G²) |

For the single weight minimize the expectation of (e + a(q − u))². The cross moment of e and q − u is −d. With separate slopes the best positive coefficient is 1/2 and the negative one is 3d/(6d + 2G²). For finite G ≥ 2 and d positive these fitted slopes always beat P. Against a single weight P wins for G² > 12d, or G² > 24d if the offset is available.

For a fixed G, add a sure alternative uniform on [θ − L, θ + L] with L = G + 2, independent conditional on θ. Choose the larger estimate under equal priors and counts. When the forecast lies inside this interval, mistakes occupy the segment between forecast and truth. Integrating their triangular loss gives mean regret equal to squared risk divided by 4L. This identity does not imply optimal ranking among many actions.

## When the Assumptions Fail

- With independent errors and G = 0, P has risk 3/4 against 1/2 for the ordinary average. If the child instead has independent errors ±2 with G = 4, P has risk 17/16 against 1 for retaining u alone.
- Forecasts from a rollout may target a particular policy. In [weighted latency](README.md#weighted-latency) the first reply sometimes repeats the very route behind the initial prediction. Removing a downward update improved individual prices yet discarded useful ranking information.
- Repeating the projection does not give an estimator for a whole tree. Consider eight forced decisions with zero predictions and a unit terminal payoff. Giving each distinct child one vote forever gives 1/256 at the top even after many identical terminal visits. Weighting by visits would change this example, but repeated access to a shared estimate supplies no independent evidence.

The evidence supports testing the order constraint again when forecasts target optimal values, their relative errors are measured after selection, and the decision under study has enough room to improve. The specific second-cut rule on these two tasks did not justify fresh searches.
