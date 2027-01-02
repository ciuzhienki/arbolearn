# How Much Can a Posterior Change?

Consider the [reverse KL row](proof.md#one-row) on a fixed finite support. Keep λ positive and give every action positive prior mass. Let a and b be the two smallest masses, counting ties. If there is only one action its probability is constant.

Perturb scores q by h. Let r be the largest entry of h minus the smallest. Let π and ρ be the policies before and after. Then

```text
TV(π,ρ) = max_S |ρ(S)−π(S)| ≤ r / [λ (∛a + ∛b)³].
```

This is the best uniform linear coefficient for a fixed prior. It concerns π, the policy sent to the caller. The [value derivative](proof.md) uses a different distribution μ. A common change across all scores has no effect.

## A Finite Change Formula

Subtract the two normalizer equations. For a common change t of the normalizer,

```text
ρᵢ − πᵢ = wᵢ (hᵢ − t),           wᵢ = πᵢρᵢ / (λpᵢ).
```

Thus t is the weighted mean of h. For a nontrivial event S write W and U for the sums of weights inside and outside S. The change in event probability is `WU/(W+U)` times the difference of the two weighted means of h. This identity also proves monotonicity in each individual score. For a known score box, maximize the probability of S by setting its scores to their upper endpoints and all other scores to their lower endpoints. Reverse the endpoints for a minimum. These are exact extrema on a box. A model with shared sources of error may allow only part of the box.

Put `x = π(S)` and `y = ρ(S)` and let u and v be the smallest prior masses inside and outside S. Summing products is bounded by multiplying the sums, so `W ≤ xy/(λu)` and `U ≤ (1−x)(1−y)/(λv)`. Consequently

```text
r ≥ λ |y−x| [u/(xy) + v/((1−x)(1−y))].
```

For a bounded input change this gives a direct test of an event probability tolerance. For y above x the right side is increasing in y. For y below x it increases as y decreases. It is the absolute difference of the increasing function `λ[v/(1−x) − u/x]` at the two arguments. For two actions the bound is an equality at the actual span. For larger sets it may be loose for a given starting row.

## The Best Linear Constant

At the midpoint z of x and y, the expression in brackets is at least `u/z² + v/(1−z)²`. Its minimum is `(∛u + ∛v)³` at `z = ∛u/(∛u + ∛v)`. The pair u and v comes from different actions so the minimum is at least `(∛a + ∛b)³`. Taking the largest event difference proves the claim.

For two actions choose π with the minimizing mass and increase the score of that action slightly. All bounds approach equality in the derivative. Any interior distribution is reachable by choosing `qᵢ = −λpᵢ/πᵢ`. With more actions concentrate π arbitrarily close to those two masses and let the other policy probabilities tend to zero. Use the indicated scores on all actions. The derivatives approach the stated constant, so every smaller bound fails. In particular a uniform prior on n actions gives `n/(8λ)`. At any strictly positive span the linear bound is strict. The midpoint inequality is then strict for every event with nonzero change. Cap the bound at one.

## A Stronger Test for Finite Tolerances

For a desired change δ strictly between zero and one, the least possible score span in the limit over starting rows is

```text
λ δ min_{0<x<1−δ} [a/(x(x+δ)) + b/((1−x)(1−x−δ))].
```

Indeed, complement the event if needed to make its change positive. Swapping a and b leaves the minimum unchanged by reflection. For two actions choose starting and ending probabilities x and x+δ. The equality follows directly from the score formula. For more actions send the other scores to minus infinity. To see that the exact change δ remains attainable in the limit, perturb only the first score. For finite remaining scores the event probability is continuous and strictly increasing toward one. Given any two spans just below and above the binary threshold, sufficiently low remaining scores preserve that strict bracket. The required span lies between them.

The objective is strictly convex in x, with unbounded endpoints. For equal smallest masses the minimizing x is `(1−δ)/2` and the threshold is `8λaδ/(1−δ²)`. Equivalently, with `c = 4λa` the sharp bound for equal smallest masses is `TV ≤ r/(c + √(c²+r²))`. The [second schedule comparison](../brackets/protocol.md) used only the linear coefficient in binary rows.

Call the minimum span T(δ). It is strictly increasing. Take a minimizer at the larger change and reduce that change with its starting mass held fixed. This strictly lowers the span and gives an upper bound on T at the smaller change. The resulting test has a boundary case.

- Below T(δ), every admissible row has total variation less than δ.
- At T(δ), equality is possible with two actions. With more actions one side of every split contains two positive policy masses. Its product bound is strict. Each individual row has total variation less than δ, though some approach δ arbitrarily closely.
- Above T(δ), some rows have total variation greater than δ. Increase the first score from a binary equality case, then approximate it on the larger support.

The threshold concerns the worst possible row at the specified prior. An individual row may need a much larger change.

## Cost and Limits

For a bounded error in a two-state continuation difference, multiply that error by the range of the probabilities of moving to state one. This bounds r and supplies an event bound after a single scalar multiplication per row with a prepared coefficient. For arbitrary successors use any uniform bound on the span across allowed error vectors. If all absolute score errors are at most e, use 2e. Two actions with errors e and −e can attain this span. A shared shift costs nothing. Preparing the two smallest prior masses takes one pass. Computing the exact extrema of a specified event costs two new row solves unless the binary inverse test applies. A statement about all events does not require enumerating them.

The same score equation is used in [Grill et al., Appendix B.3](https://arxiv.org/pdf/2007.12509#page=13). The calculation here gives a sensitivity bound for fixed priors, support, and penalty. A changing penalty adds a different term to the normalizer equations. This result cannot certify such a change, the likelihood of an unseen action, or a greedy decision at a score tie.
