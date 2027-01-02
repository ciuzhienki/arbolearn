# Bound the Return From Executing a Parallel Plan

**The same residuals can bound the return of the proposed policy.** For a fixed known model, add the range of score errors at each layer. This bounds the absolute return difference from an exact recursive policy at every starting state. It needs no exact solution, action gaps, lower bound on prior mass, or penalty in its formula.

The [question](protocol.md) came from a [comparison of parallel schedules](../brackets/README.md). Measuring an approximate value alone can miss a bad policy. [An example](../temporal/math.md#a-readout-can-exceed-the-reference) gives three different numbers for the reported value, executed return, and exact recursive reference. A planner with cheap local residuals can check the first two errors separately.

## Conditions

Use a finite horizon with all states at each layer represented. Let P denote probability rows for transitions. Use the same transitions and terminal payoff for every comparison. An early stop can enter a state with known continuation. Include that state in the ranges. Fix a scalar payoff coordinate. At every state fix a local policy rule π on score vectors and a propagation rule F with these properties.

1. `F(q) = π(q)·q`. Propagate the payoff under the policy that will actually be used.
2. F is monotone in each score and preserves common shifts, so `F(q+c) = F(q)+c`.

The rule may vary by time and state. Examples include a fixed distribution, a hard maximum with any consistent action at a tie, and the [raw reverse KL posterior](../duality/reference.md). A minimizing row may use `−F(−q)` with the corresponding policy. These are statements in a common payoff coordinate. The immediate reward g can include any known expectation conditional on state and action.

Write V for the exact recursive values. A solver provides scores Q, their raw readout U, and the deployment policy p. Define the signed residual e. Primes denote the next layer.

```text
V = F(g + P V′)
p = π(Q)                  U = p·Q = F(Q)
e = Q − g − P U′          U_terminal = V_terminal
J = p·(g + P J′)          J_terminal = V_terminal
```

The third quantity J is the actual expected payoff of using p on the original model. It need not be computed to use the bound.

## The Guarantee

At time t let m and M be the smallest and largest e across **all states and actions** there. Use the corresponding suffix sums L and B from t to the end. At every state,

```text
L ≤ U − V ≤ B           L ≤ U − J ≤ B
|V − J| ≤ B − L = sum of (M − m).
```

Both differences start at zero at the terminal. For the first, the action score discrepancies are `e + P(U′ − V′)`. Their entries lie between L and B by induction. Monotonicity and preservation of shifts give the same bounds on the difference in outputs. For the second, take the p average of `e + P(U′ − J′)`. Subtract the two intervals. This also bounds the error from any initial distribution on the layer.

Both comparisons use the **same signed errors**. Bounding their absolute values separately would give twice the sum of the largest absolute errors. Here even a large time-dependent shift shared by every state and action contributes zero to the return bound. The [coefficient one is sharp](limits.md) even for two states. A different shift at each state can change an earlier decision. Measuring just the maximum of the individual within-state ranges fails.

## Better Bounds When More Work Is Affordable

For a policy b write `C(b) = b·(e + P C′(b))` with terminal zero. Then `U − J = C(p)`. At each row `U − V` lies between the smallest and largest of `e + P(U′ − V′)`. Some probability vector v realizes this scalar as an average. Backward induction now gives

```text
V − J = C(p) − C(v).
```

For a differentiable F one may take v to be the integral of its gradient along the segment from the reference scores to Q. Neither the unknown v nor the reference policy is an input to the following tests.

- Solve two ordinary control problems with reward e. Minimize and maximize over unrestricted actions to obtain `C_min` and `C_max`. The return difference is in `[C(p)−C_max, C(p)−C_min]`. The width is bounded by the sum of ranges. Two extra optimization passes and a policy evaluation can cost more than just solving the original problem.
- For convex F at every state, `U − V ≤ C(μ)` where μ is the slope at Q. Use the tangent at Q as a lower support at the reference scores and apply induction. Thus `C(p)−C(μ)` is a computable lower bound for `V−J`. If all rows minimize and are concave the direction reverses. Mixed curvature loses this one-sided argument.
- If J is already available, evaluate `a = F(g+P J′) − J` once at every state. Sum the per-layer minimum and maximum of a to bound `V−J` directly. This follows from monotonicity and common shifts again. The interval can remain loose when residuals in different states cannot occur along a common path. For example, two isolated states with opposite residuals at consecutive times can cancel along both paths. For a hard maximum and a greedy p, a is nonnegative. For raw posterior improvement the sign can change.

For any potential h with terminal zero, replace the reward e in C by `e + P h′ − h`. Every C then loses the same h, so the difference is unchanged. This also permits the range test with the shaped errors. The [two-state calculation](scan.md) exploits this freedom without solving another control problem.

## Where the Argument Fails

The target is return under the **specified exact recursion**. The test does not compare against the best policy for raw return. There are other boundaries.

- Executing the score winner can change payoff even with zero residuals. At a final state with scores (0,1), a posterior with positive masses has return strictly below one. The winner earns one.
- A raw expectation can preserve shifts but decrease when a score increases. Give action one prior odds 1/729. Multiply the odds by `exp(6 ln(3) x)` for scores (0,x). At the true x = 1 its probability is 1/2. At the supplied x = 5/6 this becomes 1/4. Executing the second policy loses 1/4, exceeding the error range of 1/6. The raw value difference 7/24 exceeds 1/6 too. The optimized entropy objective preserves monotonicity but includes another term. Substituting it for the raw payoff breaks the first condition. See the [executable counterexample](test_return.py).
- Approximating rewards or transitions requires bounding Q against the true g and P. A residual computed using a wrong model can vanish while its chosen action loses. Hidden states and strategic interactions also require a justified choice of scores and continuation law.

All guarantees here use real arithmetic. A rounded implementation must cover readout, local policy, transition, and accumulation errors. For positive deployment probabilities the [inverse formula](inverse.md) supplies another test of the stored result. The [tests](test_return.py) use high precision and an independent forward policy calculation. The checks do not prove floating point error bounds.

## Related Arguments

[The planning error lemma](https://www.jmlr.org/papers/volume20/18-339/18-339.pdf#page=28) expresses a greedy planner's prediction error by its accumulated Bellman errors. [The offline learning analysis in Lemma A.1](https://arxiv.org/pdf/2012.15085#page=32) uses an extended value difference identity that includes a policy comparison. [The policy invariance argument](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf) studies reward shaping by a potential. The calculation here uses two evaluations of one perturbed problem to bound a raw payoff. It needs no match between the derivative of F and the action probabilities.

Run from the repository root with Python 3.11 or newer and its standard library.

```sh
python3 -BS -m unittest discover -s crates/bench/compare/compute/parallel/payoff
```
