# What the Tangent Supports

For a positive prior p and a fixed penalty λ, each state chooses π to maximize `π·Q − λ KL(p || π)`. The [variational identity](../duality/reference.md) gives the raw payoff and its score derivative.

```text
πᵢ = λpᵢ / (z − Qᵢ)       where Σᵢ πᵢ = 1 and z > max Q
F = π·Q = z − λ
∂F/∂Qᵢ = μᵢ = (πᵢ²/pᵢ) / Σⱼ (πⱼ²/pⱼ)
```

Differentiating the normalization gives μ. The gradient of the maximized **penalized** objective is π. The [local test](test_solver.py) separates the two. With penalty one, prior 1/5 on action one, and scores (0, 5/6), action one wins on score. Its probability is 2/5 and its derivative weight is 16/25.

## What Propagates across Time

Let x be the difference between next values, state one minus state zero. Removing their common offset gives scores `Q(s,a) = r(s,a) + P(s,a)x`, where P is the probability of reaching state one. Write Fₛ for the resulting raw payoff and `D = F₁ − F₀`. Each scan replaces D at the current guess u by `D(u) + b(x − u)` and composes the affine maps in time order.

- Newton uses the difference of the two μ averages of P. The tangent supports each convex Fₛ from below. Subtraction loses that guarantee.
- Posterior uses π averages of P. Each line through Fₛ then evaluates its current policy at a different input.
- Midpoint uses equal weights for the slope. The intercept still depends on the local solve.
- Jacobi skips the affine update and applies D to the previous guesses in parallel.

[Li and colleagues, Theorem 1](https://arxiv.org/pdf/2310.07211v2#page=6) connect Newton steps with policy iteration for a regularized Bellman equation. The distinction here is which objective gives the propagated payoff. [Särkkä and García-Fernández, Lemma 16](https://arxiv.org/pdf/2104.03186v2#page=8) analyze parallel scans for finite state control with sufficient processors. Here each scan solves one affine approximation. The number of approximations needed for accuracy can grow with the horizon.

## A Readout Can Exceed the Reference

Consider three final decisions with uniform priors and penalty one. For scores (0, x) let `f(x) = (x + √(1 + x²) − 1) / 2`.

1. The last decision returns zero in state zero and one in state one for either action.
2. At the middle decision, state zero offers (0, x) and state one offers (1, 1) after removing the common offset.
3. At the first decision, both states offer (0, x) after the same removal.

With zero initial guesses, one Newton update uses `f′(0) = 1/2`. The last difference is one. The middle tangent gives difference 1/2, above the true `1 − f(1)`. The [readout](solver.py) recomputes the offset at the updated inputs. With `a = f(1)`, the three results at the first decision are

| Quantity | Calculation | Value |
| --- | --- | ---: |
| Recursive reference | `a + f(1 − a)` | 0.87456 |
| Readout | `a + f(1/2)` | 1.01612 |
| Return from executing the reported policy | `a + 2f(1/2)(1 − a)` | 0.88812 |

Action one receives probability `2f(1/2)` under the reported policy. Its actual continuation advantage is `1 − a`. Even the reference optimizes a local penalized choice, so another policy can earn a larger raw payoff.

## What the Original Bounds Check

For each level, `K = maxₐ,ᵦ |P(1,a) − P(0,b)|` bounds the magnitude of the difference slope. All pairs matter. Reset gives 1/2, while matching action indices would give 1/4. Starting at zero terminal error, multiply the next error bound by K and add the absolute local residual. Given next input error at most e, the gap error is at most `w = |P(s,1) − P(s,0)| e`. The probability bound is `min(1,w/λ)`. The value bound sums `e maxₛ,ₐ P(s,a)` over all levels. This can count a single residual many times.

The [scorer](scoring.py) allows `10⁻⁹` for disagreement between real arithmetic bounds and numerical checks. Only the serial solutions have a separate integer interval check. The gate compares greedy choices against a reference unavailable during inference. It records a nonstructural choice as uncertain when the absolute computed gap is at most w. None of the qualifying rows had such uncertainty, though the gate would allow it.
