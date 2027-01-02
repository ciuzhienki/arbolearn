# What the Proposal Corrects

[The authors of the auxiliary particle filter](https://scholar.harvard.edu/files/filterSim.pdf) use an auxiliary index to favor likely ancestors. The [particles implementation](https://github.com/nchopin/particles/blob/master/particles/core.py#L275-L288) adds a look-ahead score to the selection weights and removes its effect after selection. Here the signal comes from the simulated prefix. There are no future measurements or likelihood evaluations. The proposal changes only which simulated ancestors continue.

[Controlled sequential Monte Carlo](https://arxiv.org/pdf/1708.08396#page=9) relates an optimal change of path law to a backward recursion. [Whiteley and Lee](https://arxiv.org/abs/1210.0220) analyze the growth of variance for a twisted particle system. We ask about finite-horizon risk under a fixed, imperfect guide. [Experiments with more expensive proposals](https://arxiv.org/abs/2208.04288) show why costs beyond population size matter. The quota control uses the idea of preserving mass within bins from [weighted ensemble sampling](https://arxiv.org/abs/0810.1963).

## Conditional Mean

Let `μ f = Σ wᵢ f(xᵢ)` denote an unnormalized empirical integral. For the proof x includes private state as well as visible information. The proposal only sees the latter. Given the population, draw N parents with replacement using `rᵢ = wᵢ bᵢ/S`, where `S = μ b` and b is strictly positive. Each child receives `wᵢ/(N rᵢ)` and propagates independently from the chosen parent through a block with kernel K.

The expected contribution of all children of i is `N rᵢ wᵢ (Kf)(xᵢ)/(N rᵢ)`. Summing gives `E[μ′ f | population] = μ(Kf)`. Repetition proves that the absolute terminal mass of failures is unbiased. The same cancellation holds in a fixed quota class using its own slot count and conditional probabilities. A zero proposal probability for a positive mass parent would invalidate the proof. For one particle the sole choice has probability one, its mass never changes, and all global guides reproduce ordinary simulation.

A random total mass has mean one. Dividing by it changes the estimator. Paying for a fresh deployment also matters. If the estimated risk is below the price threshold, the actual expected payoff is still `1 − 64p`. An unbiased estimate alone makes no promise about the sign of the action improvement.

## When an Alert Helps

Consider one selection before an independent binary terminal draw of conditional risk θ. For this calculation write E for the average over N equally weighted, fixed parents. With guide b, the variance of estimated risk is `(E[b] E[θ/b] − E[θ]²)/N`. By the Cauchy inequality the product is minimized at `b ∝ √θ` for positive risks. At a zero risk the corresponding optimum can be approached by taking a positive floor. With only an observed class, the same argument uses the conditional mean risk for that class. The study's two fixed scores are proxies. Computing the theoretical optimum would require information the planner lacks.

Keeping every parent once has variance `E[θ(1−θ)]/N`. Subtracting the best proposal variance gives `(Var(√θ) − Var(θ))/N`. With two distinct positive risks this is strictly positive whenever their square roots sum to less than one. For a constant risk the optimum ties ordinary simulation, and a varying guide increases variance.

For example, fix two parents with risks `1/16` and `1/256`. True average risk is `17/512`. Giving the first four times the selection weight is optimal. Reversing the alert preserves the target and harms estimation. In each case a single simulated failure is enough to decline.

| Choice of Parents | Risk Variance | Acceptance Probability |
|---|---|---|
| Keep both once | `8190/524288` | `61200/65536` |
| Alert on higher risk | `6111/524288` | `59049/65536` |
| Alert on lower risk | `20511/524288` | `63504/65536` |

The contract's expected payoff if accepted is `−9/8`. The good alert improves the decision by reducing acceptance. With the same good alert, normalization changes the mean risk estimate. The high-risk parent's expected share of normalized mass is `88/125` instead of `1/2`. Its share is one if selected twice and `1/5` if selected once.

One lower-variance strategy can still accept after observing a failure. Consider Late at width 32 with k alerts at step 24. A child of an alert has mass `(1 + 3k/32)/128`. For one through ten alerts this is below `1/64`. If only such a child fails, Late accepts. Direct rejects with the same count of failures. Acceptance loses expected return in a world with true risk above `1/64`. This example compares decisions at a given count. The count itself can change with selection.

## Repeated Selection

For two test functions f and g the conditional product has a term for distinct children and a term for the same child.

```text
E[μ′ f × μ′ g | population]
    = (1 − 1/N) μ(Kf) μ(Kg)
      + μ(b) μ(K(fg)/b) / N
```

Distinct slots are conditionally independent even when both can select the same parent. A single child contributes a squared importance weight. Both products above refer to the **same** population. A product of two unconditional means would discard dependence across generations.

Following the idea of [second moments on pairs](https://arxiv.org/abs/1602.02279), [the offline calculation](moments.py) propagates `E[μ ⊗ μ]` on a finite state space. From pair x and y, the distinct term advances each independently. The common term advances y once with factor `b(x)/(N b(y))` and places the result on the diagonal. The resulting measure integrates to the expected squared total mass. It need not integrate to one. The first block starts at a deterministic point with no actual selection. Blocks between selection times compose directly. This calculation applies to the absolute global estimator. The fixed quota and ratio readouts need their own analysis.
