# A certificate for every remaining check

Start at an accepted binary64 continuation V including zeros at terminals. Write A(V) for all the scores from the library, and F(V) for the vector of row maxima with the same order and terminal convention. Work in round-to-nearest arithmetic with gradual underflow. The arguments below bound real differences of the computed values. Always evaluate the winning score again in the ordinary arithmetic and order.

### Uniform finite radius

Use the [scoring bound](../../sweeps/bound.md#error-in-one-score) for the model's legal actions, with b at least machine epsilon, each stochastic law length times epsilon and its rounded mass discrepancy. Require b below 1/64. Set K = 32b. Use the real reference with each stored positive law divided by its exact mass and the actual machine coefficient for its discount. For a normal positive radius M covering the rewards and inputs and at most MAX/16, a single evaluation differs from this reference by at most 11bM. This includes the equal-return and exact-recovery paths. The error of the difference between two evaluations is bounded by KM. The individual evaluations and intermediates remain finite in this range.

For 0 < γ < 1, let r be the largest magnitude of any immediate reward and require 1 − γ − K > 0. Choose

```text
M ≥ max(MIN_POSITIVE, ‖V‖∞, r / (1 − γ − K)).
```

The real score has magnitude at most r + γM because the coefficient on each continuation is between zero and γ. Adding the one-evaluation error gives a bound of M. If any guard fails, leave the table dense. Otherwise induction places **every later continuation and every score** within this radius. This is needed even for actions that would lose. An overflowing loser in an unprotected table would make the ordinary operation return an error.

### Span

Partition the states so every state in a class C sends **all** its legal outcomes into the same class φ(C). The single class always works. First suppose all states are live and every coefficient equals γ. For Δ = F(V) − V set σ to the largest within-class span of Δ. For any later input W let S be the largest within-class span of W − V.

For actions in C the real changes lie between γ times the smallest and largest offsets in φ(C). Nonnegative normalized probabilities preserve this interval. Enlarge it by KM on both sides for the computed changes. The change of a row maximum lies in the same interval even if its maximizer differs. Since

```text
F(W) − V = Δ + F(W) − F(V),
```

the new largest span is at most σ + γS + 2KM. It starts at zero, so every later S is at most (σ + 2KM)/(1 − γ). For the two scores of any pair of actions in the same row, the change of their gap is therefore bounded by

```text
Wgap = (γσ + 2KM) / (1 − γ).
```

This bounds a whole sequence by comparing each input to V. It does not accumulate the same rounding term once per future sweep. If there are terminal states or variable branch discounts, use one global class with an additional permanent zero in each span. The range now contains zero. All coefficients from zero through γ preserve the increment enclosure, and terminal offsets are zero.

Where the largest score exceeds the second largest by strictly more than Wgap, a single index suffices at all subsequent checks. Ties including opposite zero signs cannot qualify. Repeatedly scoring only that action in the same operation order returns exactly the same bits. Full evaluation elsewhere then reproduces the next continuation and residual by induction. This holds even when the solver stops at its limit, and even if it never converges. A later certificate can use the same proof with the continuation at that point.

### Enclosures and failures

Compute denominators with downward enclosures and positive error and radius terms upwards. Enclose Δ by the preceding and following floating values of each difference. When comparing a rounded gap directly with an upward representable threshold, strict inequality suffices by monotonicity of rounding. With any invalid enclosure fall back to the ordinary scan. The following examples use γ = 0.9 and a zero anchor.

* The two successors x and y of s both gain zero initially. Let x go to u, y to w. Let u earn one forever and w zero. Give the action to y an immediate one and the action to x zero. The initial unit gap reverses. Grouping x and y while leaving u and w in disjoint classes would miss this reversal.
* Let p earn one forever. At s compare an immediate one with discount zero to a zero-reward transition to p. The initial increments at p and s are both one. Omitting the extra zero gives a spurious zero span.
* At s let two actions both reach p, with immediate rewards the predecessor of one and one in that order. The second wins initially. The rounded scores can tie as p increases and the solver must choose the first. Even zero span needs a rounding allowance.

### Prior work and the contract

Elimination of actions using bounds on optimal values has a long history. See [identification of optimal policies, section 5](https://www.kybernetika.cz/content/2010/3/558/paper.pdf) and [SwiftVI, sections 2 and 3](https://cs.au.dk/~pavlogiannis/publications/papers/mlsys25.pdf). The [authors' heap implementation](https://github.com/constantinosskitsas/SwiftVI/blob/master/VIH_algorithm.cpp) uses a different initialization and convergence test. [Turnpike results](https://arxiv.org/abs/2502.05375) also relate finite-horizon choices to eventual optimality. Here the criterion concerns the winner of each future **computed** Bellman check, including checks before convergence. A proof about the infinite-horizon optimum alone does not guarantee this property. No priority or performance claim over those methods follows.
