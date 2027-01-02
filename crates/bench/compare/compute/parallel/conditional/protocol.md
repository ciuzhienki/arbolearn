# Conditional Simulation Before a Policy Update

Freeze this design before enumerating the tables. The equations and the examples that motivate them are known. This is an analytic check of an operator. It uses no fitted parameters, simulation seeds, or held-out tests.

## Decision

Choose a known payment of 1/8 or enter. Entry reveals a uniform label h. At h choose zero or a return of +1 or −1. The positive sign has unknown probability q at this label. Take the mean over signs first. At both decisions maximize expected return less t times the Kullback--Leibler divergence from the uniform prior to the new policy. Propagate the raw expected return of that policy. Use no prediction vote, unit discount, and the same t at both levels. Track the entry probability at the root and also a greedy choice that stays out on ties. Score the choice using the true continuation under this local policy.

## Claims to Check

1. With fixed chance masses and full action coverage, reducing sign counts by label gives the same values and probabilities as solving the explicit graph. Pooling complete path weights can reverse a decision.
2. Even with all labels available, limiting the number of fresh signs per label limits the precision of the mean entry estimate. Test the moment argument with matching laws up to three signs. At two or three signs, check that the centered quadratic attains the exact lower bound `1 / [16 (t + sqrt(1+t²))³]` on worst absolute bias. Separately evaluate the lower bound on greedy regret for 65,536 labels at t = 1.
3. At n signs, estimate powers of one minus the squared mean using distinct pairs. Keep terms through floor(n/2) in the square root expansion around the largest squared gap. Make the first term the secant through both endpoints. Center the estimate by adding one fourth of the smaller of the remaining coefficient sum and the maximum error of the original secant. Check the bias and variance bounds. Do not clip. A correction can leave the empirical payoff range.

## Comparisons

Take two labels and enumerate all combinations below.

- The pairs of positive sign probabilities in eighths are `(0,8) (4,4) (2,6) (3,5) (4,6) (1,5) (3,4) (5,7)`.
- Use penalties 1/4, 1, and 4 and n = 2, 3, 4, 8, 16, and 32 signs per label. Query each label once by index and take n fresh independent continuations from each. All other rewards and the priors are given. Every rule costs two label accesses and 2n random transitions.
- On these same counts compare the paired correction to substituting the sample mean, to deleting each sign in turn for a jackknife correction, and to the best fixed smoothing in hindsight. For the last control add a count to each sign before taking the mean. Choose from 0, 1/8, 1/2, 1, and 2 by least mean squared error of the entry value across the eight pairs at each (t, n). Prefer the smaller count on ties. Only this retrospective control can use the scores for selection.

Measure signed bias, variance, and root mean squared error of the entry estimate, root probability error in absolute value, chance of the wrong greedy choice, expected greedy regret, and chance of regret at least 1/8. Keep the largest possible regret with positive probability. Report wins, ties, and losses against each control by absolute bias, mean squared error, and expected regret. Show reversals. Treat cells as dependent calculations. No confidence intervals or production recommendations follow from them.

## Checks and Stop

Use binomial probabilities and decimal arithmetic with at least 50 significant digits. Use absolute tolerance 10⁻³⁰ for ties in the grid. Check the scores again at higher precision. Check tiny cases independently by listing ordered signs, by counting pairings, and with the existing graph solver to 10⁻¹². Resolve any disagreement above tolerance before reporting. An improvement in bias alone gives no reason to change search defaults. Stop after this calculation. Further screening would need a case for reducing decision loss or real work under broader assumptions.
