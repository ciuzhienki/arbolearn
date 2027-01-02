# When Continuous Menus Need More Than Coverage

**A dense menu with the correct prior can still choose the wrong control.** For two deterministic systems, recursive search with one visit per first action leaves mean regret 5/216 in the limit. Even an exact continuation estimate can lose its advantage after another probe. These are exact examples for the [modal action of our recursive implementation](../segments/layout.rs). They say nothing about the speed of [recursive Monte Carlo tree search](https://proceedings.mlr.press/v306/howard26a.html).

## The Control Problem

Both actions u and v range over the real interval [−1, 1]. Start at x uniform on that interval. Set y = x + u. The total cost is u² + v² + (y + bv)². The gain b is 1/2 or 2. Completing squares gives

```text
u* = −x/(2 + b²)                 A = (2 + b²)/(1 + b²)
v*(y) = −by/(1 + b²) = −2y/5    J* = x²/(2 + b²)
J − J* = A(u − u*)² + (1 + b²)(v − v*(y))².
```

Both optima are feasible and the same feedback v*(y) works for either gain. This lets us score a first choice under a legal continuous continuation. Also score execution with the nearest menu point to v*(y). This second rule is optimal for each u under the restricted second menu. The best first actions can differ between the two executions.

### What Can the Planner Know?

In the [fixed simulator tasks](protocol.md), a query of the first transition returns the same state, reward, and Hold estimate −y² for either gain. Give the tasks equal weight. Any procedure seeing only these results must make the same distribution of first choices U conditional on x. Averaging over b gives the following conditional regret with optimal feedback, for any such choice.

```text
E_b[J − J* | x, U] = 3/2 (U + x/3)² + x²/36.
```

Thus mean regret is at least **1/108**. Any random proposals or prior corrections independent of b face this limit. The bound ends when the planner gets information about b. For example, a simulator accepting any continuous action allows a query at u = −x followed by v = 1. The second cost 1 + b² identifies the fixed gain in two transitions. Solving analytically after that uses knowledge of the family. A menu may exclude this probe.

In a **hidden gain** task, redraw b independently for the deployed episode. Simulations cannot reveal this draw. The feasible optimum is U = −x/3 with mean cost 1/9. The mean 11/108 uses advance knowledge of b. The gap 1/108 is the value of that information. Subtract it from the mean regret of a gain-independent rule to compare with the feasible optimum under continuous feedback. In the **known model** diagnostic, Exact instead receives b to compute −y²/(1 + b²). An exact predictor supplies extra information.

## Where Does the Error Enter?

On m uniform midpoint controls use n = m logical transitions and one extra root prediction. Recursive search K with equal weights gives every first choice one credit. Its modal action maximizes the estimated reward for any positive regularization strength. Exact chooses nearest to u*. Hold chooses nearest to −x/2. The covering radius is 1/m. As it vanishes, Hold's regret tends to 1/540 at b = 1/2 and 2/45 at b = 2.

For m divisible by four the interval of target actions [−1/2, 1/2] comprises whole cells. Conditional on the selected midpoint U, the error e = U + x/2 is uniform on [−1/m, 1/m]. Substituting x = 2(e − U) into the conditional regret gives mean **5/216 + 1/(6m²)**. A perfectly uniform physical prior cannot remove the first term.

For each execution subtract J* from the best achievable menu cost to get the floor. Subtract the same menu cost from the chosen cost to get the excess. Add floor and excess to recover regret. Means below integrate over every x and weight the two systems equally. Entries are rounded to six decimals.

| Width | Root Floor | Hold Excess | Hold Regret | Joint Floor | Hold Joint Excess | Exact Joint Excess | Pair Root Excess |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.189815 | 0 | 0.189815 | 0.450231 | 0.250000 | 0.250000 | 0.100000 |
| 4 | 0.033565 | 0 | 0.033565 | 0.075231 | 0.031250 | 0.031250 | 0.012500 |
| 8 | 0.006612 | 0.019141 | 0.025752 | 0.021032 | 0.020020 | 0.003906 | 0.001563 |
| 16 | 0.002022 | 0.021777 | 0.023799 | 0.005041 | 0.022705 | 0.001465 | 0.000586 |
| 32 | 0.000484 | 0.022827 | 0.023311 | 0.001333 | 0.023010 | 0.000305 | 0.000122 |

Root columns use continuous feedback. Joint columns restrict both actions. Exact has zero root excess. Pair tries each u followed by the nearest menu feedback and minimizes total cost. It has zero joint excess. With unrestricted feedback the analogous controller attains the root floor instead. Either controller needs 2m simulated transitions and 2m + 1 prediction rows under the same interface. Both exploit the common feedback law. Real deployment always costs two more transitions. Blind rounds −x/3 to the first menu without querying the simulator. At m = 32 its continuous mean regret against the feasible hidden optimum is 0.000502. [The calculator](review.py) prints each gain separately and always uses J* as the reference, including for Blind.

## A Sufficient Condition

Let S contain the visited first actions. Write h for their covering radius, ρ for their largest prior weight divided by their smallest, and ε for the range of the errors in their estimated action rewards relative to continuous optimal continuation. For positive weights, the [recursive posterior](../segments/kernel.rs) on S has normalized prior w and probabilities

```text
p_i = w_i / (d + (max Q − Q_i)/λ),    λ = c/√n,    0 < d ≤ 1.
```

For a mode i and any estimated maximizer j, comparing `p_i` and `p_j` gives `Q_j − Q_i ≤ λd(w_i/w_j − 1)`. A candidate within h of u* loses at most Ah². Comparing the mode with that candidate gives

```text
continuous regret ≤ Ah² + ε + λ(ρ − 1).
```

Reading out the largest `p_i/w_i` removes the last term because it maximizes estimated Q among visited actions. This neither creates missing visits nor bounds ε. Coverage of the generated menu alone can overstate coverage of S. These are sufficient bounds in exact arithmetic. They do not tell an online controller how large the estimation error is.

For uniform menus, **n = m(m + 1)** visits every first action and every pair once. Each first action has one prediction vote and m second actions. Summing the posterior identity gives `max Q − E_p Q = λ(1 − d) ≤ λ`. The second menu loses at most (1 + b²)/m². Hold overestimates continuous continuation cost by at most 4b²/(1 + b²), and Exact has no such error. All three cost errors are nonnegative. Thus for either critic

```text
ε ≤ [4b²/(1 + b²) + m((1 + b²)/m² + c/√m)]/(m + 1).
```

This schedule suffices for convergence at fixed c. Pair shows why the quadratic budget need not be necessary for structured tasks.

## Two Finite Failures With the Gain Known

1. **More visits.** Set b = 1/2, x = 1/8, and both menus to ±1/2. At n = 2 the exact costs are 29/80 and 9/16, so K chooses the negative action. At n = 4 each child averages the exact estimate and one second probe. If both probes take the negative action, the backed costs become 401/640 and 77/128. K now picks the positive action. With independent uniform offsets this event has probability 1/4. Each other action pair leads to the correct choice. The extra mean losses are 1/20 under continuous feedback and 1/32 under menu feedback. A fixed hash key is a deterministic case, with no assumption about frequencies across keys.
2. **Correct masses.** At b = 1/2 and x = −1/2 map uniform proposal cells through t + (1 − t²)/4. The two mapped midpoints are −5/16 and 11/16. The uniform physical masses of the mapped cells are 5/8 and 3/8. With one visit each and n = 2, Exact favors the positive action by 1/8. The posterior mode favors the negative action when λ/2 > 1/8, by the derivative at equal probability. K1 incurs extra losses 1/8 and 7/32. K0.25 and the ratio readout choose correctly. These weights describe deterministic cells. [Correcting independent proposals](../../../../../../docs/design/continuous.md) has separate sampling assumptions.

## Reproduction

Run in this directory with Python 3.11 or newer. The exact calculation requires no worker or records. It integrates lower envelopes after dropping a shared quadratic. The tests separately enumerate all pairwise intersections on small menus and apply exact quadrature inside each resulting interval.

```sh
python3 -BS test_control.py
python3 -BS review.py
```

To check a trusted CPU executable from the [arena build](../../../../measurements/samples.md) (`../arena/freeze.json`), run the following or pass an existing worker to the last command.

```sh
mkdir -p ../../../../../archives/lab
work=$(mktemp -d ../../../../../archives/lab/continuous.XXXXXXXX)
python3 -BS ../segments/build.py --work "$work"
python3 -BS fixtures.py --worker "$work/segments"
```

The optional [fixtures](fixtures.py) check 438 inputs across K0.25, K1, T16, R16, and M16. Each method uses 75,284 logical transitions and 75,722 prediction rows. Every departure from the final absorbing row is charged. The shared fixture tables contain 209,712 action entries including padding. Building all entries would itself require model access in an online implementation. The [65-digit reference](../segments/oracle.py) checks recursive counts, depth, padding, probabilities, and root values. The three other controls check the shared interface, budgets, and regret decomposition. These tests do not rank planners, estimate population win rates, or measure accelerator throughput.
