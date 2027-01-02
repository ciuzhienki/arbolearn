# How Much Can One Leaf Settle?

**Continue for graphs with shared outcomes.** Two root actions can depend on the same unresolved decision. Its contribution to their difference can vanish before either value is known. In a constructed example with uniform inputs and free scheduling, using the difference takes 1.5 unit-cost leaf evaluations on average. The best order using a separate interval for each action needs 2.5. With switches that survive subtraction, even exact knowledge of every single query's benefit can allocate a two-query budget arbitrarily badly.

This [mechanism check](protocol.md) assumes a complete graph like the [fixed support study](../../parallel/factor/README.md), with some terminal values still unknown. It asks which value to compute. [Changing backup penalties](../../parallel/envelope/README.md), [opening paths from a start state](../quotes/README.md), and [revealing forecasts](../propagation/README.md) answer different questions.

## What the Planner Can Promise

Every leaf is one fixed number in `[−1,1]`. Known finite bounds can be absorbed into the incoming affine maps after choosing a common payoff unit large enough to keep absolute scales at most one. Each query reveals the number everywhere it occurs. The feasible set is a box over distinct leaves. Internal choices maximize or minimize the exact continuation under each assignment. Chance branches use known probabilities. An edge pays its reward plus a signed discount times its child's value. A root must choose now, before unresolved values become known. Its continuation may use the full assignment.

For a root with action scores Q, define

```text
R = min over a of max over z and b of (Q_b(z) − Q_a(z)).
```

The maximum includes staying with a. Choose the first minimizing slot and stop at zero. This certifies an optimal action including ties. A minimizing root can negate every score. For several roots in common units add their certificates. The worst assignments may differ. Their sum bounds simultaneous loss and can overstate its true maximum.

A query at leaf i produces a smaller feasible set for each possible answer t. Report the **least**, **mean**, and **largest** decrease in total R. Only the mean needs a law, here a uniform draw independent of other leaves. This mean concerns the certificate. For example, comparing one unknown leaf with zero gives a certain decrease of one. The actual expected loss before querying is only 1/4. If only one unknown remains, asking it always clears every gap.

## Subtract before Choosing a Layer

[Propagate intervals](resolution.py) in topological order. Keep a hard choice if its entire interval wins against every rival, allowing ties. For a binary root send weights +1 and −1 down its two actions in reverse order. Add incoming weights at each state before multiplying by discount and chance mass. A zero total can skip even an unresolved choice. A surviving ambiguous choice ends this fast test. Otherwise the exact score difference has form

```text
D(z) = d + sum c_i z_i       W = sum |c_i|       R = max(0, W − |d|).
```

Choose the first action for nonnegative d. Query the leaf with the largest remaining absolute coefficient. Update d and W. This order maximizes the guaranteed reduction at every budget. Under independent identical laws **after orienting each leaf by its coefficient sign**, it also maximizes the probability of stopping by every deadline. With mixed signs an identical but asymmetric original law can reverse the ranking. See the [proof and limits](proof.md).

Consider three leaves x, y, and z. A shared maximum gives `|x|`. A minimum gives `min(−y, 2)`, followed by negation. Equal chance weights give two action values

```text
A = |x|/2 + y/2        B = |x|/2 + z/4.
```

The direct decision has R = 3/4. Comparing contributions by absolute path weights would count x twice.

| First Query | Guaranteed | Uniform Mean | Largest Possible |
| --- | ---: | ---: | ---: |
| Shared x | 0 | 0 | 0 |
| Deeper y | 1/2 | 11/16 | 3/4 |
| Shallow z | 1/4 | 3/8 | 1/2 |

Ask y first. Stop whenever `|y| ≥ 1/2`, otherwise ask z. This costs at most two calls. With separate exact action intervals, no single query suffices. Every certificate needs y. When `|y| < 1/2`, knowing x and y leaves the winner open. Knowing y and z leaves the intervals overlapping because the shifts differ by less than 1/2. The optimal separate check therefore needs three calls on that half of the uniform inputs. Asking y and x, then z only if necessary, achieves the lower bound. This comparison grants exact marginal bounds and free scheduling to both sides.

## When Several Roots Compete

For disjoint binary affine differences, [allocate](resolution.py) an integer budget by combining the guaranteed gains of prefixes. For `(1+x+y)/2` against zero, one query guarantees nothing and two guarantee 1/2. A separate root offering `z/8` against zero guarantees 1/8 with one call. Give it the sole call at budget one. Give both to the first root at budget two. This static plan optimizes the guarantee alone. For the first root in isolation it returns an empty plan at budget one, even though asking x reduces the certificate by 3/8 on average.

For shared leaves, ask what happens under **the same answer**. Take differences `(1+x+y)/2` and `(1−x+z)/2`. Each root alone guarantees zero improvement from asking x. The **sum of local certificates** starts at one and falls to `|x|/2`. Giving the second root a separate copy of x removes the guaranteed gain. So does changing its minus sign to plus, even though all coefficient magnitudes stay fixed.

### One Assignment for All Decisions

Suppose the planner instead minimizes the worst total regret under one joint assignment. Both roots prefer the first action. For fixed x, choosing both first actions loses at most `max(0, −x/2) + max(0, x/2)`, attained at y and z both equal to −1. Before asking x, this objective already costs at most 1/2. Choosing a second action anywhere risks losing 3/2 there alone. Knowing x still leaves a worst total of `|x|/2`.

| Reduction After the Shared Query | Guaranteed | Uniform Mean | Largest Possible |
| --- | ---: | ---: | ---: |
| Sum of local certificates | 1/2 | 3/4 | 1 |
| Worst total regret | 0 | 1/4 | 1/2 |

An independent query clearing 3/8 loses on both guarantee and mean under the first criterion and wins on both under the second. This [additional check](proof.md#joint-decisions) can even change which actions the planner should commit to. The original budget tests measure summed local certificates.

## Where Single Queries Fail

Compare zero with `min(1/2, |x−y|/2) − 1/4`. For every x, setting y equal to x reaches the lower extreme. Choosing the farther endpoint reaches the upper extreme. The same holds with x and y exchanged. Neither leaf has any possible immediate gain. Both together clear 1/4.

Add a separate decision between zero and `e z`, with `0 < e < 1/4`. Any rule maximizing one of the three immediate gains buys z first. Two calls then clear only e. Buying x and y instead clears 1/4 for every answer. The ratio can approach zero. A zero one-step gain cannot justify stopping with a positive gap.

## Scope and Checks

The [rational oracle](oracle.py) handles hard switches and more actions. Its work can grow exponentially. A [linear pass](proof.md#surviving-switches) gives a cheaper upper bound per leaf. The [tests](test_resolution.py) compare the oracle with the faster calculations and enumerate adaptive schedules on small grids. Run from the repository root with standard-library Python 3.11 or later.

```sh
python3 -BS -m unittest discover -s crates/bench/compare/compute/width/resolution
```

This is [level 2, experiment](../../../../../../docs/alpha/foundations.md#what-can-enter-the-library). Keep the search default and the [existing proof rules](../../../../../../docs/design/bounds.md). A next test needs an actual graph where exact leaves cost enough to repay the extra pass. Measure how often the reverse calculation succeeds and compare total decision time against direct solving and ordinary early stopping. No result here covers noisy estimators, hidden replies, unequal query costs, or histories that invalidate reuse.
