# A Branch after Two Alerts

The [fixed branch counts](deadline.md#opportunity-on-the-specified-deadline) leave too little information per step on the hidden deadline. A planner can instead pay only when earlier public observations suggest unresolved work. This exact example saves expected transitions for a given estimation variance under reliable signals. It also shows why a lower variance can make the decision worse.

## What the Planner Sees

Each complete path has three alerts Y and a terminal failure indicator F. When the first two alerts are both one, have the simulator copy the entire prefix at step 16. Run an extra eight steps with independent randomness through the third alert Y′. The original path continues unchanged. Use the fixed score

```text
B = Y₁ Y₂
D = B (Y₃ − Y′)
score = F − D/8.
```

Set D to zero when skipping the extra branch. The two alerts in D have the same conditional mean, including on a prefix that has already resolved. The score is unbiased. This rule uses neither retention nor accuracy. It needs a simulator that can produce a short independent branch on demand. The number of extra branches varies across batches.

## Exact Costs and Decisions

Use the [deadline parameters](deadline.md), with block retention u, sensor accuracy a, failure probability p, and `w = au + (1−a)(1−u)`. The probability that the branch runs and the prefix is active is b. The total branch probability is g. The other terms in g correspond to resolution during or before the second block.

```text
b = u²a²
g = b + u(1−u)a(1−a) + (1−u)(1−a)²
t = b w(1−w) + (g−b)a(1−a)
c = p a² (a−w)
Var(score) = p(1−p) − c/4 + t/32
```

Given the prefix, D is a difference of independent identical binary draws when B is one. Thus `Var(D) = 2t`. Given a terminal failure, both earlier reports were alerts with probability a². On that event the main third alert has probability a and its sibling probability w. This gives `Cov(F,D) = c`.

The coefficient 1/8 reduces variance exactly when `8c > t`. For a counterexample keep the first three blocks and make resolution certain in the last block. Then F always vanishes while the score still has variance `t/32`, positive for the reliable reports here.

With reliable reports the branch runs on 9.28% to 19.86% of paths. Expected steps increase by a factor `1+g/4`. Multiplying this by the variance ratio gives 0.9575, 0.9564, 0.9613, and 0.9717 in increasing order of retention. Copying, extra sensor calls, and scheduling would consume some of this narrow margin. With uninformative or reversed reports the covariance is zero or negative and variance rises. These comparisons use expected transition counts. No fixed cap or service time advantage follows.

For N independent scores, accept if their mean is strictly below 1/64. Each integer `8F−D` belongs to `{−1, 0, 1, 7, 8, 9}`. The [test](test_control.py) enumerates their rational probabilities. Add one to each integer and convolve N times. Sum the coefficients at indices strictly below `9N/8` to obtain acceptance A. Return is `A(1−64p)` and the probability of accepting and missing the deadline is `Ap`. The table averages these exact quantities over the four retention rates at equal width.

| Reports | Return at 32 | Loss at 32 | Return at 128 | Loss at 128 |
|---|---|---|---|---|
| Independent simulation without branches | −0.05761 | 0.9155% | 0.06838 | 0.4402% |
| Reliable | −0.05375 | 0.9025% | 0.06621 | 0.5618% |
| Uninformative | −0.05755 | 0.8892% | 0.05461 | 0.5837% |
| Reversed | −0.05782 | 0.9077% | 0.05688 | 0.5793% |

At width 128 independent simulation rejects when two paths fail exactly. A positive total D can push that tie into acceptance. With reliable alerts return fell and severe loss rose. At width 32 declining every request still earns more. This result depends on the coefficient, strict threshold, widths, and model.

## Matching the Step Budget

Use reliable reports throughout. The gate costs `32N + 8K` transitions where K has the binomial law with N trials and probability g. The matching [simulator convention](../twisting/protocol.md#work) charges all steps even after resolution. Branches on already resolved prefixes account for probability `g−b` per path. A simulator that stops early needs different accounting.

An alternative spends its extra steps on complete independent paths. When the **first path alone** raises both alerts, add N/4 full paths. Otherwise add none. This matches the gate's expected transitions in every retention cell and its maximum of 40N. It never needs the alert probability. Let F₁ be the first outcome and m the number of other paths. Use

```text
m = N − 1 + B₁ N/4
estimate = [F₁ + (N−1) × mean of the other m outcomes] / N.
```

Keeping the first weight fixed protects against dependence between F₁ and m. Given the first path the remaining mean has expectation p. The [exact check](test_control.py) conditions on both B₁ and F₁ and computes the binomial tail for the other m outcomes. Both rules cost the equivalent of 33.13 or 132.52 complete paths on average.

| Rule | Return at 32 | Loss at 32 | Return at 128 | Loss at 128 |
|---|---|---|---|---|
| Short branches | −0.05375 | 0.9025% | 0.06621 | 0.5618% |
| First path triggers extra full paths | −0.05141 | 0.8922% | 0.06856 | 0.4567% |

The complete paths gave higher return and fewer losses at both widths. Even a fixed 33 independent paths earned −0.05243 with 0.8931% loss, improving on 32 with branches at lower average cost. Extra full paths have different sensor counts, synchronization, and latency tails. These comparisons concern transitions alone.

## A Hard Limit

The chance of exceeding 32N steps is `1−(1−g)ᴺ`. It ranges from 95.56% to 99.92% at 32 and exceeds 99.9996% at 128. Keeping all triggered branches under this cap requires lowering the initial width to at most `floor(4N/5)`.

| Step Limit | Independent Paths | Return | Loss | Paths Allowing Branches | Return with Branches | Loss with Branches |
|---|---|---|---|---|---|---|
| 1,024 | 32 | −0.05761 | 0.9155% | 25 | −0.09840 | 1.0859% |
| 4,096 | 128 | 0.06838 | 0.4402% | 102 | 0.04936 | 0.6090% |

Discarding paths that trigger a branch beyond a per-path limit of 32 leaves risk `p(1−a²)/(1−g)`, below p here. A safe alternative for the mean reserves the main paths first and decides whether to skip each extra branch before seeing the third alert or either new draw. Use D equal to zero when skipping. Each difference remains conditionally centered. A shared cap changes the joint law, so the original convolution need not apply.

These calculations assume independent streams and exact copies of hidden state. They cannot verify a particular simulator. Defer a policy trial under this cost model.
