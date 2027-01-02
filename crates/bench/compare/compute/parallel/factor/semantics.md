# Policy Improvement on Fixed Evidence

[The reference](reference.py) takes one finite graph and a rule. The generator chooses the support, transitions, predictions, and evidence weights before the solve. All four rules can read the same graph. None calls a simulator, samples an action, or changes the evidence.

This separates generation from improvement whenever the graph is already fixed. A search whose next query depends on a backup can replay its final graph with a different rule. That replay cannot predict which queries the other rule would have requested.

## Graph and Readouts

Call `solve(graph, rule)`. Supply a dictionary with exactly the four arrays below. Arrays and rows are lists or tuples. The integer offsets are cumulative exclusive ends. Each range starts at the preceding end, initially zero.

| Array | Row | Meaning |
| --- | --- | --- |
| `levels` | Integer boundary | Starts at zero and ends at the state count. Each level is nonempty. |
| `states` | `(v, m, t, a)` | Prediction, prediction weight in [0, 1], positive local penalty, and action end. |
| `actions` | `(p, e)` | Positive prior weight and outcome end. Each action has at least one outcome. |
| `outcomes` | `(w, r, d, j)` | Positive outcome weight, local reward, signed discount in [−1, 1], and absolute successor index. |

Every row belongs to exactly one range of its parent array. Each successor lies on a strictly later level. It may skip levels. Several roots and disconnected components are valid. A state without actions is a leaf with `m = 1` and value `v`. Zero discount requires a real leaf index. The generator can put the terminal payment in the reward with zero discount, or in a leaf value with the appropriate sign. Count the payment once.

The result contains five fresh lists. `values` follows state order. `q` and `policy` follow the global action rows. `best` and `mode` give the first maximum of Q and of the policy respectively, as local zero-based slots at each state. Both are −1 at leaves. The policy can supervise a learner. Training on a single greedy or modal action changes that target.

## Calculation

In reverse level order, reduce each action's outcomes first. Normalize the action prior only over the supplied menu. Write `ρ` for normalized outcome mass and `b` for normalized prior mass.

```text
ρ_ao = w_ao / Σ_k w_ak
Q_a  = Σ_o ρ_ao (r_ao + d_ao V_j(ao))
b_a  = p_a / Σ_i p_i
R    = Σ_a π_a Q_a
V    = m v + (1 − m) R
```

The actor at each decision maximizes its own utility. For a single actor use the ordinary nonnegative discount. In a two-player zero-sum game, negate the discount on a change of perspective. Keep its sign on an extra turn. The reward is always in the parent's coordinates. The generator is responsible for the signs. One scalar cannot encode general-sum utilities.

The stochastic law is conditional on the chosen action. Its outcomes have no policy optimization. At a fixed level, all action reductions can run independently, followed by one policy calculation and value reduction per state. The only dependencies between levels are successor values. State rows can therefore be shared across incoming paths.

Let `M = max Q` and `g_a = (M − Q_a) / t`. With natural logarithms, the four rules are as follows.

| Rule | Local Objective or Constraint | Policy |
| --- | --- | --- |
| `prior` | Evaluate the supplied behavior | `π = b` |
| `max` | Maximize R | All mass on the first maximizer |
| `forward` | Maximize `R − t KL(π ‖ b)` | Normalize `b_a exp(−g_a)` |
| `reverse` | Maximize `R − t KL(b ‖ π)` | `π_a = b_a / (z + g_a)` |

Both penalized objectives are strictly concave on the positive simplex. For the forward direction the derivative at a missing action favors adding mass. In the reverse direction a missing action makes the divergence infinite. Equating the marginal objectives gives the exponential formula or the common value `Q_a + t b_a / π_a = M + t z`. Let `P*` be the total prior mass on actions that attain M. The sum `Σ b_a / (z + g_a)` decreases continuously from at least one at `P*` to at most one at 1. This identifies one root, including `z = 1` for a tie across the entire menu.

Only the raw expectation R enters the vote. Subtracting the penalty would implement another recursion. For example, a parent can take 0.68 or enter an equal-prior decision with rewards 0 and 1, unit penalty, and no prediction vote. Forward KL gives about 0.731 in raw reward and 0.620 after charging. Reverse KL gives about 0.707 and 0.613. Charging would reverse the parent's greedy action in both cases.

## What Is Exact

- **A finite graph.** Unfold the graph into one copy per path. Identical leaves have equal values. Inductively, copies of a state have identical conditional rows, local parameters, and successor values. They therefore have identical Q, policies, and values. Sharing their computation preserves the answer. The count of incoming paths never multiplies an outcome weight. Distinct outcomes can reach the same child with different rewards or discounts. Keep each mass in its own conditional sum.
- **Finite-horizon dynamic programming.** With every legal action represented, exact conditional laws and boundary values, consistent actor signs, and zero internal prediction weight, `max` is the Bellman optimality recursion by backward induction. Under the same conditions `prior` evaluates the given behavior. These statements cover observed sequential decisions with sufficient state. Missing support limits the claims to the represented choices.
- **Fixed recursive search.** In [Howard and Frankston, Algorithms 1, 3, and 8](https://proceedings.mlr.press/v306/howard26a.html), freeze the realized simulation allocation. At each expanded state with N credits retain only actions that received credits, with their original prior weights normalized on that set. Use one deterministic transition per action, zero local reward, and a sign for the next actor. Set `m = 1/N` and `t = c/√(N−1)` for `N ≥ 2`. Use terminal payoffs or cutoff predictions at the leaves. Algorithm 3 then gives the `reverse` policy. Algorithm 8 uses exactly the vote above. Induction gives the same real-arithmetic values and expanded policies, extending absent actions by zero for comparison. This graph omits the cutoff policy and the credit generator. It specifies no particular floating point solver from the paper.

An equal physical observation alone does not justify merging. Remaining time, information available to the actor, private controller state, or a different allocation can change the continuation. Suppose a fair bit is revealed on the first move. Guessing it correctly pays one. Two separate informed decisions can attain one. A merged decision forced to use the same action for both histories attains only one half. [Pooling different empirical continuations](generation.md) can create paths absent from the original sample. This changes the evidence even with a correct state key.

Common random inputs can correlate action estimates. Their marginal weighted sums remain defined. The graph alone supplies neither independent samples nor a confidence interval. Two actions can each fail on one of four draws. Their failures can coincide or occur on different draws with exactly the same marginal rows. Optimizing noisy sample means can introduce selection bias. A missing action with an arbitrarily large reward defeats any guarantee about the full menu. Illegal, absent, or unmeasured actions must stay outside this support. The solver never supplies a missing prior or infers an unobserved failure rate.

## A Check Against Hard Optimization

The local loss `L = M − R` is nonnegative. Multiplying the reciprocal optimality equation by the posterior probabilities and summing gives `L = t (1 − z) ≤ t (1 − P*)`. For the forward direction compare its objective with the prior conditioned on actions that attain M. That competitor pays `t log(1/P*)`, hence `L ≤ t log(1/P*)`. For either rule the loss vanishes as the penalty tends to zero for a fixed positive prior.

[An example with one shared child](test_reference.py) checks the following bound on the difference from hard optimization of the same graph without knowing any true environment probabilities. Start with zero error at leaves. In reverse level order compute

```text
D_a = Σ_o ρ_ao |d_ao| B_j(ao)
B_s = |V_s − M_s| + max_a D_a
```

The conditional expectation bounds the action error by `D_a`. Taking a maximum changes the value by at most the largest such bound. The triangle inequality then gives state error at most `B_s`. If the selected action's `Q_a − D_a` exceeds every other `Q_i + D_i`, hard optimization on this graph must select it too. This is a real-arithmetic statement. Numerical certification would also need conservative rounding bounds. It says nothing about a different graph or an inaccurate model.

On a fixed finite graph with bounded data and fixed positive priors, sending all internal votes and both KL penalty scales to zero makes the corresponding values approach hard optimal values. This follows from the local bounds and induction. Ties need not yield the same limiting policy. A different generator, growing horizon, or shrinking support requires a separate argument.

## Numerical Scope and Checks

Inputs are finite Python floats or integers converted to binary64. Offsets and successors must be nonnegative integers. Booleans are invalid. Malformed graphs or rules raise `ValueError`. The reference uses exact rational arithmetic on the supplied binary numbers for input normalization, weighted outcomes, and the final vote. It rounds each Q and V to binary64 before the next operation on that output. It takes the first maximum of each returned row, including ties caused by rounding. Results outside the finite range can raise `OverflowError`.

Both KL rules use the reported posterior weights, normalized by their exact sum for the expectation. Forward uses 80 decimal digits and shifts Q before exponentiation. A negligible probability can round to zero. Its last bit is not certified. Input normalization and reverse KL instead raise `ArithmeticError` if a positive mass would round to zero.

For reverse KL, exact comparisons first locate z between consecutive powers of two. After 64 rational bisections the relative interval width is at most `2⁻⁶⁴`. The same bound holds for each posterior coordinate. After rounding, the two endpoints must agree or be adjacent. In the latter case, substitute the exact rounding midpoint h into `z = b_a / h − g_a` and compare the total mass with one. This selects the nearest representable probability, breaking exact midpoint ties to even.

An extreme regression uses a winning prior weight of `2⁻¹⁰⁷⁴` against weight one. With unit penalty and a binary64 gap of 1.6, the winning mass x satisfies `1.6 x² − (1.6 − 1) x − b₀ = 0`. It rounds to `0.37500000000000006`. A greedy readout and a modal readout disagree. [The checks](test_reference.py) solve this quadratic independently and reproduce the paper's one-player example.

Run `python3 -BS crates/bench/compare/compute/parallel/factor/test_reference.py` from the repository root. This uses the standard library alone.
