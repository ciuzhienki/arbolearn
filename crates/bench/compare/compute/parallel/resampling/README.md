# Do Distinct Proposals Keep More Families Alive?

**Each fixed family's survival probability and the expected number of surviving families can only rise or stay equal within one frozen selection stage.** When weights can only be estimated, a Bernoulli race can reproduce independent parent selection with the exact weights. This also reproduces its loss of ancestors. Trying distinct labels within each retry round preserves every slot's marginal distribution and the expected number of estimates. It changes the joint law. It can delay the last slot and change the chance of getting two confirmations.

This [reference](race.py) studies parent selection in isolation. The [proofs](bounds.md) and [finite enumerations](test_race.py) use no sampled study, fitted parameters, or hardware timings. Run the checks offline from the repository root.

```sh
python3 -BS crates/bench/compare/compute/parallel/resampling/test_race.py
```

## What the Selector Can Observe

Freeze M labeled particles, including their private states. An upstream simulator supplies fresh, conditionally independent nonnegative estimates of each unnormalized weight. Each estimate lies below or at a known common bound C. Known incoming masses can multiply estimated incremental potentials if the bound covers the resulting product. A product of estimates needs its own justification, for instance conditional independence given the path. Require positive total mean. A batch of zero observations cannot certify zero support.

Call `select(M, N, C, estimate, draw, distinct_rounds=h)`. The integer reference requires exact common units. For each pending slot, propose label i uniformly and call `estimate(i)` once. Estimates must use independent randomness across slots in the same round as well as across rounds. Accept if an independent uniform integer from `draw(C)` in `[0,C)` is smaller than the estimate. Keep accepted slots and retry the rest with new randomness. Only the offline analysis uses the unknown means. Rounding a general real estimate onto this grid can change its mean.

| Initial Rounds with Distinct Labels | Proposal Rule | Interpretation |
|---|---|---|
| 0 | Draw labels independently | The common bound case of [Bernoulli Race Particle Filters](https://proceedings.mlr.press/v89/schmon19a.html), Algorithm 2 |
| 1 | Shuffle labels once, then retry independently | At equal widths this randomizes the assignment in [Murray, Lee, and Jacob](https://arxiv.org/pdf/1301.4019#page=6), Code 3 |
| `None` | Start a new partial shuffle on every round | Tests the additional benefit and delay of repeated distinct proposals |

Distinct proposals require `N ≤ M`. Every label becomes eligible again next round. The same label can supply several children. The number h controls how long proposals stay coupled. It never caps attempts.

The exact laws assume completion. With a hard limit, pass `max_rounds=L` to allow at most L rounds and NL estimates. A timeout raises `Incomplete` with costs and the pending count. Report failures. Discarding unfinished batches can bias the result even on a [fixed panel](bounds.md#the-last-slot). With no limit and zero total mean, selection runs forever.

## Two Parents and a Rare Warning

Estimate A with one plus a fresh fair bit and B with just a fresh fair bit. Use C equal to two. The acceptance rates on attempts at A and B are 3/4 and 1/4. Two children each have probability 1/4 of choosing B. The table gives exact probabilities and expected work.

| Distinct Rounds | At Least One B | Two B | Calls | Mean Completion Rounds |
|---|---|---|---|---|
| None used | 7/16 | 1/16 | 4 | 8/3 |
| First only | 121/256 | 7/256 | 4 | 11/4 |
| Every round | 25/52 | 1/52 | 4 | 36/13 |

Suppose only a fresh continuation of B can warn of a severe outcome, with probability z. The chance of seeing a warning is `z/2 − z² P(two B)`. Repeating the shuffle gains `9z²/208` over independent proposals, just 0.068 percentage points at `z = 1/8`. A decision requiring **two** warnings loses exactly that much detection probability here. This can reverse at larger widths. With three slots, three always accepted labels, and two warning labels, a shuffle increases the chance of at least two warnings from 20/27 to one. Preserving B cannot rescue a missing B at the input. Nor does it ensure safety.

Caching one random weight per label gives a different answer. Replace each estimate above with two times a bit of the same acceptance probability. Draw once per label, repeat both on an all-zero result, then normalize these two weights for both independent draws. One slot now chooses B with probability 5/26 and both choose it with probability 7/52. This costs 32/13 expected calls. Caching a deterministic prediction is a different operation.

## Cost and Path Loss

Call the mean acceptance probability ρ. Without a cap each rule spends `N/ρ` expected estimates. Completed and failed batches report rounds, estimates (`attempts`), uniform integer requests (`draws`, two per attempt), and the number of proposals drawn by a sparse shuffle (`shuffled`). Count the estimator's internal draws, simulator copies, model rows, new continuations, and synchronization separately. Sharing a cached random outcome breaks the assumptions. So can reusing a successful probe as a continuation. With a binary estimate every accepted probe is positive.

Individual bounds matter. With two fair bits scaled by one and 1/64, a common bound of one needs `512/65` expected calls for two slots. Independent proposals proportional to the known individual bounds need just four. The matched call counts above use the same common envelope.

With two labels and two slots, take four neutral stages. Each incremental probe succeeds with probability 1/2 independently. A single final race can estimate the product by stopping on the first failed probe. This costs `16 × (1 + 1/2 + 1/4 + 1/8) = 30` expected probes per slot. Selecting at each stage takes eight. The [ancestry calculation](bounds.md#neutral-paths) gives the probability that both original labels survive.

| Proposals | One Final Selection | Four Selections |
|---|---|---|
| Independent | 1/2 | 1/16 |
| Distinct every round | 16/31 | 16/81 |

Frequent selection saves probes in this example while losing more original paths. These counts exclude propagation. Equal weights are an offline test condition. If equality is known in advance, keeping both parents costs no probes.

## Where This Fits

- [Particle Monte Carlo Tree Search](https://arxiv.org/pdf/2605.08982v4#page=5) draws paths on one frozen tree. The [local reference](../paths/README.md) accumulates weights and merges repeats. Inserting an ancestor draw changes that algorithm and can remove a frontier path before expansion.
- [Twice sequential search](https://proceedings.mlr.press/v306/oren26a.html) has an actual [parent draw](../twice/README.md). An independent race could reproduce this step given valid bounded estimates of its exact weights. An unbiased estimate of a reward need not yield one of a nonlinear weight. Family values are computed before selection. The race supplies neither those values nor the outer ranking. Distinct proposals change which families survive.
- [Guided deadline simulation](../twisting/README.md) already knows each proposal mass and corrects every child's absolute mass. The race alone supplies no inverse potential or total mass for that correction. See the [scale counterexample](bounds.md#parent-selection-and-scale).

**Continue the coupling analysis. Defer a planner trial** until a task supplies bounded independent probes, a tight envelope, useful variation between parents, and a recovery rule for slow batches. Compare against independent selection with the best available bounds and a first shuffle alone. Charge the full response time and test single warnings, repeated evidence, decision loss, and ancestry separately.
