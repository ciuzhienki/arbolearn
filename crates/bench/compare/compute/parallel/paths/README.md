# Which Paths Count as New Evidence?

Repeated evaluations of the same deterministic path preserve its probability mass. They can contribute much less information than the number of calls suggests. This [CPU reference](pmcts.py) separates those two effects in [Particle Monte Carlo Tree Search](https://arxiv.org/pdf/2605.08982v4#page=5) (`PMCTS`). It tests the equations on finite examples. It gives no speed or policy recommendation.

## Reproduce the Checks

Run the [hand calculations](test_paths.py) offline with the Python standard library.

```sh
python3 -BS crates/bench/compare/compute/parallel/paths/test_paths.py
```

An [independent exhaustive check](oracle.py) takes longer. It traverses every ordered two-particle batch for three rounds on each of two binary models. It recomputes the policy, returns, and history updates with nested nodes, direct probability products, and a separate weighted mean. The replay checks 5,784 search prefixes across all three modes.

```sh
python3 -BS crates/bench/compare/compute/parallel/paths/oracle.py
```

The reference follows [Algorithms 1 and 2](https://arxiv.org/pdf/2605.08982v4#page=16). The [authors' software record](https://data.4tu.nl/datasets/d19d81d6-ce24-4c3d-b4d2-606d0c635e4d/1) lists an embargo through the end of 2027. We could verify the paper only. See the [comparison of particle methods](../../../../../../docs/design/details/particle-planning.md) for other uses of the name.

Call `pmcts(model, state, particles=N, iterations=M, rng=rng)` at a root with legal actions. The model provides deterministic predictions `predict(state)` as action weights and a scalar value. A call to `step(state, action, model_rng)` returns reward, discount in [0, 1], and successor. Index actions from zero. States must be immutable and support equality. All rewards use the same perspective. A zero prior excludes an action. The code checks for conflicting evaluations of identical paths in a batch. This check alone cannot detect all stochastic models. Independent chance outcomes require a different representation.

## One Round

Draw `N` paths independently from one frozen tree until each hits a new edge or a known terminal. Predict all new successors before computing any history update. A repeated frontier path still incurs its full evaluation cost. Distinct action histories stay separate even at equal states.

| Mode | Proposal | Weight per Path | History Increment |
| --- | --- | --- | --- |
| `simple` | Current improved policy | One per draw | Number of draws at the node |
| `sis` | Tempered policy | Product of target to proposal ratios | Effective sample size after merging |
| `pmcts` | Tempered policy | As in `sis` with one final correction | Effective sample size after merging |

The first row is Simple `PMCTS`. The middle row isolates sequential importance sampling. Ancestors stay fixed in all three modes. Equation 2 weights the prior by `exp(βQ)`. We complete unseen values with Equations 45 to 47. The default visit constant of 50, scale of 0.1, and proposal temperature of 1.5 follow [Tables 1 and 2](https://arxiv.org/pdf/2605.08982v4#page=34). With `eta=1` and one particle the three updates agree under identical selection draws. A single particle alone leaves proposal differences intact.

For `pmcts` replace the final numerator only on a new edge. Use its parent's policy after all expansions and before any backups. We classify a newly discovered terminal as a frontier expansion. A known terminal keeps its previous weight. The induced path law in [Equation 28](https://arxiv.org/pdf/2605.08982v4#page=20) can differ from sampling every step under the updated tree.

Merge equal histories by summing weights. Normalize them separately at each node, then average the discounted returns. For normalized path masses `p` the effective sample size is `1 / sum(p²)`. Before merging, each path with `k` copies would contribute `p² / k` to the denominator. We give the initial root prediction one vote. A new leaf starts with one vote in weighted modes and one per draw in `simple`. The sample size estimates information under simplifying assumptions about errors. It does not measure the accuracy of a neural model.

## A Finite Bias Check

Take two deterministic actions returning 1 and 0. With prior probabilities 0.9 and 0.1 at the unexpanded root, temperature two gives proposal probabilities 0.75 and 0.25. Before the final correction, two draws have the following exact distribution.

| Number of Successes | Probability | Normalized Estimate | Effective Sample Size After Merging |
| ---: | ---: | ---: | ---: |
| 0 | 1/16 | 0 | 1 |
| 1 | 6/16 | 3/4 | 8/5 |
| 2 | 9/16 | 1 | 1 |

The batch expectation is 27/32. Repeated independent batches from the same snapshot, averaged in proportion to their effective sizes, converge to 81/98. Both miss the fixed target of 0.9. Increasing the number of particles per batch changes the limit. Neither calculation describes an evolving tree or the corrected target of Equation 28.

## Equal Calls and Coverage, Different Decisions

In the weighted `pmcts` mode with the paper's coefficients, extra particles cannot always replace extra rounds. Consider an unexpanded root with two actions `H` and `L`, prior weights 1 and 8, and immediate rewards 1/4 and 0. Both enter an absorbing state with one legal action, zero rewards, and unit discount. Every predicted value is zero. Keep the two histories separate and use the evaluation rule in Appendix I.3.

Before the first `H`, the missing action value remains zero by Equation 46. Tempering the prior with `η = 1.5` gives `P(H) = 1/(1 + 8^(2/3)) = 1/5` on every such draw. Any schedule of 70 particles therefore covers `H` with probability `1 − (4/5)^70 ≈ 0.999999835`. The probabilities here assume independent continuous uniform draws.

In `pmcts` and `sis`, merging equal paths makes each round visiting a root action add exactly one to its child mass here. All paths through that action in one batch coincide. After both actions have appeared, the odds of `H` under the acting policy are `exp((50 + k)/40) / 8`, where `k` is the larger child mass. These odds exceed one exactly when `k ≥ 34`.

Only model calls are matched. The selection counts below use the same alternating root actions. We did not time the planners.

| Particles per Round | Rounds | Larger Child Mass | Probability of Playing H | Selection Steps |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 70 | ≥ 35 | `1 − (4/5)^70` | 1,260 |
| 10 | 7 | ≤ 7 | About `6.26 × 10⁻⁴⁵` | 280 |

The first schedule plays `H` whenever it saw it. The second plays `H` only if every draw selected `H`. After `t ≥ 1` rounds of only `H`, Equation 46 combines one vote for the zero root prediction with `t` votes for the sole observed value `1/4`. The unseen `L` therefore has completed value `(0 + t/4)/(1 + t) = t/(4(t+1))`. The proposal probability of another `H` is `p(t) = 1/(1 + 4 exp(−(50+t)/(60(t+1))))`. It peaks below 0.28 at `t = 1`. Multiply `p(t)^10` for `t` from zero through six, setting `p(0) = 1/5` separately.

The `simple` mode counts each draw and skips tempering. Before the first `H`, its draw probability is `1/9`. In either schedule the larger child mass reaches at least 35, so `simple` plays `H` whenever covered.

Both schedules use 70 transitions and 71 predictions. The root costs one prediction. Every expansion, including a duplicate in the absorbing state, costs another because the discount stays positive. The [test](test_paths.py) alternates the two root actions. A selection step is one action draw along a path. With one particle, each of the two chains grows from length 1 to 35, costing `2 × (1 + ... + 35) = 1,260` steps. With ten particles both chains grow once per round, costing `10 × (1 + ... + 7) = 280` steps.

The [exhaustive check](oracle.py) sums the probability of every reachable pair of child masses in the weighted example. The tradeoff comes from using merged information to scale the final policy. Both schedules recover the same exact action values on these paths. The result depends on the coefficients, reward units, and decision rule. Sampling the acting policy as in Equation 50 gives `H` positive probability when both actions appear. The example gives no general preference for serial execution.

## Decisions and Cost

The result separates `policy` for training from `acting` restricted to visited actions. The evaluation choice `action` takes the first mode of `acting`, following [Appendix I.3](https://arxiv.org/pdf/2605.08982v4#page=32) with a fixed tie rule. The reported `value` averages observed action values under `acting`. Unseen entries of `q` are `None`.

With positive discounts throughout, the run pays `N × M` transitions and `N × M + 1` predictions including the root. Zero discount terminates immediately and saves the successor prediction. Returning to a known terminal incurs only selection work. For an explicit fixed budget a model can instead use a continuing zero reward, zero value absorbing state with a positive discount. This changes tree statistics. Check `cost` and `rounds` for actual calls, selections, depth, distinct paths, root coverage, and both effective sizes. Use `trace=True` to inspect each term of the update. Binary64 arithmetic and the resolution of `rng.random()` limit very small probabilities.
