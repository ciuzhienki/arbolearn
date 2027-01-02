# One Batch of Delayed Observations

Private mechanism check. Freeze before evaluating allocations. The graphs and hypotheses came from reasoning about coverage. This is a finite calculation with no blind panel or timing claim.

## Model

A root action ranks seven skills. A fresh public pair arrives after commitment and the first available skill runs. Its payoff is the only reward. The unknown qualities θᵢ are independent fair bits fixed in this instance. A completed run of skill i reveals θᵢ with probability r and pays it. Otherwise it pays 1/2. The payoff therefore identifies an erasure. The rate r is common and hidden. All suffix draws are independent given qualities, including distinct replicas of the same prefix. The law given the chosen skill does not depend on the pair. A private trajectory can take arbitrarily many transitions between dispatch and payoff.

All methods buy the same six public prefixes by choosing in advance all six distinct opaque seed slots. This is stratification without replacement. A uniformly random assignment of the edges below to slots and a common uniform permutation of skill labels are hidden. There is no oracle from a slot number to its contents. The planner sees pairs, never the law of deployment nor the hidden rates. Expose all six public pairs before allocating three expensive suffixes. Any seen prefix can be cloned for free, with any of its two skills selected. Buy all three suffixes together. There are no intermediate labels or further actions in this batch. Order revealed good skills above unknown ones above revealed bad ones. Break ties by a uniform ranking within a class. Deploy on a fresh pair.

```text
A  01 02 03 14 25 36
B  01 02 04 13 25 36
```

Give each tree weight one half. Both have degrees (3,2,2,2,1,1,1). Score the true law over pairs as a mixture of the uniform law on the deployment tree with weight 1−β and the uniform law on all 21 pairs with weight β. Use aligned deployment A to A and B to B. Also report shifts A to B and B to A under the same hidden labels. Use β in {0,1/8,1} and r in {1/4,1/2,3/4}. The aligned law with β = 0 uses the actual sampled frequencies as deployment probabilities and is only a mechanism check. All cases are known to the analyst.

## Comparisons

For an allocation n let s = nᵢ + nⱼ on edge (i,j). Minimize the sum over observed pairs of `1/[(s+1)(s+2)]`. The main calculation enumerates all nonnegative integer allocations summing to three, averaging over tied allocations. Include on every graph

- uniform allocation over distinct skills,
- maximum coverage of the number of edges hit at least once,
- greedy incremental gains on the same objective and subsequent best one-unit exchanges until no strict improvement remains,
- calibrated greedy and exchange using the true remaining loss, and exact calibrated minimization, marked as oracles.

Uniformly break ties among the best available choices at each step. An exchange can move one observation from any occupied skill to any other. Include two stronger restricted oracles on the aligned equal mixture. Degree can choose the optimal allocation from all label degrees but lacks pair identities. Sequential observes two more prefixes before each irrevocable suffix assignment. It can use any previously seen skill. It has no payoff feedback before all assignments. Both know the mixture, the true r and β, and the full sampling protocol. Compute the best sequential policy by exact dynamic programming. On the triangle with three probes check that the balanced solution attains the Jensen bound.

## Interpretation

Target expected fresh regret to the best priority list, including the cost of mistaken choices. The algebra predicts loss `r(1−r)^s / 4` per deployment edge. Independently check the formula on the finite model. Primary cell is the aligned mixture at r = 3/4 and β = 1/8. Require strict improvement over both restricted oracles to claim a value for observing all pairs together. Expose all losses and ties elsewhere. A tie or loss against cheaper full-graph controls gives no reason to adopt exhaustive optimization. The calibrated optimum is a lower bound on regret under the same information about quality. Test sensitivity to changing availability, correlated copies, or a change in the payoff conditional on the pair. Count all queries, synchronization stages, and allocation work. Do not claim general superiority to search, a new default, or an implementation of a named particle algorithm.
