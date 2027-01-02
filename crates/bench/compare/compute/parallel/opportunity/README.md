# Choosing a Batch of Skills Before Payoffs Arrive

**Stop exhaustive allocation on these examples.** Greedy plus one exchange and a simple coverage tie rule both match the exhaustive choices. Using the observed pairs as a forecast helps against Greedy when the trees match and hurts when they are exchanged.

The primary comparison has reveal probability 3/4. In each case two trees have equal weight. A fresh pair comes from the deployment tree with probability 7/8 and from all pairs otherwise. Lower regret and higher fresh return are better.

| Allocation | Matched Regret | Matched Return | Swapped Regret | Swapped Return |
| --- | ---: | ---: | ---: | ---: |
| Exact and Swap | 0.048706 | 0.638794 | 0.064087 | 0.623413 |
| Greedy | 0.053833 | 0.633667 | 0.058960 | 0.628540 |
| Cover | 0.049988 | 0.637512 | 0.065369 | 0.622131 |
| Degree | 0.058960 | 0.628540 | 0.058960 | 0.628540 |

**Equal information.** With matching trees Exact cuts regret by 9.52% against Greedy and 2.56% against Cover. All the advantage over Greedy comes from tree A. With exchanged trees Exact incurs 8.70% more regret than Greedy.

**Restricted information.** Degree knows the true rates and every skill's frequency but lacks the pair identities. The matched reduction in regret against Degree is 17.39%. Expected return increases from 0.628540 to 0.638794, a gain of 0.010254 or 1.63%. After exchange the regret is 8.70% higher than Degree's. These are exact calculations on two chosen graphs. The equal mixture gives no estimate of how often a benefit occurs on other graphs.

The [protocol](protocol.md) fixes two small graphs, six observations of available pairs, and three delayed observations with independent reveal events. Every method can sample all six public slots without replacement in advance. Any prefix can be copied for free. The planner must commit all three requests before seeing any payoff. Once submitted, the batch cannot be changed. The [cost accounting](method.md#what-the-cost-comparison-buys) includes the extra information available from waiting for all six pairs.

## The Decision

Commit a priority list of seven skills. A fresh pair arrives. Use whichever member has higher priority. Each skill has a hidden quality of zero or one. This quality stays fixed during planning and deployment. A completed run pays that quality with probability r. Otherwise it pays 1/2. The decision rule can rank a skill known to be good above an unknown one, and an unknown one above a skill known to be bad. This structure lets one completed observation inform many of the 5,040 possible lists.

Under the [independence assumptions](method.md#why-choose-pairs), making s probes in total at the two endpoints of a future pair gives expected regret `r(1−r)^s/4` on that pair. The public design averages this loss over a uniform prior on r. It minimizes the sum of `1/[(s+1)(s+2)]` over the six observed pairs. This is a form of [experimental design](method.md#precedents-and-distinctions). It uses one batch, without recursive policy updates or particle selection.

## Finite Results

The trees have the same labeled degree vector before permutation. A has three arms of length two. B has arms of lengths one, two, and three. Exact minimizes the public proxy over all 84 allocations. In A it chooses skills {1,2,3}. In B it chooses {0,2,3}. Greedy first chooses the unique largest degree. On A it finishes with the center and two of {1,2,3}. On B it gives the same choice as Exact. The best improving exchange on A replaces the center by the missing middle skill. Enumeration chooses uniformly among optimal allocations, greedy uniformly among tied increments, and exchange uniformly among best strict improvements. The three digits in each set refer to the protocol labels before permutation.

Diverse selects three distinct skills uniformly. Swap improves Greedy by the best single probe exchange, repeating until a local minimum. Oracle enumerates all allocations under the calibration available to the scorer. [Degree and Online](method.md#how-strong-are-the-two-restricted-controls) receive extra information on the scoring law but have restricted access to the graph or to later opportunities. Online commits after two, four, and six prefixes. Calibrated controls are marked with a star or named Oracle. Greedy and Swap with stars use the deployment loss in place of the proxy.

The table gives mean expected regret on the two equally weighted graphs. In this comparison a fresh deployment pair comes from the same graph with probability 7/8 and from all 21 pairs with probability 1/8. Lower is better. Only displayed decimals are rounded.

| Rule | Reveal at 1/4 | Reveal at 1/2 | Reveal at 3/4 |
| --- | ---: | ---: | ---: |
| Diverse | 0.049665 | 0.075893 | 0.082031 |
| Cover | 0.046797 | 0.063035 | 0.049988 |
| Greedy | 0.045800 | 0.061895 | 0.053833 |
| Swap | 0.046369 | 0.061895 | 0.048706 |
| Exact | 0.046369 | 0.061895 | 0.048706 |
| Greedy\* | 0.044944 | 0.061895 | 0.053833 |
| Swap\* | 0.044944 | 0.061895 | 0.048706 |
| Oracle | 0.044944 | 0.061895 | 0.048706 |
| Degree\* | 0.045317 | 0.063415 | 0.058960 |
| Online\* | 0.045843 | 0.063913 | 0.057016 |

At r = 3/4 the primary comparison gave `399/8192` for Exact and Swap, `483/8192` for Degree, and `18683/327680` for Online. The 14.57% reduction against Online includes the benefit of waiting for all pairs before committing. In this cell Exact matches the calibrated optimum, which can always match or beat either restricted control because it has the full information. The primary criterion tests the value of this information. It cannot isolate the value of the chosen proxy. At r = 1/4 both restricted controls and public Greedy beat Exact.

**Cover** maximizes the number of observed edges touched. It ties Exact on A. Its two solutions in B include one with less total exposure. As a diagnostic after the calculation, breaking coverage ties in favor of higher total exposure would match Exact on both graphs. This further limits evidence for the integrated proxy.

**Sensitivity.** In A, Greedy gives exposures 0,1,1,1,2,2 and Exact gives six ones. Both select three distinct labels and so tie under the uniform law over all pairs. The difference in regret, Greedy minus Exact, on aligned A is exactly `(1−β) r²(2r−1)/24`. At r = 1/2 the difference vanishes. At r = 1/4 Exact loses. At β = 1 all the main rules tie in the mixture.

**Changing opportunities.** At the primary rates the A to B regret is 273/4096, compared with Greedy at 231/4096 and the target oracle at 189/4096. The B to A result of 63/1024 ties Greedy and exceeds the oracle's 105/2048 by 20%.

A later sensitivity check lets the trees match with probability w and exchange otherwise. This choice is independent of the source tree and the labels. The [conditional distribution given degrees](method.md#how-strong-are-the-two-restricted-controls) stays the same. On a common denominator of 8192 the regret numerators are `525−126w` for Exact, `483−42w` for Greedy, and 483 for Degree. Exact needs `w > 1/3` to beat Degree and `w > 1/2` to beat Greedy. These thresholds apply only to this mixture.

## Where the Claim Stops

- The six observed slots give a census of the simulator's six edges. They give the exact frequencies of the tree component in the matched case. With six independent draws from that component the chance of seeing all six would be only `6!/6⁶ ≈ 1.54%`. A skill might never be available. This experiment does not test learning a graph from a partial sample.
- Replaying a deterministic suffix seed gives no new reveal. With two attempts at the same skill, the chance of two erasures becomes 1−r instead of `(1−r)²`. This particular effect does not separate the public designs here. They all choose three distinct skills. If one hidden erasure affects all probes, any pair with a probed endpoint has chance 1−r of remaining unresolved.
- The law after dispatch must depend on the skill alone. With pair-dependent payoffs, the same skill can win in one pair and lose in another. Three deterministic pairs with cyclic winners admit no list that gets every pair right. Changing a skill's reward only on an unobserved pair leaves all the data unchanged.
- [Correlated qualities](method.md#when-marginal-quality-is-insufficient) can reverse the ranking even when the tree stays fixed. In a later example on A each skill is still marginally fair, yet Exact incurs regret 0.049386 and Greedy 0.023019.
- The result supports exploiting comparison structure where it is already public. It gives no case for exhaustive allocation, a routing layer, or changing an ordinary tree policy. Any stronger claim needs unseen support, realistic rates, independent benchmarks, and an equal-cost baseline that can use the same pair information.

## Reproduction

Run from the repository root with Python 3.11 or newer. The [calculation](design.py) prints the full matrix of exact fractions. Columns `r4` and `beta8` give r times four and β times eight. The first letter of the case denotes the observed tree. The second denotes the deployment tree. Mean is the equal mixture of AA and BB. The registered output gives Degree and Online only for that mixture. The first table above also averages AB and BA and uses the same conditional optimum for Degree. Every return there equals `11/16` minus the corresponding regret. The [tests](test_design.py) replay all quality bits and erasure patterns, check the triangle, and independently verify both restricted primary optima.

```sh
d=crates/bench/compare/compute/parallel/opportunity
python3 -BS "$d/test_design.py"
python3 -BS "$d/design.py"
```

The original protocol SHA-256 is `01aa7ee408b2c29a9520b8396bc342bde3b6de962012e181d55050f5867cab03`. The tests reverse three wording edits and check that digest. The coverage tie check, exchange averages, and correlated quality check are later diagnostics. There was no statistical holdout, training run, or hardware timing. All conclusions concern the specified discrete models.
