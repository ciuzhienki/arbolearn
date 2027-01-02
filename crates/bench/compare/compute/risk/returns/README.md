# Why Time at Reset Changed

This retrospective check reuses only the [Flip study](../flip/README.md). On noisy Cliff most of the reduction in clean waits at reset came after falls elsewhere. The two schedules selected different reset actions on just seven of 2,048 tasks at each budget. They changed the chance of returning to the starting point much more than the speed of the first departure.

The [summary](../../../../measurements/samples.md) (`summary.tsv`) covers two historical panels with 1,024 tasks each. The online planner never saw the actual movement probabilities. This analysis uses them only to evaluate frozen policies after collection. It added no transitions, training, tuning, or independent evidence. The analytical work is separate from the original timed runs. It changes no hypothesis, decision rule, or deployment recommendation.

## Accounting for a Wait

Count one clean wait when a primitive starts at reset and ends there without a fall. An action that falls and resets in place contributes to time at reset and the fall count. It contributes zero clean waits. On a stationary policy, let $c$ be the probability of a clean wait given a step at reset and $h$ the probability of ending that step at reset by any means. The expected number of clean waits equals $c$ times the expected number of visits before a primitive. The probability of never leaving during the 64 steps is $h^{64}$. This differs from a topological trap, where a closed class without a goal is reachable.

The `stay` column includes falls in place. The `idle` column counts only clean waits. For example, on Cliff with intended motion probability 0.70, turning left or right at reset gives the same $h=0.85$. Turning right replaces 0.70 of the clean wait probability with falls in place. A second counterexample is immediate departure into a closed class away from reset. Both measures are then zero, yet the task never succeeds.

Propagate three kinds of mass at reset. The first has never left, the second last arrived from another state by falling, and the third last arrived by ordinary movement. Each retains fraction $h$ after a step at reset. A fall in place leaves its arrival category unchanged. Transitions from outside reset add mass to the latter two categories. Summing each category before every step and multiplying by $c$ gives the three columns of waits below.

For paths that never leave, all 64 steps are clean with probability $c^{64}$. Those paths contribute $64c^{64}$ expected waits. Including paths that never leave but sometimes fall raises that contribution to $64ch^{63}$. The table file separates these as `pure` and `mixed`. Its `departed` column covers initial waits on paths that eventually exit. These three terms sum to the initial column.

| Extra Calls | Schedule | Before First Exit | After a Fall Back | After a Clean Return | Total Clean Waits |
| --- | --- | ---: | ---: | ---: | ---: |
| 37 | `Oa` | 2.80384 | 2.04693 | 2.14958 | 7.00035 |
| 37 | Flip | 2.80308 | 1.62920 | 2.16877 | 6.60104 |
| 74 | `Oa` | 2.80349 | 1.71710 | 1.68773 | 6.20831 |
| 74 | Flip | 2.80072 | 1.15140 | 1.64914 | 5.60127 |

At 37 extra calls, the reduction after a fall was 0.41773 steps and the increase after a clean return was 0.01919. Initial waits fell by just 0.00076. At 74 calls the respective reductions were 0.56569, 0.03859, and 0.00276. This decomposition describes occupancy under the two stationary policies. It does not establish a causal effect of any particular probe.

### All Steps at Reset

Every reset visit starts a clean wait, a fall in place, or a departure. The following additional calculation uses the same archived policies. For each task multiply `visits` by the probability of a fall from reset under the chosen action. This probability is the intended motion probability for right, zero for left, and half the remaining probability for up or down. Subtract those falls and `idle` from visits to obtain departures. Average the task differences after these products. Negative entries indicate fewer steps under Flip.

| Extra Calls | Clean Waits | Falls in Place | Departures | All Reset Visits | All Steps | Fall Penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 37 | −0.39930 | −0.01220 | −0.15685 | −0.56835 | +0.12237 | −18.51247 |
| 74 | −0.60705 | −0.02157 | −0.21824 | −0.84686 | −0.08029 | −24.58057 |

The total number of steps equals the negative of return minus 99 times the sum of `fall` and `repeat`. It changed from 54.39 to 54.51 and from 53.81 to 53.73. Fewer falls over the whole trajectory accounted for nearly all the gains of 18.39 and 24.66. The 5.70% and 9.78% savings below concern clean waits only. Fewer departures can simply reflect fewer returns to reset.

The averages conceal losses on individual tasks. Always choosing Flip reduced return on 514 tasks at the smaller budget and 443 at the larger budget. The worst reductions were 655.83 and 575.69. The corresponding counts of tasks with lower success were 752 and 665.

## How Much Could a Selector Save?

Consider a selector restricted to either of the two already fitted schedules for a task. Shorter uses the actual law after the fact to choose the one with fewer expected clean waits. Guarded permits that switch only when expected return, success, probability of at least one fall, expected further falls, the probability of never leaving reset, and the reachable-trap indicator are all no worse on that task. Keep `Oa` on ties. Differences up to 1e−8 are numerical ties. The two selectors give empirical upper bounds on savings in this narrow choice set subject to their stated tie and safety rules. They cannot be run online. Neither bounds the performance of a different allocator or a policy allowed to change during execution.

| Extra Calls | Always Flip | Shorter | Guarded | Shorter Return Change | Guarded Return Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 37 | 5.70% | 12.04% | 8.95% | +24.72 | +19.94 |
| 74 | 9.78% | 14.04% | 11.43% | +27.73 | +23.01 |

Savings divide the reduction in mean clean waits by the mean under `Oa`. Return changes also use that reference. At the smaller budget, Shorter switched on 1,146 tasks. Of those, 63 lost return, 51 had greater fall risk, and 373 had lower success. The largest loss was 169.31. At the larger budget the corresponding counts were 1,172, 51, 31, and 326, with a worst loss of 169.60. On 1,142 and 1,168 switches respectively the probability of never leaving changed by less than 1e−12. A shorter wait is therefore a poor substitute for measuring immobilization, success, and fall risk directly.

## Verification

Run the six small accounting tests without records. For the second command set `records` to the directory restored for [Flip](../flip/records.sha256). Only the original eight files are accepted. The checker verifies hashes, evaluates all 8,192 policies by forward propagation, matches all six original metrics to 1e−8, and rebuilds the summary. The trap flag comes directly from the twentieth field of each archived policy row. The [Flip audit](../flip/audit.py) independently checks that flag on the true transition graph. This diagnostic does not repeat that graph check or the original allocation replay.

Guarded compares the binary trap flags exactly. Its other comparisons and the loss counts use an absolute tolerance of 1e−8. The descriptive column `less_idle_same_stay` counts a reduction in clean waits greater than 1e−8 with an absolute change in `stay` below 1e−12.

The split of reset visits into falls in place and departures is an additional calculation in this report. The checker rebuilds the underlying visit and clean wait columns. To reproduce the split, use the second field of each task header for the intended motion probability, the last character of the policy in field 18 for the reset action, and field 26 for visits on the noisy Cliff rows. Action codes 0 through 3 mean up, right, down, and left.

```sh
p=crates/bench/compare/compute/risk/returns
python3 -BS "$p/tests/test_returns.py"
python3 -BS "$p/review.py" --records "$records"
```
