# Do Separate Leaf Predictions Reduce Losses from More Search?

**No grid panel met the screen set before the experiment.** Switching the critic to the other observation stream raised the mean return of the actual recommendation at both budgets in all six comparisons. The mean downside of increasing the budget also rose in all six. A better short search makes the long search a harder comparison.

On Cliff the way we read a completed tree mattered. With the largest visited Q as the decision rule, about 3% of long policies could reach an action whose fitted dynamics missed a fall. Those policies accounted for about 97% of the total downside. With the actual search recommendation only one of 1024 model directions reached such an action. The [follow-up audit](#rare-omissions-and-the-size-of-cliff-losses) separates the frequency of regressions from their severity.

## What Changes Within a Fit

The [fixed-policy study](../../returns/coupling.md) asked whether longer predictions can improve on one step. In a search the predictions also affect which branches receive visits. The [protocol](protocol.md) holds the prior fixed, replays both prediction sources on each completed tree and separately records the action MCTS would play.

Every fit supplies two independent observation streams A and B. Search uses A for dynamics and then B. The critic either solves those same dynamics (**s**) or the other fit (**x**). Both use priors obtained by pooling A and B. In each direction and at each budget we compare three ways to make a decision.

* **Play** takes the search recommendation.
* **Q** chooses the best action after replaying predictions on the recorded visits. The replay includes internal expansions and chance afterstates.
* **One** chooses by one-step expected return on the same set of visited root actions.

Q and One use the lowest action index within 1e−9 of the best score. Both can read either critic on either allocation. For example, `sx` allocates with the same critic and reads the other one afterwards. Changing the reader leaves visits, rewards, discounts, and chance weights fixed. Changing the allocation runs a fresh search.

For the policy's true discounted expected return from reset, let G = J128 − J8 and L = max(0, −G). Higher G and lower L are desirable. We compute both in each direction before averaging within a fit. This retains losses even when the other direction gained. Each panel and task has 256 paired fits. The sample standard deviation of their differences divided by 16 gives the standard error (SE). A loss event requires L above 1e−9. Smaller differences remain in the means.

## Actual Recommendations

Each change below takes crossed minus shared. Counts give losses among 512 model directions before and after the change. The two directions of one fit share data and contribute one paired observation to the SE.

| Task | Panel | Change in J8 | Change in J128 | Change in G ± SE | Change in L ± SE | Losses (Shared → Crossed) |
|---|---:|---:|---:|---:|---:|---:|
| Lake | 9300 | +0.001317 | +0.001095 | −0.000222 ± 0.000418 | +0.000036 ± 0.000144 | 73 → 73 |
| Lake | 9301 | +0.001520 | +0.001473 | −0.000047 ± 0.000421 | +0.000248 ± 0.000193 | 69 → 83 |
| Cliff | 9300 | +0.001238 | +0.000014 | −0.001224 ± 0.000229 | +0.001024 ± 0.000174 | 347 → 375 |
| Cliff | 9301 | +0.000825 | +0.000387 | −0.000438 ± 0.000463 | +0.000254 ± 0.000421 | 346 → 370 |
| Contracts | 9300 | +0.006142 | +0.032095 | +0.025954 ± 0.01104 | +0.023953 ± 0.01056 | 7 → 40 |
| Contracts | 9301 | +0.008963 | +0.046773 | +0.037810 ± 0.01267 | +0.021130 ± 0.01345 | 6 → 33 |

The differences vary substantially in precision. On Cliff panel 9300 the short score improved and the long score barely moved. On Contracts both panels gained more at 128 visits than at eight, yet also incurred more losses. On Lake panel 9300 the identical counts hide 39 losses prevented and 39 introduced.

## Primary Comparison on Visited Q

The [screen](protocol.md#preregistration) compares xx against ss on both grids. It requires ΔL + 2 SE below zero and ΔG + 2 SE at least zero in every grid and panel. All four met the gain condition and all four missed the downside condition. Contracts checks the effect of a forced continuation and stays outside the screen.

| Task | Panel | Shared L | Crossed L | ΔL ± SE | ΔL + 2 SE | ΔG ± SE | Losses (Shared → Crossed) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lake | 9300 | 0.000471 | 0.001105 | +0.000634 ± 0.000198 | +0.001031 | −0.000742 ± 0.000596 | 41 → 68 |
| Lake | 9301 | 0.000578 | 0.000975 | +0.000397 ± 0.000191 | +0.000779 | −0.000026 ± 0.000563 | 42 → 60 |
| Cliff | 9300 | 0.663344 | 0.623341 | −0.040003 ± 0.04407 | +0.04813 | +0.013105 ± 0.07148 | 473 → 469 |
| Cliff | 9301 | 0.116360 | 0.154057 | +0.037697 ± 0.03800 | +0.11369 | +0.020112 ± 0.06231 | 467 → 465 |
| Contracts | 9300 | 0.003735 | 0.042427 | +0.038692 ± 0.00928 | +0.05725 | +0.036288 ± 0.01188 | 1 → 43 |
| Contracts | 9301 | 0.004215 | 0.048644 | +0.044429 ± 0.01092 | +0.06626 | +0.054165 ± 0.01579 | 1 → 36 |

### Predictions and Reallocation

We changed either the reader or the allocation first, then the other. Averaging the two orders gives the [direct prediction and reallocation effects](protocol.md#endpoints-and-attribution), which sum to ΔL. The last column subtracts the Q contrast from the actual recommendation contrast.

| Task | Panel | Direct ± SE | Reallocation ± SE | Play ΔL − Q ΔL |
|---|---:|---:|---:|---:|
| Lake | 9300 | +0.000575 ± 0.000156 | +0.000059 ± 0.000100 | −0.000598 |
| Lake | 9301 | +0.000325 ± 0.000161 | +0.000072 ± 0.000099 | −0.000149 |
| Cliff | 9300 | −0.042627 ± 0.04121 | +0.002624 ± 0.00621 | +0.041027 |
| Cliff | 9301 | +0.001640 ± 0.00363 | +0.036058 ± 0.03481 | −0.037443 |
| Contracts | 9300 | +0.042787 ± 0.00937 | −0.004095 ± 0.00193 | −0.014739 |
| Contracts | 9301 | +0.045308 ± 0.01032 | −0.000879 ± 0.00299 | −0.023299 |

Every grid search visited all four actions at every decision root at both budgets. One therefore had zero G and L throughout the grids. The direct changes in downside for Q must involve later search computations, which include internal predictions, later choices, and partial chance coverage. The controls cannot separate these further.

Contracts visited four actions at eight visits and all eight at 128. Matching the dynamics reproduced the one-step action in all 4096 searches. In One, swapping critics exchanged the two directions' decisions without changing the fit averages. Both effects on L were zero. With crossed Q the [weight on the separate critic](protocol.md#cross-prediction-sources-without-changing-the-prior) shrinks as that action receives visits. This can reorder actions even though all later decisions are forced.

## Rare Omissions and the Size of Cliff Losses

This **post hoc audit** replays each fitted model's observations. At 33 state and action pairs a true slip can cause a fall. Among 1024 fits of the dynamics there were [56 pairs](../../../../crates/bench/measurements/index.md#budget-leaf-cross) with zero falls in 16 draws. The other stream observed a fall at every one. Switching the critic leaves the transition law unchanged.

For each frozen policy we trace all states reachable from reset under the true slip law, including the reset after a fall. A policy is exposed if it selects at least one of those missed actions in a reachable state. The table groups by exposure of the **128-visit policy**. Each row covers 1024 model directions across both panels. A direction counts once even if it reaches several such actions. The [full table](../../../../crates/bench/measurements/samples.md) (`exposure.csv`) separates panels, dynamics, and exposure at both budgets.

| Policy | Exposed Policies | Loss Events in Exposed / All | Sum of L in Exposed / All | Share of L |
|---|---:|---:|---:|---:|
| Play s | 1 | 1 / 693 | 2.842 / 7.586 | 37.5% |
| Play x | 1 | 1 / 745 | 2.651 / 8.240 | 32.2% |
| Q ss | 31 | 12 / 940 | 387.643 / 399.208 | 97.1% |
| Q xx | 29 | 9 / 934 | 385.832 / 398.028 | 96.9% |

Most loss events occurred without this exposure. The largest losses were concentrated in exposed policies. Reachability alone gives no probability of taking that action and the calculation assigns the whole policy loss to a group. A causal estimate of the cost of an omitted outcome would require an intervention on the dynamics.

### Why the Two Cliff Panels Disagree

Omitting **9300037** changes the first panel's mean Q ΔL from −0.04000 to +0.00382. Omitting **9301123** changes the second from +0.03770 to −0.00029. Both remain in the primary analysis. In the affected direction of each fit, the model learned zero chance of falling when moving up at the start. Both short and long policies kept that action. Other decisions changed how often they returned to it.

* On **9300037 B**, ss went from −122.41 to −144.83. In xx the short score fell to −144.86 and the long score was −134.50. Removing the loss here partly reflects the much worse short policy.
* On **9301123 A**, ss went from −92.47 to −131.57 and xx from −92.47 to −151.00. The two long policies differed only at states 12 and 15. At 12, moving down instead of up can return to 24 and then to the risky start. Using the [shared policy as continuation](../action-cross.md#explain-l--s-at-the-visits-l-actually-makes), state 12 accounts for −19.34 of the −19.43 difference between long policies.
* On **9300075 A**, both Q policies changed the start action from left to right. The model observed zero falls on that move. Both returns fell from about −9.97 to −145.64. The tiny contrast between critics hides a severe failure common to both. Play kept left.
* On **9301247 A**, both long Play policies changed state 28 from up to right. A missed the downward slip into the cliff on all 16 draws. B saw it three times. The policies lost 2.84 and 2.65 points. Every Play recommendation at the start itself was left.

## Work

The evaluation used 3276800 fitting observations, 200704 initial rows, and 13647872 root visits. The separate calibration used 614400 observations. At eight visits the shared and crossed allocations requested 401380 and 401381 recurrent rows. At 128 they requested 6092020 and 6092219. The total was **12987000 recurrent rows**. The two tree replays, four diagnostic choices per decision and true policy scoring added offline work with no new recurrent queries.

Maximum Q reconstruction error was 4.27e−14 or less. The forced-chain discrepancy stayed below 6.73e−12. Independent replay of 20480 Contracts returns agreed within 6.22e−15. The observed one-step winners were compatible with a common visited set in every Contracts search.

## Reproduction

Generate the policy CSV with the [Rust commands](protocol.md#cost-and-reproduction). Run these checks from the repository root. The [analysis](../../../../crates/bench/compare/budget/leaf_cross.py) checks the three archives byte for byte. Add `--write` to regenerate them.

```sh
python3 -BS crates/bench/compare/budget/test_leaf_cross.py
python3 -BS crates/bench/compare/budget/leaf_cross.py leaf-cross-cases.csv
python3 -BS docs/performance/budget/leaf-cross/test_leaf_audit.py
python3 -BS docs/performance/budget/leaf-cross/leaf_audit.py leaf-cross-cases.csv
```

The separate [audit](leaf_audit.py) checks the loss index and checksums before regenerating the two observation streams from each seed. It traces true reachability for Cliff and checks the payments and one-step rankings for Contracts. It rejects a grid draw close enough to a bucket boundary to require resolving additional random bits. Add `--write` on this command to refresh its two tables.

The [loss index](../../../../crates/bench/measurements/index.md#budget-leaf-cross) retains L for every combination of direction, budget comparison and policy, including all ties. The `a_` and `b_` prefixes select dynamics. Average `a_q_xx` and `b_q_xx`, then subtract the average of `a_q_ss` and `b_q_ss` to recover the primary loss contrast. The last three numeric columns give the corresponding changes in J8, J128, and G. Each checksum covers the eight original rows in model A/B, allocation s/x and budget 8/128 order, with the fields comma-separated and each row terminated by a single LF.

The [paired summaries](../../../../crates/bench/measurements/samples.md) (`summary.csv`) report all endpoints, contrasts, worst seeds, and ranges of the mean after omitting one fit. The event mean is the fraction of affected directions. The positive count is the number of fits with at least one affected direction. The [work table](../../../../crates/bench/measurements/samples.md) (`work.csv`) counts searches by task, panel, dynamics, allocation, and budget. Its `_moves` fields count changed decisions across all states, including those unreachable from reset. The `_realloc_moves` columns compare allocations while using the row's allocation critic to read both trees.
