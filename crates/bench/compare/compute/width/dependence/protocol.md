# Does Counting Distinct Samples Still Work?

## Scope

Can counting distinct observations decide where to spend a fixed search budget when two forecasts share observations? Compare this schedule with a forecast of the return from searching, with tuned fixed allocations, and with no search. Include all online work in one clock. Ask separately whether it is safe to change from zero search or to replace an existing fixed policy.

Use the contract task from the [precision study](../precision/protocol.md). This experiment changes dependence between the two forecasts and tests an unobserved change at execution. It uses new panels on the same graph. It cannot establish transfer to another task, unmarked overlap, correlated offers, or a learned model with unknown uncertainty.

## Observations

Each independent pool contains eight menus in random order. A menu offers 32 contracts. Draw a probability p independently for each offer from the uniform distribution on the unit interval. At discount 0.9, choosing an offer gives zero immediate reward and an expected payment of p at every subsequent step. Its expected return is `9p`.

Independently for each menu, draw n uniformly from 2, 3, and 8. For each offer generate two sets A and B of n Bernoulli observations and another set H of 16 observations. All are conditionally independent given p. Independently per menu choose no shared observations, the first floor(n/2) shared observations, or all observations shared, each with probability one third. Use the same underlying draws for both conditions.

- Independent forecasts use A and B.
- Under overlap, the second forecast uses A on the shared prefix and B on the rest. Observation identifiers reveal the prefix length. The hidden part of B never reaches the overlap decision. Conditional on p, n, and prefix length j, the forecast errors have correlation j/n. Across the mixture at fixed n this is one half for n of 2 or 8, and four ninths for n of 3. The three overlap levels test the effect of known duplication.

All policies aggregate distinct observations once. The comparison concerns placement after deduplication. A difference between conditions mixes dependence with the change in information. At a fixed n, count can prioritize more duplicated menus even when it never reverses the order between sizes. The number per offer is N, equal to 2n minus the shared prefix length. Order the offers by descending combined successes k and then ascending index. Draw a uniform fallback in the top tie using the menu seed. Move it to the front. All policies in one condition use this same fallback. The scheduler sees only n, N, and the forecast counts. It cannot observe p, H, the future, or another decision. An independent offer has posterior `Beta(k+1, N-k+1)`.

Use the same decisions for stable and changed execution. In the stable case, use p. Under drift replace each offer probability independently with probability 1/32 by a fresh independent uniform draw immediately before execution, then keep it fixed. These changes are unobservable during planning. Use a separate stream per pool, shared across budgets, methods, and forecast conditions. Only the independent reviewer constructs either return label. A paired change in execution is not another independent trial.

## Decisions and Cost

Use budgets of 16 and 32 recurrent rows per pool. Every method makes eight initial predictions, including on skipped menus. Zero search returns the fallback and spends no recurrent rows. Every paid method spends the entire budget. A width W costs 2W visits on each selected menu. Run W/2 pairs of offers from the sorted prefix using the same initial prediction, Sequential Halving with two candidates, no noise, and four visits per pair. Use the [existing search and readout](../precision/main.rs) with a local recurrent model of the same graph. Its bootstrap uses all distinct observations. At the chosen offer the model fits its recurring payment by counting the 16 bits of H on demand. Only that offer's second visit reveals these hits through its backed-up value. The first visit has value `q = 9k/N`. After two visits the average is `0.95 q + 9h/320`. Require two visits per offer, an integer h within numerical tolerance, and agreement with the actual observations. Count all paid rows including rejected changes.

Propose the first maximum of k+h within the searched prefix. Keep the fallback on a skipped menu. For any proposal changing the action, compute its posterior gain over fallback as nine times the excess successes divided by N+18. Apply the [shared protection rule](../switch/protocol.md#conditional-loss) to every paid method. Round each posterior probability of losing more than 0.5 relative to the seeded fallback up to an integer number of basis points. Enumerate subsets to maximize total expected gain with at most 5% risk of any such loss across the pool. Use exact integer gains on a common scale and products of survival probabilities. Break ties by lower risk, then smaller acceptance mask. The guarantee assumes the stable generator and known duplicates.

| Schedule | Placement | Width |
| --- | --- | ---: |
| Zero | No menus | 0 |
| Fixed two | First B/4 menus | 2 |
| Fixed four | First B/8 menus | 4 |
| Fixed eight | First B/16 menus | 8 |
| Nominal | Smallest n | 4 |
| Count | Smallest N | 4 |
| Gain | Highest predicted gain | 4 |
| Shift | Move the count allocation one menu to the left, cyclically | 4 |

B is the recurrent budget. The last four schedules select B/8 menus and resolve ties by menu index. Fixed four is a placement independent of the forecasts. Shift keeps the quota but depends on other menus. Nominal and count coincide under independence. Measure both as a consistency check. Nominal ignores overlap only in placement. All methods use the same distinct observations in search and protection.

For each budget and forecast condition, choose the two fixed schedules with highest mean stable return in development. Select the one with higher stable return in validation. Break ties on either panel by smaller width. Keep the same control under drift. No other parameters use these panels.

## Predicting the Gain

Compute the expected return improvement from comparing four offers on one menu with the entire 5% limit available there. This is an isolated decision under a known uniform prior. Competition for risk across menus can reduce the gain. This estimate ignores drift. The schedule is a heuristic for the whole pool and gives no optimality guarantee.

For each of the four offers use the predictive distribution of h for the 16 new observations. Its mass is

```text
P(h | k,N) = choose(k+h,h) choose(N-k+16-h,16-h) / choose(N+17,16).
```

Multiply the three challengers' cumulative distributions of k+h to get the distribution of their maximum s. Average independently over the fallback total t. When s exceeds t and the upward-rounded loss probability for this pair is at most 500 basis points, the conditional gain is `9(s-t)/(N+18)`. Otherwise it is zero. Tabulate the expectation for every sorted leading count profile, rounding to the nearest millionth with ties upward. Check every entry by independent integer arithmetic. Compare expected gains and observed gains before and after protection on the forecast-independent fixed four prefix. Group by N and show the overall result. This diagnostic uses only searched menus and reflects the shared guard within each pool.

## Panels and Clocks

Use 192 development pools, 192 validation pools, and two independent blind panels of 2,112 pools each. Use four independent 256-bit hexadecimal salts. Commit the SHA-256 of each salt string and freeze a source inventory including this protocol before collection. Take the first 64 bits of SHA-256 over `dependence:<salt>:<decimal index>` as the pool seed, starting at zero. Derive the independent drift stream by hashing `drift:<decimal pool seed>` in the same way. Reject repeated seeds. Freeze fixed choices before issuing blind jobs. Keep both blind panels closed until both finish. Preserve partial results. Only a documented interruption before inspection permits an unchanged rerun of an interrupted panel. No tuning, exclusions, or replacements after inspection.

Run one process per panel on one pinned CPU. Materialize common Bernoulli observations once as bit masks outside decision clocks. Record that cost, the actual generated observations, and each policy's distinct observation requirements. Starting from these observations, time each policy separately from fitting the forecasts through scheduling, initial and recurrent calls, fitting the payment on demand, reading the actions, guarding the proposals, and releasing all per-decision allocations. Keep only a fixed-size output record. Report stage costs, model calls, rows, visits, and skipped menus separately. Exclude output serialization, compression, and independent evaluation from decision times. Measure construction of the risk and gain tables separately once per process. Include the same amortized risk table cost on both sides of the timing gate. Charge the gain table only to gain. Zero needs neither table.

Rotate four budget and forecast cells every eight pools. Within each cell rotate the eight schedules by pool index using offsets of `0, 1, 7, 2, 6, 3, 5, 4`. A block of 32 pools balances positions and within-cell immediate predecessors. This does not balance predecessors across cell boundaries. Use complete consecutive blocks and keep panel boundaries. No outlier trimming.

## Confirmatory Limits

Treat each pool as one paired observation. There are eight scenarios combining two budgets, two forecast conditions, and two execution conditions. They share seeds and must never be pooled as independent replicates. Use six one-sided requirements per scenario with four additional comparisons under overlap. Use one timing test per budget and forecast condition, since the execution labels share the same clock. Apply a Bonferroni tail of 0.05/56. Each intersection below is a single claim requiring every component at this same tail. Require the pooled corrected bound and the observed direction in both blind panels. A zero estimated variance never establishes a mean gain.

1. Count improves mean return per menu against each of the three fixed schedules, including the selected one. Require all three inequalities as one intersection test. Show fixed four separately to isolate placement at the same width.
2. Count improves mean return over zero search.
3. Gain improves mean return over the selected fixed schedule.
4. Count retains at least 90% of gain's improvement over the selected fixed schedule. Require a positive lower bound for `count - 0.9 gain - 0.1 selected`. Require item 3 as well to claim retention.
5. The pool probability of any menu loss above 0.5 under count relative to zero search has upper bound below 5%.
6. Apply the same severe-loss requirement relative to the selected fixed schedule.
7. Under overlap require a positive lower bound on count minus nominal return. This adds one comparison for each budget and execution condition.

For returns use paired pool means, sample standard deviations, and approximate normal lower bounds. At 4,224 pools the improvement needed for about 80% power is 0.0610 paired standard deviations for one contrast before the panel sign and intersection requirements. Joint power can be much lower. For risks use exact one-sided binomial upper limits. For each of items 5 and 6 require both the upper bound among all pools and that among pools with any action different from the named comparator to lie below 5%. Use the changed pools specific to each comparison. No changes give no conditional evidence. At most 167 affected pools can pass the all-pool requirement. The changed-pool limit can be tighter. The guard targets item 5 only, under stable execution. It gives no protection against losing an improvement that fixed search would have found.

For timing allow up to 2% overhead for placement at the same model budget. Require a positive lower bound on 1.02 times selected fixed time minus count time. Apply the factor after amortizing table cost. A pass allows a small slowdown. Use paired 32-pool block means and the [earlier variance calculation](../clock/review.py), centering within each panel with Bartlett weights `1 - lag/(L+1)` through L of 4. Report sensitivity with L of 0 and 16. A reversal at 16 makes timing unstable. With only 66 blocks per panel use a Student critical value with 65 degrees of freedom. An individual contrast at 80% power needs roughly 4.10 standard errors under the normal approximation. These timing bounds remain approximate, especially at lag 16. Show strict speed differences, the fixed schedule nearest in pooled mean time, and the count versus nominal timing check under independence as diagnostics. Use smaller width to break ties. Post hoc proximity in average time cannot establish speed superiority.

Require all applicable return and risk requirements and a stable timing pass to recommend replacement in a scenario. Require success across all scenarios for a general recommendation within this task. Report any narrower benefit with its missing requirements. Provide a matrix of absolute quality, initial candidate coverage, final optimal hits, model work, timing, and risk. Show changed menus and pools, positive and negative changes, the largest losses with locations, and contrasts against nominal, gain, and shift. Report absolute regret above 0.5 and losses above 0.5 in the same chosen action after drift. Measure matched changes in count versus fixed and count versus zero within the same pools under the two execution labels. All comparisons outside the registered requirements are descriptive.

## Changes before Collection

Review of the initial protocol identified the need to distinguish count from nominal directly, guard against dilution by unchanged pools, and separate time saved from acceptable overhead. Before collection we added the four nominal contrasts, the conditional risk requirements, and the 2% timing margin. The first draft used 52 tests and a strict timing advantage. Its SHA-256 was `e01d716aad26bff4a795a6f434634133ffa84cee981daecfd215d6dbc475b1ed`. No seeds or generator settings changed.
