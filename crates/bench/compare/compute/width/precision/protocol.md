# Where Is Another Search Worth Its Cost?

## Question

Before running any search, can a bound on the expected gain from new observations improve the allocation of 32 visits to eight menus with forecasts of different precision? The simple alternative is to search the least sampled menus. Require evidence against that alternative, against the selected fixed schedule, and against a random placement of identical searches. Distinguish gains at equal model cost from gains at equal or lower latency.

This is a new experiment on the same contract graph as the [study of changes after search](../switch/README.md). We vary the sample counts. The distribution of offers and the graph stay fixed. No previous observations or fitted thresholds enter selection.

## Menus and Information

One independent pool contains eight menus of 32 offers each. Draw each success probability independently from a uniform distribution on the unit interval. An offer with rate p has expected return `9p`. A decision can observe two independent forecasts, each based on n Bernoulli trials for each offer. Every menu independently chooses one of two sample sizes with equal probability.

- Use n of 4 or 16 in development and validation.
- Use n of 2 or 8 on both blind panels. Neither count has appeared in selection.

Fit one payment model using 16 additional observations per offer. Only search can reveal its counts through backed-up values. The scheduler can use n, the two forecast counts, and a seed for tie breaking. It never sees fitted payments, true rates, labels, or another method's decisions. Charge all observations including unused payments once per pool.

Zero search makes one initial prediction and selects a uniform draw among offers with the highest combined count. Put that seeded fallback first for every search, followed by the other offers in descending combined count and ascending index. For width W, run W/2 two-candidate Sequential Halving searches with the same initial prediction, zero noise, four visits per pair, and no new model fitting. Recover each payment count from the two visits to its offer. Recommend the largest sum over the three sets of observations, using candidate order for ties.

All paid policies apply the same [shared limit](../switch/protocol.md#conditional-loss). The posterior for an offer with k combined hits before payment is `Beta(k+1, 2n-k+1)`. After h more hits it is `Beta(k+h+1, 2n+16-k-h+1)`. Both the proposal and the fallback have 2n+16 observations in every searched menu. Across the eight menus, maximize total expected gain from accepting positive proposals subject to at most 5% predicted risk of any loss above 0.5 relative to fallback. Use a common exact integer scale for gains across sample sizes. Round each risk upward to one basis point before multiplying survival probabilities. Break ties by lower risk and then smaller acceptance bit mask. Report performance against the fallback including unchanged pools and separately on changed pools. The bound assumes the correct stable model.

## Estimating Search Gains

For each offer in the first four let m be its posterior mean before search. The posterior mean after 16 further trials is a random variable with expectation m and variance

```text
v = 16 m (1 - m) / ((2n + 3)(2n + 18)).
```

For each of the three challengers i let d be the difference between the fallback mean and its mean. Let D be the challenger's updated mean minus the updated fallback mean. The expected positive part of D is at most half the square root of its second moment minus half of d, because the expected absolute value cannot exceed the square root of the second moment. An upper bound on expected return improvement is therefore

```text
score = (9/2) sum_i (sqrt(d_i^2 + v_0 + v_i) - d_i).
```

The maximum positive improvement is at most the sum of positive improvements. Conditional independence gives the variance of each difference, even though different challengers share the same fallback. The bound applies before observing the payments. It bounds expected improvement from the four-offer recommendation before the shared limit. It need not be tight or predict a particular outcome. Rank by descending score rounded to the nearest millionth, with ties rounded upward and then broken by menu position.

## Policies and Selection

Every policy pays for one initial row per menu including skipped menus. A searched offer costs two further model rows. The central comparison has 40 rows per pool. A fixed schedule always searches the first specified menus without using the forecasts. All pools have independent random menu order.

| Method | Menus | Width | Visits |
| --- | --- | ---: | ---: |
| Zero | None | 0 | 0 |
| Fixed two | All | 2 | 32 |
| Fixed four | First four | 4 | 32 |
| Fixed eight | First two | 8 | 32 |
| Count | Four smallest n, then position | 4 | 32 |
| Random | Four chosen uniformly without replacement | 4 | 32 |
| Score | Four highest scores | 4 | 32 |
| Full | All | 4 | 64 |
| Low two | First four | 2 | 16 |
| Low four | First two | 4 | 16 |
| Save | Prefix of the score order | 4 | 0 to 32 |
| Shift | Save shifted one menu to the left | 4 | 0 to 32 |

Fixed four and random placement have the same marginal distribution under independent menu order. Their results are correlated. For the main fixed control, advance the two best fixed schedules at 32 visits by mean development regret. Select by lowest validation regret. Break ties by smaller width. Also select the better low schedule by validation regret, breaking ties by development regret and then width. The score and count methods have no fitted parameters.

For the separate savings diagnostic, sort the four leading scores. Choose the shortest prefix covering at least a fixed percentage of their sum. Use integer comparisons. A zero target selects no menu. Try percentages 0, 25, 40, 50, 60, 75, 90, and 100. Recompute the shared limit using only the paid menus kept in that prefix. An eligible option must average at most 16 visits in development and in validation. Among eligible development choices, advance the best three by lowest mean development regret plus zero. Use validation to check eligibility and minimize regret among these finalists. Break ties by fewer average visits on the relevant panel and then smaller percentage. Apply this percentage without a new cap on blind mean spending. It may exceed the lower fixed budget after transfer. Shift keeps the actual quota per pool. Its cyclic placement is dependent on other menus and differs from an independent random permutation.

During selection run zero, both low schedules, the three main fixed schedules, score, and full. Use only score's paid observations to evaluate all savings prefixes without extra inference. Refit nothing on validation. On blind pools execute all twelve schedules separately. Never share inference or timing across them. Disclose unused visits against 32 for savings and shift, and extra visits for full. Include every rejected proposal and all guard work.

## Panels and Cost

Use 192 development pools, 192 validation pools, and two independent blind panels of 2,112 pools each. Derive each pool seed from the first 64 bits of SHA-256 over `precision:<salt>:<decimal index>` starting at zero. Reject overlap with earlier width seeds. Commit the four independent 256-bit hexadecimal salts by SHA-256, freeze source and protocol before collection, and freeze the selected rules before issuing blind jobs. Keep both blind panels closed until they complete. Preserve any partial records. Only a documented interruption before inspection permits an unchanged rerun of an interrupted panel.

Use a single pinned CPU. Time an eight-menu decision from scheduling through initial model calls, all paid searches, protection, and selected actions. Record the scheduling and protection components. Charge table preparation separately once per process and show its amortized cost. A standalone zero search needs only forecast observations. Report common model preparation, observation counts, compiler work, total model rows, visits, skipped menus, and choices separately. Exclude serialization and compression from decision clocks.

Rotate a balanced order of the twelve policies across blind pools, using cyclic offsets of `0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6`. This balances positions and predecessors within a pool for each block of twelve pools. It does not balance predecessors across pool boundaries. Use the analogous eight-policy order before blind evaluation.

## Decisions

Use six one-sided tests at a Bonferroni tail of 0.05/6. Require the pooled corrected bound and the observed direction within both blind panels. No test with zero estimated variance establishes a gain. The four gain tests use mean return differences per menu within independent paired pools with sample standard deviations and normal lower bounds. They have no finite-sample guarantee.

1. Score improves return against each of the three 32-visit fixed schedules, including the selected schedule. Require all three one-sided inequalities at the same tail probability as one intersection test. This cannot make a positive conclusion easier.
2. Score improves return against random placement.
3. Score improves return against count alone.
4. Score improves return against zero search.
5. The exact binomial upper limit on the probability of any severe loss in a pool under score relative to zero search lies below 5%. At most 177 of the 4,224 pools may be affected.
6. The lower bound on selected fixed decision time minus score decision time exceeds zero. Compare the complete per-pool clocks. Analyze consecutive twelve-pool block means with the [existing variance estimator](../clock/review.py), using separate panels, lag 4, and Bartlett weights of `1 - lag / 5`. Disclose sensitivity at lags 0 and 16 using the corresponding Bartlett weights. A change in the lag 16 conclusion makes a latency claim unstable.

Only the first five together support an allocation gain at equal model cost. Require all six and stable timing sensitivity for a latency claim. Failure against count leaves the added calculation unjustified. It does not prove that count is itself effective.

Report the full matrix of regret, hits, coverage, severe losses and gains, and worst changes. Include paired outcomes against full search and both lower schedules. Report placements and final actions differing between count and score. Also report count against every fixed schedule, random placement, and zero search. Break down recommendations and guard rejections by n. For savings, report actual rows and time against shift, the selected low schedule, score, and zero. An improvement against a cheaper schedule cannot establish a gain at equal cost. All savings comparisons are descriptive. Report Pearson correlations between the initial score and the gain before and after protection under full coverage. Give the overall correlations and separate values by n. These correlations describe associations and share a guard within each pool. They do not enter selection or the six tests.

## Power Check

Before any measured panel, use 16,384 synthetic pools with the blind precision mixture. Use seed `precision-power-1` in the Python standard generator. Draw latent rates, draw the combined forecast hits directly with 2n Bernoulli trials, pick the fallback uniformly, and simulate payment counts for the first eight offers. Reveal only each policy's paid prefix. Use the actual scoring and protection logic without calling the planner. Estimate the first five tests' pass probabilities by drawing 1,024 paired samples of 4,224 pools with replacement from this reference sample, using seed `precision-draws-1`. Give the empirical paired deviations and approximate 80% detectable gains using the sum of the one-sided normal critical value and the 80th percentile. The simulation has no information about clock noise. A latency gain likewise needs an excess of roughly 3.24 standard errors for 80% power under a normal approximation. Do not change the rules, panel sizes, tests, or selection thresholds based on this exercise.

The score can be loose because each term includes uncertainty in the same fallback. Count and score can also agree when the leading four offers have perfect forecasts. Check the power to distinguish them directly. The main result can be negative even when allocating visits by forecast count looks useful.
