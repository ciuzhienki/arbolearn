# When Should Search Extend a Deployed Decision?

In the [precision comparison](../precision/README.md), protecting the initial choice still left 1,350 severe losses in 4,224 pools against the tuned fixed search. Here the deployed policy already searches two offers per menu. Can a second stage improve on keeping those decisions and on a tuned fixed extension at the same inference budget? Does a simple estimate of the room for improvement suffice? Can the second stage stop without changing a single action?

## What the Planner Knows

Draw independent pools of eight menus in random order. Each menu contains 32 offers with independent success rates drawn uniformly on the unit interval. The [contract graph](../precision/protocol.md) gives an expected return of `9p` for selecting an offer of rate p. For each offer collect two independent forecasts of n Bernoulli trials each and a separate payment sample of 16 trials. Independently per menu choose n with equal probability from 2 and 8 on every panel. Development and validation thus tune the fixed rule on the deployment distribution. All draws are independent conditional on their rates and sample sizes.

Let N equal 2n and k be an offer's combined forecast hits. Order offers by decreasing k and then index. Move a seeded uniform choice among the top ties to the front. This fallback defines zero search. The planner sees the forecasts and n. Payment hits h become available only through paid search. No method sees another method's decisions, the true rates, hidden payment counts, or evaluation labels. Generate raw observation masks once per pool. Each method separately fits the two forecasts and computes payments on demand.

Evaluate the same actions twice. Stable execution uses the original rates. Under hidden drift, independently replace each offer's rate with probability 1/32 by a new independent uniform draw after planning. Share the replacement stream across budgets and methods. Only the independent analysis assigns the two labels. These are correlated outcomes of one pool. All prediction and protection calculations assume stable rates. Independent replacement multiplies the expected return difference by 31/32. Changes in severe losses are of greater interest than a second mean comparison.

## Paying for the Incumbent

Every deployment pays for eight initial model predictions and 32 recurrent rows. Search the first two offers per menu with the [two-candidate Sequential Halving procedure](../precision/main.rs), four visits, zero noise, and two visits per offer. Use the combined forecast as the bootstrap. The first visit has value `q = 9k/N`. After two visits its average is `0.95q + 9h/320`. Require the inferred count to be within 1e-7 of an integer and verify its agreement with the original payment sample independently. The candidate is the first maximum of k+h.

Apply the [shared protection rule](../switch/protocol.md#conditional-loss) relative to the seeded fallback. Given score s, the offer's posterior is `Beta(s+1, N+17-s)`. A proposal of score s over a reference of score t has expected gain `9(s-t)/(N+18)`. Tabulate the probability of a loss over 0.5 by integrating the two beta distributions. Round risk upward to integer basis points. Among subsets of positive proposals with joint survival of at least 95%, maximize total expected gain. Multiply the retained survival probabilities using exact integers. Compare gains on a common integer scale. Break ties by higher survival and then smaller menu mask, starting at the low bit. The deployed actions after protection are W2.

Each extension retains the original prediction, offer order, and both paid counts. Run a new four-visit search for each additional pair in that order on the same fitted graph. Never repeat an initial prediction, revisit a paid pair, or inspect an unpaid value. Model rows define equal inference cost. Tree sizes and elapsed times can differ. Each menu accepts at most four extra pairs, ending at width ten. Denote the actual W2 score by t and the highest original paid score by u. A rejected W2 challenger can make u larger than t. Only an additional offer beating u strictly can trigger a change. Propose the first maximum of the extra scores if eligible. Reapply the shared limit across menus, this time relative to the W2 actions. Keep W2 otherwise. This prevents any improvement from reconsidering an old rejection without new evidence. The two separate 5% limits do not imply a 5% limit relative to zero search.

## Placing the Extra Pairs

All placements use only forecasts and W2 evidence. They decide the complete allocation before seeing another payment. The two budgets add 16 or 32 recurrent rows, corresponding to four or eight pairs. Search all allocated pairs, including those eventually rejected.

- **Keep** returns W2 with no extra work.
- **Fixed** uses the schedule selected on earlier data. Enumerate every integer partition of the pair budget into eight entries between zero and four, sorted from largest to smallest. These are all fixed shapes up to permutations of independent menus. There are five or fifteen shapes. Apply each in order of menu position. Advance the two highest mean stable returns per budget on development. Use independent validation to choose between those two by highest mean stable return. Resolve ties by lexicographically smaller allocation vector at either step. Freeze both choices for both execution conditions.
- **Spread** adds one pair to each of the first four or all eight menus. It belongs to the fixed grid. Rerun it even when selected as Fixed.
- **Count** assigns the largest extensions from Fixed to menus with the fewest forecast observations. Break ties by menu index. This isolates sorting by initial precision while preserving the selected width distribution. If every menu gets one pair, Count reproduces Fixed.
- **Room** gives the next pair to the menu with the largest `(k+16-t)/(N+18)`, using the leading forecast count k of its next pair. This measures attainable improvement without estimating its likelihood. It can spend on a menu where acceptance is impossible.
- **Gain** assigns the next pair by the expected marginal improvement defined below. It spends the entire budget.
- **Stop** follows Gain until no remaining pair can pass the individual risk check. It may skip the entire extension.
- **Fixed Stop** keeps the selected allocation and omits the individually impossible suffix at each menu without reallocating those pairs. This check uses only the shared risk table.

For Room and Gain break equal priorities by fewer extra pairs already assigned to the menu and then smaller menu index. Exclude exhausted menus. A cyclic or random assignment needs no separate test here since Spread uses a fixed prefix of exchangeable menus.

### Expected Improvement

For an unpaid offer the conditional probability of h more successes is

```text
choose(k+h,h) choose(N-k+16-h,16-h) / choose(N+17,16).
```

Let F be the probability that an offer's updated score is below s. For each pair multiply its two F values to give C(s). For the first j additional pairs let M be the largest new score. Define g(s) as s minus t when s exceeds u and the rounded risk relative to t is at most 500 basis points. Otherwise set g(s) to zero. Set g(0) to zero. This isolated-menu calculation ignores competition for risk with other menus.

The marginal value for pair j is the increase in expected g(M) times `9/(N+18)`. For each s from 1 through N+16, multiply `g(s)-g(s-1)` by the probability that all earlier pairs score below s and pair j reaches s. Sum these terms, then scale. The probability is the product of the earlier C values times `1-C_j(s)`. Round to the nearest millionth, with halves upward. Give attainable pairs priority over impossible pairs even if their value rounds to zero. For audit, independently compute the difference of the two expected maxima using exact integer weights.

The highest possible score of the next pair is k+16. The rounded risk cannot increase with the challenger's score. If the highest score cannot pass, no later pair in the same menu can pass. Such a pair cannot displace a feasible proposal at that menu. In the absence of a feasible proposal, every subset including the proposal fails the shared limit. Omitting all these suffixes therefore preserves the final mask and actions. Require equality of accepted masks and actions for Stop against Gain and for Fixed Stop against Fixed in every pool. Include tests with a rejected incumbent challenger, a later perfect payment, and an individually feasible change excluded by the shared limit.

## Collection and Cost

Use 192 independent development pools, 192 validation pools, and two independent blind panels of 2,112 each. Commit [four salts](../../../../measurements/samples.md) (`commitments.json`) by SHA-256 of each 64-character lowercase hexadecimal string. Take the first 64 bits of SHA-256 of `increment:<salt>:<index>` as the pool seed, starting at zero. Use the same operation on `increment-drift:<seed>` for drift. Encode numbers in decimal. Check for collisions within the study. Use unrelated debug seeds only to test implementation. Freeze the source inventory and protocol before measured collection. Record the finalists before validation and the selected controls before issuing blind jobs. Do not inspect either blind panel until both finish. Preserve every failure and partial record. Only a documented interruption before inspection permits repeating the interrupted panel unchanged. Stop on discrepancies. No trimming, exclusions, or optional stopping.

Run the four panels serially on one pinned CPU with a separate process per panel. In development run all fixed candidates independently and in validation run both finalists per budget. On blind data run all eight methods independently per budget including the two Keep calls. Check repeated decisions. In each budget rotate the method list above by the pool index using offsets `0, 1, 7, 2, 6, 3, 5, 4` modulo eight. Swap the budget order every eight pools. Each sixteen-pool block balances positions and predecessors within each budget. Cross-budget carryover remains possible.

Measure decision time from fitting forecasts to releasing all temporary search state, with only a fixed-size record retained. Include ordering, initial and recurrent predictions, fitting each paid offer, both guards, scheduling, and release. Report stages and actual model work separately. Charge shared risk table construction once per process. Both guards use the same table. Charge predictive table preparation to Gain and Stop only. For each policy's standalone comparison amortize its table costs over the panel size. Also report the physical costs of generating observations, building tables, training and selecting fixed schedules, and reviewing results. Separate serialization, compression, compilation, and scoring from the decision clock. Report the zero-search reference from the actual initial choices for quality only. It requires eight initial rows and no paid offers. Do not infer its latency from W2.

## Evidence Required

A severe loss is a decrease in expected return strictly greater than 0.5 at any menu in a pool relative to a named comparator. Count every pool once. Report all pools and separately those with at least one action different from that comparator. Track corresponding severe gains, changed actions, worst locations, absolute regret, and final hits. Compare Room and Gain against Keep, Fixed, Spread, Count, and zero. Report Fixed against Keep and zero. Show Stop's actual spending, agreement with Gain, and complete clocks. Summarize each blind panel and both together. Other contrasts and breakdowns are descriptive.

Use a one-sided Bonferroni tail of 0.05/46. Require the corrected pooled bound and the observed direction on both panels. No zero variance establishes a mean gain. The family contains the following claims.

1. For each budget, execution condition, and method in Room and Gain, test positive mean improvement per menu over Keep. Separately require improvement over Fixed, Spread, and Count as one intersection claim. All three bounds must pass. For each of Keep and Fixed also require the severe-loss probability below 5%. Each risk claim requires both the unconditional and the changed-pool upper bounds to pass as an intersection test. This gives 32 claims.
2. Require positive mean improvement of Gain over Room in each of the four budget and execution combinations to justify the posterior calculation there.
3. For each budget and each of Room and Gain require positive mean `1.02 Fixed time - method time`. These four timing claims allow at most 2% overhead.
4. For each budget require positive mean `Gain time - Stop time` for a speed claim, in addition to exact decision agreement and fewer total rows. Apply the same test to Fixed versus Fixed Stop. Also require a positive mean of `1.02 Fixed Stop time - Stop time` to justify deploying the shorter posterior search against the shorter fixed one. These are six timing claims.

Use paired pool means with sample standard deviations and approximate normal lower bounds for returns. At 4,224 pools, a contrast needs about 0.060 paired standard deviations for 80% power before the panel and joint requirements. Use exact binomial upper bounds for risk. At most 168 affected pools can pass overall. Even with zero losses, at least 134 changed pools are needed for conditional evidence. No changes provide no conditional evidence.

Report the number of positive and negative pool means and the mean after dropping the largest positive contributor, as sensitivity checks on sparse differences. Keep that contributor in all tests.

For time use consecutive sixteen-pool means, preserving panel boundaries. Center within each panel and estimate variance with Bartlett weights `1 - lag/(L+1)` through L of 4. Use a one-sided Student critical value with 131 degrees of freedom, conservatively using the number of blocks in one panel minus one. Also give L of 0 and 16. Require the primary and lag 16 tests for a timing claim. The timing intervals remain approximate.

Recommend replacement in a given setting only if all applicable quality, risk, and time requirements pass. A gain relative to Keep alone justifies neither replacing the selected extension nor claiming equal latency. Limit any result to these contracts, known forecast precision, and this two-stage decision rule.

## Review before Collection

The first draft had SHA-256 `def7bd0eb8963b2e60c392e3fe50cc40008849e4e3cc381ba20aa04948cb8eb9`. Before any measured data, review prompted matching the sample sizes on all four panels, adding Count and Fixed Stop, requiring superiority against the other simple schedules, and reporting sensitivity to sparse differences. The larger design increases the family from 42 to 46 claims and uses 132 complete timing blocks per blind panel. The salt commitments are unchanged.
