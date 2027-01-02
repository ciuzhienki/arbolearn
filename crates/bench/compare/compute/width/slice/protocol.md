# How Should a Pool Spend Its Last Verification Moves?

## Prediction

Keep the [midgame setup](../verify/protocol.md) at B of 32. Freeze the same model, moves, and random streams across schedulers within each new pool. Compare two ways to check proposed changes. We predict that finishing small gap positions first yields higher mean payoff at a cap of 8,192 played moves, while taking turns gives higher mean payoff at 16,384. Test the change in direction against an independently tuned order. All primary means count **every online pool**. No event in the pool is a reason to exclude it.

This prediction came from exploratory replay on the previous 4,096 blind pools. We tried caps of 2,048, 4,096, 8,192, 16,384, and 32,768 moves. Of all pools, 2,920 had at least one proposal and 1,309 had two or more. At 8,192 and 16,384 moves, 326 and 464 pools differed in mean payoff. The small gap advantage over taking turns was 0.000223 and −0.000479, with standard deviations 0.00672 and 0.00666. These estimates are subject to selection. At 16,384 independent new pools, 3.6 standard errors are about 0.00019 at either cap. This approximates an 80% power target with a conservative normal threshold. It gives no power guarantee for a change in direction, the tuned comparison, or a sparse risk denominator.

The two small gap differences correlated at 0.430. Their difference had mean 0.000702, standard deviation 0.00715, and 633 nonzero pools. Its planning threshold is 0.000201. In 100,000 paired normal simulations of both panels using these means and covariance, 95.96% met the three interval and direction criteria. Halving both effects lowered that fraction to 33.92%. These calculations use the old variances, ignore sparse counts and risk, and give no correction for choosing the two caps on old data.

## Frozen Search and Proposals

Refit the regression deterministically from the [earlier seed](../../../../measurements/samples.md) (`../verify/seeds.json`) and require the prior coefficient digest. Draw eight new Othello positions per pool with 24 squares left, at least two placements each. Use the [same rules](../verify/verify.rs) for the opening, graph search, and paired continuations. With uniform priors, Tracking, Standardized values, no noise, and up to 16 candidates, plan 48 visits. Freeze the recommendation a after 32 and the candidate c after 48 on the same graph. Permit earlier proof stops. If a equals c, keep a and spend no verification moves. Use only the original mover's coordinates.

The gap at 32 is the absolute difference between the estimated payoff of a and the best visited rival. Round each estimate to millionths. A missing estimate gives a zero gap. Ties between positions prefer the lower slot. Test four orders over the same proposals.

- Round checks each open proposal in slot order through 16 pairs, then each survivor through 32, then 64, 128, and 256.
- Slot follows slot order, staying with a proposal to acceptance or 256 pairs before starting the next.
- Gap follows the same procedure as Slot in ascending order of gap.
- Wide follows the same procedure as Slot in descending order of gap.

On 256 development pools keep the two best of Slot, Gap, and Wide by mean payoff. On 256 independent validation pools choose the best finalist. Prefer the listed serial order on ties. Tune separately for each cap. Lock choices, both selection sets, and training output before either blind panel. Charge all three serial alternatives on both sets.

For a separate descriptive comparison, use every eighth pool starting at index zero on each blind panel, for 1,024 pools per panel. Stop the model at 32 and propose the highest visited rival of a with ties by lowest square. Skip if missing. Check in ascending order of gap at the same two caps. Label this direct policy `rival` and Gap on these same pools `subset`. Reuse the paired observations when this action equals c and draw an independent stream otherwise. This proposal uses only the paid 32 visit prefix. It buys fewer model calls. Compare with Gap on these same pools and keep this analysis separate from the primary tests.

## Hard Budgets

A verification pair plays a and the proposal separately and follows uniform play to termination, sharing a fresh random tape within the pair. Count both first moves and every pass. At cumulative pair counts 16, 32, 64, 128, and 256, apply the [earlier evidence test](../verify/actions.py). Accept only a positive sample mean and mixture value at least 160. Stop that proposal on first acceptance. Otherwise retain a. Each policy considers at most one proposal per position, fixed before verification. The previous 5% bound against a decline of at least 0.25 in expected payoff applies separately to each policy under the same assumptions on independent pairs. A cap can only remove acceptances from this event.

Pay one move at a time and stop when the pool runs out. If the last batch ends exactly at the cap, evaluate that checkpoint. Otherwise discard any incomplete check and keep a there. Charge its partial moves. Offline, a batch costing more than the remaining balance consumes that balance without exposing its counts. Partial batches never inform another decision. Do not use unseen batch lengths in scheduling.

Each proposal has a fixed demand through first acceptance or exhaustion under the common random tape. Every work conserving order pays exactly the minimum of the cap and total demand. The four orders also use the same search graphs. Require paired identity of actual model rows, visits, and verification moves in every pool, including charges for unfinished checks. Report active pools, pools with competing proposals, pools constrained by the cap, paid but unfinished batches, differences in choices, and unequal payoffs. Separate missing estimates from equal rounded estimates. These are diagnostic subsets. A visit may cross several edges. Verification moves and visits are different counts.

## Scoring and Risk

Score only under uniform play. Use 1 for a win, 0 for a draw, and −1 for a loss. Use the first 1,024 independently sampled pairs for mean gain against a. Unchanged decisions score zero difference. The [previous audit](../verify/protocol.md#independent-scoring) continues to 4,096, 16,384, and 65,536 pairs only for severe changes. Use its same strict interval test around −0.25. At most 131,072 blind decisions plus 4,096 selection decisions and 16,384 direct rival checks each have four looks. The simultaneous error is below 0.001 by the same Hoeffding calculation.

Count certain severe cases separately. Include unresolved cases in the conservative risk count. Use one sided exact upper binomial limits on the chance of one or more severe switches over all blind pools and over pools with at least one switch. Combine panels for both. Use 0.049 divided by 24 for four primary orders and two subset policies at two caps with both denominators. A risk pass requires both upper limits strictly below 0.05. Empty denominators are unresolved. Do not interpret a miss as proof of excess risk. Report first worst cases, paired wins turning into losses, and reverse recoveries. These paired outcomes depend on the random coupling. The task does not score optimal play.

## Confirmatory Tests

Use two independent panels of 8,192 pools each. The unit is a pool mean over eight positions. The same positions and observation streams serve both caps. Let D be Gap minus Round and T the selected serial control at each cap. Fix four paired contrasts before collection.

1. D at 8,192 moves.
2. Negative D at 16,384 moves.
3. D at 8,192 minus D at 16,384 on the same pools.
4. Half the sum of Gap minus T at 8,192 and Round minus T at 16,384.

Use simultaneous two sided 95% normal intervals with Bonferroni correction over the four contrasts. For each, require at least 32 nonzero differences, positive variance, a positive mean on each panel, and a positive lower endpoint. Require all first three for a reversal. The last contrast tests whether choosing the order by cap beats the tuned serial alternative. An operational recommendation additionally requires the respective winning policies to pass both risk limits at their caps and satisfy work identity. Treat risk and payoff as separate families. Report covariance through the paired difference in the third contrast. Do not extend a result to different model fits or continuation rules.

## Collection

Before development commit a source inventory, worker and protocol digests, and four independent local salt commitments. Reject overlapping job streams including those from the earlier verification study. Use separate streams for the opening, search, verification, and audit. Preserve the original data. Do not inspect blind results until both panels complete. If pure infrastructure fails, rerun the same inputs. A changed protocol or analysis after opening requires new panels.

Generate each trajectory once and retain counts by batch. Report collection and independent scoring separately from standalone policy costs. Time the worker and scheduling separately. A partial batch lacks an individual time stamp. Report bounds using completed batches alone and including the full interrupted batch. All timings are descriptive. Independently check a sample of game counts, the allocations, and the numerical tests. Archive and verify a separate copy.
