# Splitting a Search Budget across Random Action Orders

## Questions

Does searching with a second action order improve decisions after charging for both trees? Does reversing the same order reduce variance more than drawing a fresh one? How much of a change comes from combining visit counts at the root? The [previous experiment](../effort/README.md) found that controlling visits alone left different numbers of model predictions.

The experiment is diagnostic. A combined search estimates returns under the paths it visited. No arm is eligible to replace the default search in this experiment.

## Arms

Use the same exact transition functions from public observations, discount 0.97, zero tail, decision horizon 16, uniform legal priors, and no search noise as in the [order experiment](../order/protocol.md). Use independent random streams for each episode and decision. Each action has its physical ID throughout. Generate the interior permutation from the root stream and the physical action path. Reversing order must reverse the same permutation on a shared path even when the two trees expand different nodes first. Leave the ordinary tree tie shuffler off.

| Arm | Trees | Order |
| --- | --- | --- |
| Single | One full budget | Draw a permutation at every node. |
| Repeat | Two half budgets | Repeat the same order. Search twice and charge both. |
| Fresh | Two half budgets | Use the first tree from Repeat and draw independent permutations for the second. |
| Reverse | Two half budgets | Use the first tree from Repeat and reverse every permutation in the second tree. |

Use the same first stream in every arm. Require identical physical counts, Q values, and recommendations between the two trees in Repeat. Never reuse a prediction in place of computing the second tree in deployment. Count initial rows separately from predicted transitions.

For each action, pool the visits and average its Q values with weights proportional to visits. Use the reported f64 means. An aggregate of rounded means need not equal a single rounding over all original samples. Count additional decisions on fixed roots from weighting each tree equally instead. Neither estimator represents an unbiased sample of optimal play. In particular, a high estimate can itself earn more visits.

Use two readouts on each arm.

- **Visits** maximizes completed visits, then the pooled Q.
- **Value** maximizes the pooled Q regardless of counts.

Both settle exact residual ties by one independent uniform permutation shared by all arms on that decision. Retain disagreement with the first tree's native recommendation. At a binary root with equal completed counts these two readouts should agree. At a three-action root, the identity of the last two survivors can matter even when both pooled Q values are close.

## Real Decisions

Run a development panel and a separate replication panel. Each has eight blocks per task and 32 independent episode starts per block. Block indices run from 0 through 7. Start with 42,000,000 in development and 43,000,000 in replication. Add 100 times the block index and a further 10,000 on Pendulum. Use block seed plus one for evaluation, plus two for the fixed observations, and plus three for their order stream. Preserve the same starts across arms, caps, and readouts. CartPole runs up to 500 steps. Pendulum uses torques of −2, 0, and 2 for up to 200 steps. Evaluate all variants in both panels without selecting a winner on development.

Run each arm and readout with 128 total requested visits. Repeat with a ceiling of 32 new predictions per decision divided evenly across the trees. Do not transfer unused visits or predictions between trees. A ceiling can change a tree's readout while leaving the announced halving schedule intact. Record actual visits, predicted transitions, initial rows, and episode returns. The primary contrasts at full visits with the Visits readout are Fresh minus Single and Reverse minus Fresh. Repeat minus Single diagnoses splitting. All capped and Value contrasts are diagnostics.

Report mean differences and paired standard errors across the eight block means in each panel, counts of better and worse episode starts, and worst differences. A positive signal requires a difference exceeding two standard errors in both panels on that task. This descriptive threshold offers no simultaneous guarantee across contrasts or environments. Neither within-episode roots nor different permutations of a single root count as independent tests of control quality. Keep every loss and inconclusive result.

## Fixed Observations

Use the first 128 of 512 observations from a uniform behavior policy in each block. Run the four arms at 128 visits and at 120 visits. Under the usual three-action halving schedule, the finished visit counts can be 54, 53, and 21 at 128, compared with 27, 27, and 10 for each tree at 64. At 120 the counts are 50, 50, and 20 versus two sets of 25, 25, and 10. The second budget removes a single visit advantage among the two finalists. Record actual count patterns instead of assuming these allocations.

For the 128-visit searches repeat the comparison at a matched transition count for each observation. Set C to the smaller of half the Single count rounded down and the smallest count for any half tree. Cap Single at 2C and each half tree at C. Skip this matched comparison if C is less than the menu width and report all such roots. Check all matchable roots for exact spending. Check that a tree whose limit does not bind preserves its evidence. This comparison uses knowledge of all the uncapped outcomes. It cannot set a deployment limit.

On the first 32 fixed observations per block, draw 16 new sets of permutations for the half-budget trees at 64 visits. Compare the first tree's difference between Q for the last and first physical actions with the corresponding difference in the Fresh and Reverse partners. Center differences within each observation before pooling sums of products. Compare correlations and the variance of the equal-weight pair averages. Report constant groups explicitly. These measurements describe the same root and the given action contrast. They do not measure the variance of the return of the policy.
