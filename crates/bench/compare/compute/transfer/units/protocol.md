# When to Forget the First Prediction

## Question

Arbolearn gives the first prediction at a decision or predicted chance node one vote. Does dropping it when the local menu has been covered lower the regret of the played action on new dynamics? We expect the strongest effect with a stale prediction and eight visits. Use two experiments. Replay the original tree first. Only if development shows a material change, rerun search with the changed backup throughout. Replaying a finished tree cannot establish what a different search would visit.

An exploratory check used 64 separate maps, both budgets, and strides one and two. It motivated the coverage rule and the focus on stale predictions. Multiplying all values by powers of two left the default decisions unchanged for exponents −20, −10, and 20. Very small numbers reached the absolute denominator floor. Keep the formal comparison in original units with a small boundary test for unit changes.

## Task and Information

A map is a ring of 13 sites. Start at site zero. Each byte specifies a destination reward equal to its low seven bits divided by 256. The high bit gives the local number of the left action. The other action goes right. Take the reward on arrival and discount by one half indefinitely, with no terminal. Total return lies between zero and one. A dry actuator always succeeds. A wet one takes the opposite direction on failure. Start with stride one and success probability 3/4 when wet.

For each map, compute exactly two Bellman optimality sweeps from zero under this source law, separately for each actuator. Freeze both action values from the second sweep. The prior gives weights three and one to the higher and lower predictions, breaking ties toward slot zero. The decision value is their maximum. The afterstate value is the old score for the chosen action, including reward and discount. Search and the one-step control have the true current transition model. They can see the frozen predictions at visited sites. No method sees the scoring labels. Slot order varies across sites and maps. Source and target keep the same labels within a map, so this tests stale predictions, not discovery of a correspondence.

Develop and validate on stride one and on stride two with the same success probabilities. Test on fresh stride-one maps and the same maps with stride three. With stride three the wet success probability also changes to 5/8. This joint shift cannot separate those two effects. Hold the entire map fixed across arms, budgets, actuators, and strides. Report the eight cells separately. Draw 128 maps for development, 128 for validation, and 512 for each of two blind panels. Do not stop, replace, or exclude maps within a stage.

## Methods

Use serial Arbolearn model search, Sequential Halving with the default cap of 16, Tracking, Standardized, and zero root noise. Both actions receive half of 8 or 32 visits. Each visit adds one node. A dry transition pays the destination reward and discounts the child by one half. A wet move goes to an afterstate with zero reward and unit discount. Each weather outcome then uses the dry transition for its realized direction. Model rows and physical steps therefore differ.

Keep each unexpanded prediction. At an expanded node let n count visits to outgoing edges. Compute m by weighting their current Q values by visits at decisions or by probability conditional on the visited support at chance nodes. Use the value `(w U + n m) / (w + n)` for prediction U. **Live** is Arbolearn's native one vote. **Zero** always drops it. **Covered** drops it only when both local edges have visits, including at chance nodes. This does not imply that deeper predictions are correct. Keep all priors, first evaluations, missing-action completion, residuals, and root scoring rules in place. For a fixed tree reuse its original scale. For each fresh search compute it on that search. Choose the larger of log prior plus scale times Q, breaking ties toward slot zero.

For **Fixed**, rank weights 0, 1/2, 1, 2, and 4 separately for each actuator, budget, and experiment by mean development regret across the two strides. Select between the best two by validation regret with the same weights on strides. Break ties by smaller weight. Reuse duplicate methods with their original names. Freeze choices before any test panel. **Direct** plays the prior mode. **Step** maximizes the exact one-step expectation of reward plus discounted frozen decision value in the current model. These cheaper controls break ties toward slot zero.

Use the development replay as the only gate for starting fresh searches. Continue if Zero or Covered reduces mean regret against Live by at least 0.001 in either actuator with changed stride at eight visits. Otherwise finish the fixed-tree comparison only. Run every active experiment on both full panels if the following additional screen passes. Mark any change after reading test results exploratory. Rerun failed stages only with identical inputs.

### Development Amendment

The first protocol had SHA-256 `f732eeea7032573f9b108a94fc53d6e42eb5e0f61f605583cd6db3be0aaa24f8`. After reading the native development panel and before collecting any fresh searches, we added a second screen. Continue to validation and blind testing only if **the same** fresh Zero or Covered policy reduces mean regret against **both** Live and Step by at least 0.001 in a single changed cell at either budget. Otherwise keep the development results descriptive and leave the other salts unused. The screen deliberately favors simple low-cost comparisons. It can miss a change that helps on other dynamics. It provides no independent confirmation.

An external review motivated the stronger Step comparison. For attribution, also read the fresh trees with the scale of Live. That intervention changes only the last decision. It preserves the earlier change in visits and scale. Report differences relative to the fresh search separately. Record every comparison whose absolute difference of log scores is at most 1e−12. Keep the sign of the actual comparison. The scoring tolerance applies only to whether the action counts as a hit.

## Costs and Independent Checks

Charge two sweeps of 13 sites and two actions per source, with one outcome per dry action and two per wet action. Direct uses one initial row, Step adds two or six recurrent rows, and each search adds its visit budget to one initial row. Record total tuning and test costs, separating unique searches and additional fixed-tree reads from hypothetical deployment. A replay visits all edges but requests no model rows. Neither changing the backup nor dropping the vote saves the prediction call. Separate process times from compilation and transfer. Count scoring separately.

Reconstruct every tree from its support masks in depth-first order, visiting the parent first. Verify the native backup, the vote alternatives, and the root decision independently. Check the zero-weight read against `Outcome::revalue(Rule::Visits)`. Generate the experimental search in an isolated source copy. Require exact agreement with native one-vote records before interpreting changed weights. Score the chosen first action with optimal continuation under the target law. Compute its action values by 56 Bellman sweeps from zero. The absolute truncation error is at most 2^−56 in real arithmetic. Treat gaps within 1e−12 as ties when scoring hits. Report regret, hits, action changes, tree changes, numbers of losses, worst losses, and large losses above 0.05 of the fixed return bound.

## Decisions and Error Budget

For each experiment and each cell compare Zero to Live, Covered to Live, Covered to Zero, Covered to Fixed, Zero to Fixed, Covered to Step, and Zero to Step. Positive gain means lower regret. Retain duplicate comparisons. Use one paired difference per map and pool both test panels. Reserve a joint 5% error budget for 2 experiments × 8 cells × 7 contrasts × 2 endpoints. Do not redistribute unused shares. At 0.05/224 per endpoint, give a two-sided paired normal interval for mean gain and a one-sided exact binomial upper bound on the probability of a large loss. Report panel means and the number of nonzero differences. Normal intervals are approximate. With fewer than 30 nonzero differences, make no confirmatory mean claim. The Direct control is descriptive.

Call a cell an improvement only if both panels gain, the corrected lower limit exceeds zero, the pooled gain reaches 0.001, and the corrected upper risk limit is at most 2%. General adoption would require this against Live, Fixed, and Step in all changed cells of the fresh searches and no decline above 0.001 in either panel of any familiar cell. A replay alone cannot qualify. Do not infer a default across tasks from this one family.

## Streams

Take the first 13 bytes of SHA-256 over ASCII `units:v1:NAME:INDEX:` followed by the panel's 32 salt bytes. Count from zero in decimal. Verify all map identifiers are unique, including the 64 pilot maps from ASCII `units:v1:pilot:INDEX`. The SHA-256 digests below commit to the raw salts. Release the salts as reproduction inputs.

- develop uses `0614f0fbfac760477ed2bf03b9a5be7cbed60d2525f1bc7179abad8ab5f6c4c3`.
- validate uses `6f52569715b5c339b1ae6456c09bc3d80e76160a214b2e73cdca0117a4d915f4`.
- a uses `85ea857c6707995237b2aa5f40afcc9e86cc18b10f81e633fb4000ad506c5bbe`.
- b uses `bf41a00582235a2bc2849bbd92934232774b8b5cc18654167f868bf2a3c9e9b9`.
