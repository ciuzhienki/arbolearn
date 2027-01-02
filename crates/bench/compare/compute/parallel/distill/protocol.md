# Can One Policy Replace Repeated Search?

Screen the value of offline search labels on two new tasks with exact solutions. The earlier [collection comparison](../../../representation/auxiliary/collection/README.md) varied who visited each state. Here the same behavior supplies every teacher with the same roots. Change only who supplies the action label. Keep the current search and learning APIs unchanged.

## Offline Planning

All eight items or prices are public at the start. These are offline scheduling tasks. A forecaster facing unknown future prices would have a different information set. Every method receives the full remaining sequence, remaining time, and current stock or capacity. Payoffs are integer ticks divided by 32 times K, where K is 2²⁰. Use undiscounted totals and fixed legal order. Let u be a fresh integer from 1 through K in every period.

- **Load** starts with eight free units. Skip or take the current item. Its size s is independently uniform from 1 through 5. Taking is legal when it fits. It consumes s units and pays 4u. Shifted paths replace u by the integer part of (u + sK/5) / 2. This introduces a positive size and value association.
- **Storage** starts with one charged unit and holds at most three. Idle, buy one unit for 4u, or sell one for 3u. Trades must fit the store and unused stock expires worthless. Shifted paths keep the first price. Later prices are the integer part of (three times the previous shifted price plus u) / 4.

Generate the two shifts from the same base paths as their ordinary counterparts. This tests the change in the distribution of visible attributes. The transitions, rewards conditional on the path, and legal rules are deterministic. Seeds identify fresh instances and independent fits. The two tasks use separate fitted policies. Neither task represents transfer of one set of weights to a different game.

## Teachers and Students

Start each block with 128 paths. Follow a uniform legal behavior policy for eight steps, independent of all teachers. Keep forced actions. Label every visited state, giving 1,024 hard action labels per teacher.

- **C** tries each legal action once and then takes actions with maximum immediate reward to the end. It trains a single network without tree search. Its direct use still costs successor transitions.
- **S** runs a fresh [Arbolearn search](../../../../../../src/search.rs) at each root with 16 visits, the default configuration and sequential halving, no Gumbel noise, one request at a time, uniform priors, and zero leaf values. Use the played action, including when a solved root stops early.
- **F** solves the suffix problem at every stage and stock by dynamic programming (DP). Compute a table once per path. Use the optimal action at each visited state. Neither C nor S sees this table.

Use the first maximizer for greedy decisions, C, F, and students. Report the quality of teacher labels independently with the DP action values. The all-state computation used for this check is part of F's teacher work. C and S have no such cost in deployment.

The student is a Burn MLP with 16 hidden units and one output per action. Encode the stock or capacity relative to its limit, remaining time divided by eight, and the remaining prices or item values divided by K. Include item sizes divided by five. Start each sequence at the current period and pad with zeros. Fit one-hot cross entropy over all outputs and restrict deployment to legal actions. Use identical initial weights and a common row permutation per epoch for the three teachers and both rates. Train 12 epochs in batches of 32 with Adam. Deploy only the final online model. Export the single precision parameters and evaluate them with serial double precision sums. Compare the scores against Burn on the first 32 training rows of each fit.

## Design and Comparisons

Commit disjoint stream bases for paths, behavior, weights, permutations, and evaluation before training. Each block has its own offsets. Check path separation. Do not treat the eight stages, test paths, or rates as independent training replicates.

1. In eight development blocks per task train each student at rates 0.003 and 0.01. Choose the higher mean return over the 32 fresh paths per block, preferring 0.003 on ties. No exact values enter tuning. Charge both fits and all selection rollouts to development. Compute each teacher only once per block. Freeze all six choices before validation.
2. Use a separate validation block per task to check sampling, legality, labels, scores, returns, and deployment costs on 32 more paths. Stop for an implementation failure. Never revise the selected rates based on these paths.
3. Use two independent panels of eight blocks per task with the selected rates. Each fit receives 64 original paths and their 64 shifted counterparts. Finish both panels before reading results.

Compare all three students with direct greedy play, direct C, fresh 16-visit search, a stronger 64-visit search with subtree reuse and retained statistics, and cached DP. Count any copies or action transitions made through the game interface. Record actual visits, root coverage, action values examined by the planners, teacher time, all training and validation work, and end-to-end deployment times. Search need not spend unused visits on solved positions. C and F have different workloads even though the number of teacher labels is equal. The controls include both identical network budgets and different online costs.

For each candidate S and F use separate paired contrasts with the C student on original paths. Give each training block equal weight. Use approximate two-sided Student intervals, Bonferroni adjusted over four means at family error 0.05. Report path and block decreases, worst and lower 5% path differences, shortfalls from optimal return, and the number and fraction of trajectories with at least 0.025 lost to the paired control. The shifted results are stress tests using the same fitted models.

Recommend independent confirmation only if a candidate passes every requirement on both tasks.

- The adjusted lower bound against the C student is positive, both panel means are positive, and the pooled gain is at least 0.002.
- Let B be the largest mean of the C student, direct greedy, and direct C. The student recovers at least 80% of the difference between B and optimal mean return. Require a positive improvement over B on the original paths.
- On shifted paths its mean return is no worse than the C student. The number of severe losses to optimal play cannot increase relative to that student on either distribution.
- Deployment is cheaper than both cached DP and the stronger online search on original paths. The measured total cost recovers by 100,000 distinct deployments, including the full development and validation bills for that candidate on the task and one fresh fit. This threshold reflects one intended use case.

Rotate measurement order by block. Time a whole decision sequence including transitions, legal checks, and feature creation. For cached DP include one table build per new path and all eight lookups. For the students include eight forward passes per path. Run inference one state at a time. Repeating a known identical path can instead reuse a complete schedule and has no claim of savings here. Use mean time per path and the mean held-out fit cost. Divide one-time costs by per-path savings and round up. If savings are zero or negative, report no break-even. These clocks describe one CPU workload. A failure stops this route without a new confirmation panel or a default change.

The original run uses a single CPU worker. Charge every candidate for shared path generation (including the evaluation inputs) and behavior once per block. Add that candidate's labels and fits, including export and the 32 probe calls, and its policy evaluations at both rates in development or at its chosen rate in validation. Count a new fit before any test queries. Charge online alternatives for their own per-path work from the same public inputs. This convention slightly overcharges the student for input generation. Report query counts and clocks separately. A new run may change the timing decision.

Apply Fisher and Yates permutations to the initial row order separately each epoch. Training and evaluation use indexed [uniform draws](../../history/task.rs). Rotate teachers and deployment methods by block index. Start each test panel at offsets zero and eight respectively. Count a lower tail of 52 among 1,024 test paths, the ceiling of 5%. Use raw totals before normalization for counts. A label is optimal whenever its exact action value ties the best value.

## Decision Boundaries

Pool both panels for every interval, using 16 paired block means, 15 degrees of freedom, and critical value 2.836628 for the four primary intervals. Keep panel-specific sign checks. For the shifted stress test, the point estimate is a veto even though no positive effect is claimed. The primary interval family does not include shifted paths.

Use a separate family of 24 two-sided secondary intervals with 95% family coverage and critical value 3.712896. These are screening guards. They have no joint 95% coverage claim with the four primary intervals. For each task and candidate require the following lower bounds.

- Against fresh and reused online search separately on original paths, and against the C student on shifted paths, require at least −0.002.
- For each fixed comparator R among direct greedy, direct C, and the C student, require a lower bound of at least zero on student return minus 0.8 times optimal return minus 0.2 times R. This tests the recovery floor without dividing by a possibly tiny estimated gap or selecting one rival after testing.

The severe loss comparison uses equally sized blocks. Summing path counts is equivalent to comparing block means of counts. It is an empirical veto and does not certify safety. If the C student is already within 0.002 of the optimum, report that the required improvement is unattainable in that cell. Inability to meet the floor even when imitating F limits what we can attribute to the quality of S labels. F supplies optimal labels on sampled roots but need not yield the best approximation in a restricted model.

Count forced training rows, where the three teachers agree. Cross entropy has a term for every action, including illegal ones. Illegal actions have zero target mass but can take gradient effort. Retain the same public single-head learner across teachers. Count how often the raw largest score is illegal before enforcing the mask. A masked training objective could give different results.

Report recovery costs against each deployed comparator using both the fresh training bill and the full bill. Only the latter enters the cost gate. A preflight on unrelated synthetic paths showed cached DP is likely cheaper than even one network. Use fixed-size arrays and one pass over legal actions for DP. Preserve this veto and report separately whether the students could replace search if a compact DP table were unavailable. That conditional comparison cannot authorize a default change.
