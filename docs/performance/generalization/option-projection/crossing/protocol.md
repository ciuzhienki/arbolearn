# A Signal That Changes During a Skill

## Frozen Comparison

Freeze this design before running the new environment. The earlier projection panels used lakes, cliffs, and a door. None used a crossing whose light changes independently of the action. Keep the corridor skill and all candidate rules from the projection study. Do not use target returns to change the source, alignment, schedules, fitting procedure, selection rules, or test thresholds.

The route has nine columns numbered 0 through 8. Each episode begins at column 0 with a green signal. Action 0 waits and action 2 advances one column. There is one crossing on entry to column c. Test every c from 2 through 8, including entry to the goal. These are all possible entries after the first step of an uninterrupted traversal. The first command thus cannot hit a red light.

Check the current color before moving. Waiting always stays in place. Trying to enter c on red has two possible consequences. Under **stop**, the agent stays in place. Under **fail**, the episode ends unsuccessfully. Otherwise movement succeeds. Entry to column 8 pays one and terminates. All other rewards are zero. Red failure takes precedence over goal entry at c = 8. After every physical action, even a terminal one, draw exactly one dynamics word. Toggle the color for the next observation if the top two bits are both zero. Thus each step flips the light with probability 1/4 independently of the action. Reset consumes no words. The two laws, crossing positions, and policies share the sequence of flips for as long as each trajectory is live.

The original actor sees column plus nine times the red indicator. The projected key adds three to the column, aligning the goal with source column 11. The projection hides color and retains primitive IDs. The skill uses the projection locally unless the entire environment is explicitly projected. The negative control swaps 0 and 2 only inside the skill.

## Separation of Data

Use the unchanged 16 search episodes on the source corridor to discover the frozen skill. Fit the primitive actors separately on each target law, position, and block. They see uniform interaction only. Use one physical training log per fit for the two views. The two reports repeat that log deterministically and must agree on shared P and L results. Any difference between laws includes adaptation of the actors to those laws. This tests transfer to new dynamics after fitting the target actor. It does not test switching dynamics after deployment.

Use blocks 2201 through 2216 for the first panel and 2301 through 2316 for the second. Within block b use consecutive seeds from 100000b for 4,096 training episodes, from 100000b + 10000 for 256 validation episodes, and from 100000b + 20000 for 1,024 held-out episodes. Share seed offsets across tasks and arms. Use the prior first-visit estimator, uniform fallback on incomplete coverage, a 64-step horizon, discount 0.97, and zero bootstrap at cutoff.

Run the existing view arms U, P, G, W, L, and N. G uses only the column. P sees both column and color. W and L add the skill to G and P respectively after checking the first command. N reverses the skill. U chooses uniform primitives. The second report keeps P and L and checks command 2 under S, powers of two from 2 through 64 under R, and every continuation under F. The last control must reproduce P's physical commands on all validation and test starts. A uses L only for a positive validation gain over P. V selects the largest strictly positive gain among L, S, and R in that order, defaulting to P. Compare their actual validation costs. Reuse their chosen test rows.

## Primary Tests

Use the held-out mean discounted return J per fit. For each block, first compute these two differences separately under each law.

- Review compares J(R) minus J(L).
- Visibility compares J(P) minus J(G).

For each contrast subtract the stop difference from the fail difference at the same crossing. Give all seven crossings equal weight and average within each block. The unit of replication is the block. Neither crossings sharing seeds nor individual episodes count as independent fitted policies.

For each contrast require a mean interaction greater than 0.01 in both panels and a one-sided conditional sign probability at most 0.05 / 4 in each panel. Count signs relative to +0.01, treating absolute departures up to 1e-10 as ties. For w wins and n non-ties the probability is the upper tail from w inclusive of a fair binomial with n trials. With no non-ties use one. This assumes independent fair signs under the boundary null. The divisor covers two contrasts and two panels. Each contrast stands on its own. No pooling may rescue a failed panel.

Report all block differences, means, paired standard errors across blocks, sign counts, and worst blocks. Also report absolute gains against P, costs, position dependence, rejected and selected losses, and any reversals. These are descriptive. A positive interaction can coexist with harm relative to P. No result changes a runtime default.
