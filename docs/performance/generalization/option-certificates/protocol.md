# Fixed Validation With Return Bounds

The [previous study](../option-work/) found seed-sensitive changes when two competing skills shared the same validation starts. Preserve the original disjoint cases, exact means, and tie order. The goal here is to reproduce the decision on **every** fixed sample using fewer physical transitions. A Python pilot used the previous command maps with independent random tapes. The following Rust evaluation fits on fresh trajectories and uses separate validation streams.

Use the same eight tasks, 16-visit recurrent teacher, 16 demonstration episodes, 64-step physical horizon, discount 0.97, single free ID, and true model for teaching as the earlier study. Use block 799 as a smoke test. Hold out blocks 801 through 832, then 833 through 864. The first training seed is 100000 times the block. For each fit use 256 new paired starts at offsets 40000 through 40255. Give O the first half and K the second when both proposals are nonempty and distinct. A lone proposal gets all starts. No proposal means no validation and uniform fallback.

## Main Decision

At each index run uniform play U. Record its discounted return and whether the skill could start at any decision. Check the current mask at every such observation, excluding the final observation after the episode or deadline. The candidate plays exactly like U until its first legal start. If that never happens the gain equals zero. This needs the same primitive choices, reset, dynamics, and stopping rule before a start. A different seed or an extra action draw breaks the argument.

Otherwise let [l, h] be inclusive hard limits on a rollout. Use [0, 1] for a single terminal payoff on a lake or at the key, [0, 30] for repeated reward, and [−3000, 0] on either cliff. The sum of 64 discounts is below 29. Cliff rewards have magnitude at most 100, and repeated rewards at most one. These conservative limits include numerical slack on repeated rewards. The gain interval is [l − U, h − U]. A fixed gain of zero has interval [0, 0]. Count every visit, including known zeros.

Apply BoundedReturns to U with fixed gain zero, then each candidate in the original order. At the beginning of each round check the contenders. If only one remains, return it. Otherwise reveal the next uncertain gain of each surviving candidate in order. Pass over constant intervals without calling the simulator. No draws for one scenario affect any other. Record actual candidate steps and the number of calls. Freeze the recommendation before running the full audit.

## Audit and Comparisons

Run Skills::discover_validated with every paired rollout afresh. Compare the observed outcomes and verify every interval including skipped visits. Check each baseline score. On pairs with no legal entry compare the reset, actions, observations, rewards, discounts, termination, and the dynamics RNG after every physical transition. Keep policy draws indexed by physical time. Compare both winners and replay the certificate in reverse order **within** each assigned sample. All choices must agree. Any failure stops the panel.

In addition to full validation and the main procedure, report four alternatives. First skip only exact zeros proved by no entry. Next use the common pair interval [l − h, h − l] and pay both rollouts of each revealed pair. Also test this pair interval with the zero shortcut at revelation. Finally use the baseline return to bound gains without looking at entry. Simulate these charges and the reversed order from complete audit records. Exclude teacher and audit steps from each validation charge. Never reuse an unobserved gain as a label.

Report physical steps, paid evaluations, gain means on the full sample, and actual return J under the frozen controller. Check J with the independent occupancy model. Keep both panels separate as well as reporting sums of work. This is a count of steps on a fixed set of tasks. No timing or population confidence claim follows.
