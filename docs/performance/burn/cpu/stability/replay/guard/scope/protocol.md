# Fixed experiment on expanding an accepted one-step policy

The previous replay panel and its oracle diagnostics are discovery data. They do not enter the new seed test. Lock this plan before running any enlarged decisions on the new seeds. Reproduce the original 32-seed panel for regression controls separately. The original optimizer, input generator, replay order, legal order, horizon, task and seed grouping remain fixed.

## Design

For i from 0 through 31 use training seed 7502100+i. Use the same ID and 8502100+i as model seeds and 9502100+i as a disjoint second replay seed. Use Lake, Inventory and Cliff at 35, 128 and 512 updates, with N equal to 595, 2176 and 8704 observations respectively. Each fit supplies one frozen network. The experiment uses no additional training data for any decision.

Direct D is the greedy network. Search S maximizes one empirical backup of that network over the legal actions on the training replay. In each evaluation model M separately, take one step with the baseline D as the remaining 255-decision policy. The committed policy C chooses between D and S, admitting S if its estimated return is no lower. Use the actual root policy guard. The evaluation models are the N-transition training replay and the pooled 2N-transition replay. A separate diagnostic uses the true model after the empirical policies are sealed. Each model has its own C. Never compare a stale arm using one C with a refreshed arm using another.

* Frozen maximizes one step over every legal action using the 255-step D continuation. Refreshed repeats that maximization under C instead. Both keep C on an exact tie for first. The legal-order versions use the first maximum throughout.
* Veto compares the frozen candidate and C using the C continuation, with the same policy guard as in the first expansion. This isolates validation of an already selected recommendation from choosing an action again.
* Checked evaluates the entire refreshed stationary policy and C in M for all 256 decisions. Use the refreshed policy only if every state's value is at least C's value. Otherwise keep C everywhere. This is a finite-model check, with no confidence claim about uncertain dynamics or floating-point equality.
* Report model-wide losses relative to C separately from uniform and reset losses under the true task. Retain every case. Do not choose settings from the new results. First-order ties, baseline reuse and the true-model diagnostic are distinct factors.

Use exact tabular policy evaluation and one-step root selection. The frozen continuation uses one 255-transition evaluation already needed for C. The refreshed continuation costs one additional 255-transition evaluation. Veto uses the same additional baseline evaluation. Checked adds two 256-transition policy evaluations. Report these differences in cost. This compares equal transition budgets. No latency claim.

## Analysis

Primary contrast is Refreshed versus Frozen with identical tie handling. The two empirical models and two scoring endpoints give four primary tests. For each replay seed sum the signs of the differences across three tasks, three checkpoints and two initializations, using a 1e-9 tie tolerance only in reporting. Count one vote per seed from the sum. Use the exact one-sided sign probability on nonzero votes, or one for all ties. Apply Holm across these four hypotheses at 0.05. Never add raw returns across task scales. All other comparisons, including model-based decision losses, transfer to true dynamics and old seeds, are descriptive. Report both seed and case counts and task and checkpoint means with one standard error after averaging the two initializations per seed. List adverse cases with the replay and model IDs.

In an exact discounted infinite-horizon MDP, greedy improvement against the current policy gives the usual monotone comparison to that policy. Using D gives no such comparison with C. At a fixed finite horizon, reusing the same one-step rule at every step can fail even with exact values. Check both counterexamples in tests. A time-indexed guard or full-policy test can protect finite-model returns. An empirical model can favor the wrong action, particularly with reused observations and limited coverage. Treat the exact model as a diagnostic only.
