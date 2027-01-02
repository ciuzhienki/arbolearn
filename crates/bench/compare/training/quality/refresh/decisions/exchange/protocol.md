# Does a Copy Clock Need Its Own Observations?

The [original comparison](../README.md) mixed the timing and number of target copies. Reversing the observed intervals also reversed any trend in the training schedule. Here two independent learners exchange clocks. Within a block, the matched and exchanged conditions share exactly the same two schedules. Every update has the same distribution of target ages across the two conditions. The exchanged schedule retains trends over training but cannot respond to that learner's own actions.

## Frozen Procedure

Use two panels of 64 blocks each. Sample eight distinct multiples of 10,000 in [10¹², 9 × 10¹²). Each panel uses four bases for the first learner's replay and initialization and the second learner's replay and initialization. Add the same offsets 1 through 64 to all four bases. Use the same blocks across tasks. Freeze the code, hypotheses, and local seed commitment before collection. Keep seed bases apart from results and inspect only status, timing, and digests until both panels finish. Development uses replay 3577001 and initialization 3687001, with both incremented by one for the partner.

For each task and block, use sampled Double DQN with unit Huber loss. As in the original study, use complete shuffled sweeps, hidden width 127, learning rate 0.004, and discount 0.95. For each learner, hold replay, initialization, and action order fixed across four fits.

- `stable` probes all live states before training and after each seven updates. A switch of greedy action or a top-two gap at most half the previous gap marks a state unstable. A singleton is stable. Copy at age 14 or 21 if at most one third of live states are unstable. Always copy at 28.
- `swap` uses the entire sequence of copy times from the other learner's stable fit, on its own data and initialization. It is an offline control and needs a partner fit.
- `14` and `28` copy at constant periods. All four fits use 1,344 updates and 193 reads each. Use the old target on the copying step. Give no fit access to the scores of any validation policy.

Record legal values and mean Huber loss over the last 112 updates at steps 448 through 1,344, spaced by 112. Fixed clocks have age zero just after each of those updates. A copy at the readout cannot change that step's online weights. Readouts share each training trajectory. There are 3,072 fits and 27,648 checkpoint policies in total.

## Inference

For the primary analysis average the nine actual policy returns for each fit. Policies use first-maximum action ties in saved legal order. Compute expected discounted 256-step return under the true task law from a uniformly sampled live state. Compare stable minus swap, stable minus 14, and stable minus 28 separately for the three tasks. These nine comparisons use two-sided normal intervals with a Bonferroni adjustment at family error 5%. Require a positive lower bound and a positive mean on each panel to claim improvement.

First average paired differences over both learners in the same block. Estimate standard errors across the 128 independent blocks. Count wins, ties, and losses using absolute tolerance 1e-10. Report blocks and individuals separately. A block contributes one observation even if the two schedules coincide. Do not pool task scales. Secondary readouts use either the final checkpoint or the action that maximizes average Q. Report regret, rank agreement, margin error, and reset return as diagnostics. A separate holdout task or external blinding service is outside this study.
