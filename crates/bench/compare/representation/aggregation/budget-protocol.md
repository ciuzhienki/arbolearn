# Search Budget and Model Error

Freeze this follow-up before opening any new starts. Keep both tasks and all three views from the [first protocol](protocol.md). Fix 32 centers. Repeat the eight-block design with base seed 33,000,000 in place of 32,000,000. Keep the block and task offsets, training, scaling, diagnostic observations, model discount, warm start, and 32 paired evaluation starts per block. No tuning, selection, or test-time learning.

Compute six action tables per fit. Compare the direct decision, sequential halving with 32 and 256 visits per cluster, and the converged model policy. Use the same per-cluster seeds for both independent searches. For each tree also deploy the action with maximum backed-up Q across all eligible root actions, breaking ties by lower action index. This changes only the final choice and adds no model calls. Measure the fraction of root visits on model-optimal actions and the mean model action gap weighted by visit counts. Weight roots by their frequencies on the fixed diagnostic observations.

For every policy record the mean model action gap both on the diagnostic observations and on its own real decisions, weighting each step equally. Report total variation between these two cluster distributions. Use a model action value from the converged continuation as in the first study. Treat gaps at most 10⁻⁶ as ties for optimal visit share. Use the raw gaps for means.

Evaluate each frozen policy from the clusters of the actual test resets. Compute three returns.

- A is the expected model return with discount 0.97 for 1,024 steps. The omitted tail has absolute value below 10⁻⁹ for these bounded rewards.
- B is the expected model return with unit discount over the task limit.
- C is the real undiscounted return over that same limit.

The primary contrast changes 32 visits to 256. Use the same decomposition for direct to 32 and for both changes of final choice. The real change equals the change in A plus the change in B − A and the change in C − B. For a real loss record whether discounted model performance fell, whether the model still predicts a gain under the task horizon, and whether the fixed diagnostic gap narrowed. Classify differences within ±10⁻⁶ as ties and retain raw values. Report paired means and standard errors across blocks separately for each task and view. Keep all adverse groups. Observed discrepancies include finite samples and policy-dependent state occupancy. A higher budget can change both depth and allocation. Only the final choice intervention holds the tree fixed.
