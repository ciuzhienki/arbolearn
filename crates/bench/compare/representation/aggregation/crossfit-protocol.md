# Episode Splits for Policy Decisions

Freeze this experiment before fitting any new blocks. Reuse the tasks, views, 32 clusters, 4,096 uniform training transitions, 32 paired test starts, and eight independent blocks per task from the [budget study](budget-protocol.md). Set s = 34,000,000 + 10,000t + 100b for task t and block b. Use s for training, s + 2 for clustering, s + 3 for the test starts, and s + 10 + cluster index for search. Fit `Standardizer` and `KMeans` on the current training observations only. Both folds share the map for each view. Use `grouped_folds` with two folds and the episode as the key. Count a final partial prefix as one group. No episode crosses folds.

## Decision Rule

Treat each fold in turn as the source of the action tables. Fit the empirical model with observed actions only. Use the existing direct decision and the unmodified 256-visit MCTS recommendation with the same three initial sweeps, discount, and seeds as before. The opposite fold supplies a second model. Keep both action tables fixed during validation.

Compute the expected improvement of search over direct decisions under each model. Use the task limit, unit discount, and the same empirical initial distribution from all training episode starts. Choose search only when both improvements are strictly positive. If either action table needs a pair missing from the opposite fold, use direct decisions. Count missing pairs even if apparently unreachable. If a source cluster has no outgoing observations, record an unavailable proposal and use direct decisions from the pooled training model for both arms. Never fill missing outcomes with guessed rewards.

Commit before scoring test starts. The guarded table uses no additional search visits. Each fit direction pays for its own direct decisions and 256 visits per cluster. Evaluate the two directions separately on identical starts. Report both, then average the directions within each training block before computing means and standard errors across blocks. Do not treat directions as independent or combine policies at deployment.

The primary contrast compares guarded and direct real returns. Also report raw search, the rule using the source sign alone, vetoes for missing support or disagreement, and cases where both models predict gains but real return falls. Retain all task and view combinations. Model agreement is a stability check and gives no guarantee.

## Motion Diagnostic

After fixing the rule, predict the next cluster or a separate terminal class from the current cluster and action. Compare the source frequencies with frequencies that additionally condition on the sign of the current angular velocity, grouping zero with positive. Read this coordinate from the public observation for every view, even if the controller sees only positions. The diagnostic never changes any decision. If that sign has no training example, retain the coarse prediction. Exclude and count validation rows without a source cluster and action.

Use the Brier score, the sum of squared errors against the one-hot successor. Report the reduction in that score on the source and opposite fold. Also report the squared distance between the folds' coarse successor distributions, averaged over supported validation rows. Positive held-out gain indicates information the partition omitted. Model disagreement also reflects different trajectories and hidden state mixtures. Neither measure isolates finite sample noise or proves why a controller failed.
