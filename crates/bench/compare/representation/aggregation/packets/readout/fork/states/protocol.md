# State Comparisons on the Existing Forks

This is a post hoc analysis. Both panels and their aggregate returns have already been examined, including the largest Pendulum loss. Keep every view, width, and task in the archive. Fix the following comparisons before computing the state tables. Use no significance screen or tuning split.

## Within a Fitted Model

Use all starts with a fork. A state favors an action only when that action gives strictly higher real return with **both** frozen continuations. Retain ties and inconsistent directions as undecided. Compare starts only within a panel, task, training block, observation view, packet width, cluster, ordered action pair, and fork step. Matching the step keeps the remaining horizon fixed.

Count groups containing at least two decided starts and groups with opposite preferences. Require distinct physical observations across opposite preferences. For each group take the smaller count of preferences for either action. Their sum lower bounds the number of decided starts a policy must miss when restricted to the same two actions and one choice per group. Also compare decided preferences with the sign of the difference between the two converged model gaps. Keep ties in the model separate. Report both panels and all views, pooling the two widths only after grouping.

## Across Fitted Models

Use only forks at reset. Position and History then expose the same positions because displacement starts at zero. Full serves as an additional comparison. Predict the preferred physical action on decided Holdout starts by copying the preference of the nearest decided Confirmation start with the same task, view, width, and unordered pair of actions. Cluster indices and which build proposed which action may change across fits. Exclude no other donors. Report coverage, including test cases without any eligible donor.

Compare squared Euclidean distances on position alone and on position plus velocity. Scale each coordinate by its population standard deviation among eligible donors. Ignore constant coordinates. Break exact ties by the first donor in archive order. Use no Holdout data to fit scales or choose neighbors. Report paired gains and losses in accuracy, preserving training blocks as units of replication. Do not try multiple neighborhood sizes, weights, or filters.

These checks can establish inconsistent action rankings inside a cluster and describe transfer of a prediction rule. They cannot measure the effect of swapping only a hidden coordinate or recover the estimation error of a fitted transition table.
