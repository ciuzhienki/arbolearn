# Clustering Predicted Changes

Freeze this comparison before fitting the new blocks. Keep the two tasks, three views, time limits, and episode boundaries of the [first experiment](protocol.md). For each of eight blocks per task use s = 35,000,000 + 10,000t + 100b. Use s for 4,096 uniform training transitions, s + 1 for 1,024 independent uniform diagnostic transitions, s + 2 for clustering, s + 3 for the same 32 fresh evaluation starts, and s + 10 + cluster index for planning. Neither evaluation stream selects a model.

## Two Partitions

Fit one `Standardizer` on the current visible training features for each block and view. Its four outputs z include zero padding for unused coordinates. The raw partition clusters z. For the second partition, fit one `Linear<5, 4>` per action. Predict the change z(next) − z(current) from z(current) and a constant one. Use the final observation on terminal and truncated steps. Never subtract across a reset. Use only the chosen action and the two visible observations. Minimize the sum of squared errors plus the sum of squared coefficients, including the constant. Keep this penalty fixed.

Concatenate the predictions for every possible action in index order. Cluster these 8 or 12 coordinates directly, without adding z or changing their scales. Both representations use 32 centers. Only after fitting the partition use rewards and boundaries to build the empirical model from those same 4,096 transitions. Restrict policies to observed actions. Record coverage of cluster and action pairs and minimum counts including zeros. Report any fit failure without replacing its seed.

## Comparisons

Use the same direct decision and MCTS with 256 visits per cluster as in the [budget experiment](budget-protocol.md). Freeze each table before deployment. The primary comparison subtracts raw real return from predictive real return separately for each task, view, and decision method. Also compare MCTS with direct decisions within each partition. Record model optimism as expected return under the fitted model minus real return, using the same reset clusters, unit discount, and task limit. Retain adverse blocks and count wins and losses on paired starts. Average within each block before computing means and standard errors across eight blocks.

For each observed action compare the linear prediction against its mean change on the training sample. Score the sum of squared errors across coordinates per transition. Report mean loss reduction on training and diagnostic data and their difference, training minus diagnostic. This measures optimism in prediction separately from optimism in return. Count fits, weights, representation evaluations, and recurrent model requests. Do no tuning or additional search.
