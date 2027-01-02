# One Fresh Comparison Between Two Averages

## Development Screen

Can observations that arrive after a pair of decisions are fixed choose a better parameter average without extra validation draws or network calls? The [previous screen](../interpolation/README.md) reused training labels and needed seven more policy evaluations. An [independent split](../holdout/README.md) lost training data and often selected an optimistic winner. Test a single paired comparison from the normal training loop before committing to larger experiments.

Use Dispatch and Reserve, three actions observed at each of 30 training starts, and the 336 and 672 update endpoints on one trajectory. Reuse sampled Huber, Adam, and Double Q with target copies every 28 updates. The [change study](../retention/protocol.md) defines S (stable), J (synchronous), and L (local changes). Keep the same response laws and the same change times from updates 169 through 300 inclusive. Use common initialization and transition tickets within a seed. All estimators use only visible samples. Full action coverage is essential for comparing two policies without imputing unseen outcomes.

Use two independent 128-bit roots from [the seed list](../../../../measurements/samples.md) (`seeds.tsv`), locked in [the commitment](commitment.sha256). For each panel, task, and zero-based index derive replay, initialization, common switch, and local switch streams as the first eight SHA-256 bytes of ASCII `challenge/root/panel/task/index/role` in little-endian order. The role strings are `replay`, `initial`, `switch`, and `local`. Use the original indexed generator with the upper 53 bits divided by 2^53. Change times are 169 + floor(132 U) using draw zero from the common stream or draws zero through four from the local stream.

## Development Choices

Use 32 development seeds per task on S and J. Score by exact discounted return under the final environment from each of the 30 equally weighted training starts. For each task and budget select separately on the equally weighted S and J means. Use the first listed candidate within 1e−10 of the best score.

- Single selects one checkpoint from the nine at T/3 + jT/12 for j from 0 through 8. Also report the final checkpoint.
- F selects one fixed parameter average from uniform, EMA at 0.25 or 0.5, and uniform over the last 2, 3, 5, or 7 checkpoints. Report uniform separately.
- B selects a complementary average among the other six. Maximize the mean positive part of B's return minus F's return on paired development fits. This seeks an opportunity to improve. A volatile alternative with a poor mean may still win. Keep its direct performance and the fraction of incorrect switches visible.
- P selects a table using the last 1, 2, 4, 8, or 12 blocks of T/12 observations per action. Estimate rewards and successor frequencies on that window and solve by backward induction. At unseen midpoints linearly interpolate neighboring optimal Q rows. Also report the full table.

Freeze the indices before generating the independent screening fits. No held-out states or L results influence development.

## Online Choice

Maintain the two selected averages of parameters and apply the same weights separately to the training Q predictions on the 30 observed starts. These predictions are already available from the next gradient update before consuming its labels. Freeze proxy actions after checkpoint 8 of 9, at update c = 11T/12. The final checkpoint has no vote on these actions. Normalize the first eight weights to sum to one. For a final window of k, the proxy uses the k − 1 checkpoints already included. For example, the proxy for the last two checkpoints uses only checkpoint eight. An average of nonlinear network predictions can differ from the prediction of averaged parameters even before including the last checkpoint. Accumulate parameters, training predictions, and return differences in f64. Convert scores to f32 for neural action selection and choose the lowest index on exact ties. The 1e−10 tolerance applies to returns.

For each complete training batch from c + 1 through T inclusive, replay both frozen proxy policies on that same batch. For each policy start with zero future value at terminal rows and work backward using each row's sampled reward plus 0.95 times the sampled successor value. Average over all 30 starts. Each batch supplies one paired return difference d for B minus F, accounting for shared actions and successors. The switches all precede these batches. The proxy actions stay fixed for the comparison. Every batch still updates the common learner. The fresh comparison is conditionally unbiased for the frozen proxy policies on these starts in the endpoint regime.

Choose B only when the sample mean of d exceeds its sample standard deviation divided by the square root of T/12, plus 1e−10. Default to F on equality. This is a one standard error heuristic without a confidence guarantee. Use the chosen **parameter** average including the final checkpoint for deployment. This endpoint depends on the comparison batches. The proxy estimate is not an unbiased estimate for that model.

H uses the same two proxy policies and same rule with the preceding T/12 batches, from c − T/12 + 1 through c inclusive. H reuses older observations that influenced both proxies. This control also changes recency. At T = 336 some older batches precede a change. H needs a buffer for the previous block. Its comparison mixes reuse, recency, and exposure to a change. The longer budget also doubles the sample count in the score. X exchanges the choices of disjoint consecutive screening pairs (0 and 1, 2 and 3, and so on) in each task, budget, and regime, leaving their own models in place. X measures how much the link to the current fit helps. All methods use the same observations and deploy a single model or table.

## Decision and Diagnostics

Screen on 32 fresh seeds per task. Report expected return at the 30 training starts and 24 unseen interpolation starts under S, J, and L. The unseen starts lie halfway between adjacent training contexts, and every stage receives the same weight. Count declines beyond 1e−10, losses of at least 0.025 allowing 1e−10 for rounding, and the worst difference. Use equally weighted means over tasks, budgets, and regimes. Keep paired data within each training seed together. Use disjoint adjacent pairs as clusters for the descriptive standard errors, including X. Training states alone cannot identify the best policy ordering inside a gap.

Advance only if all these conditions hold on unseen starts.

- The balanced S and J mean gain over F exceeds 0.0005 overall and is positive for each task.
- The same balanced mean exceeds single, uniform, H, and X.
- The L mean gain over F exceeds −0.001.
- No screening fit loses at least 0.025 to F in any regime or budget.

Report the empirical planner and the oracle headroom from knowing the better of the two final models. Separate three possible changes of order. Compare average Q to the same prefix's average parameters, then compare prefix to final average parameters, then transfer the final decision from training starts to interpolation starts. An offline diagnostic may score all candidates. No diagnostic predictions enter the deployed selector. Report selection rates and costs, including the extra policy backups, table fitting, and development work. Abort on invalid arithmetic, missing records, or failed independent checks.

This small development screen only allocates research effort. It has no inferential tests or confidence claims. Passing requires a separate protocol and new panels. Failure stops here. Neither outcome establishes safety or changes library defaults.
