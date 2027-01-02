# Spend a Fixed Batch of Real Observations

Fix this protocol before generating either panel. Can two searches and an independent sample identify where another real transition is worth more than another simulation? Use the existing [return plan tasks](../return_plan/protocol.md) with ordinary search only. Keep both the descriptive and confirmation panels new. Use the 256 seeds starting at 31841000 and 31842000 on Lake, Cliff, and Contracts. Calibrate trust on the unchanged earlier panel. Do not select a rule per task.

## Freeze All Choices Before Taking New Observations

Collect A, B and C, each with 16 observations per available query. A query means a state and action in a grid, or the reward of a particular contract. Starting a contract is deterministic and has no unknown parameter. Build the same critic from B and priors from A as in the earlier experiment. Keep these fixed throughout. Run ordinary search in A for eight and 128 visits from each decision state. Freeze the two policies. The independent model C plays no role in generating these decisions.

On C, measure each policy's discounted visits and its state contributions to the change in return from A to C. Use 512 decisions with discount 0.9 from reset. Choose among the following allocations of one more batch of 16 observations per query **in total**.

- Equal assigns 16 to each query.
- Exposure uses the sum of the two policies' discounted visits to a state. Split the weight equally between the distinct actions the two policies chose there.
- Error uses the absolute difference between the two policies' state contributions. Split as for Exposure. Shared actions can still matter if the change in policy alters their use or continuation.

Set other weights to zero. Use Equal if all eligible weights are zero. At a query with weight w and n observations including the 48 pilot samples, score the next draw by w² divided by n(n+1). Use the library's MCTS packet allocator to distribute the batch. This minimizes the sum of w²/n for fixed weights. The weights are proxies. Identical models can miss the same rare outcome. Acquiring data in response to pilot noise can also bias the fitted model.

Couple the arms with a separate independent random stream for each query. Equal prefixes must contain the same outcomes. Keep the pilot counts and add the actual new observations before fitting the dynamics. Drop unobserved branches. Run fresh searches at both visit budgets on each model. Include a control using all three pilot streams without new observations. Account separately for the two initial searches and two model comparisons that determine the adaptive allocations. Equal and the control can skip them.

## Measure Control Quality

Measure each frozen policy in the true task after all allocations and searches. Primary comparisons are Error minus Equal and Exposure minus Equal at 128 visits. Report paired means with standard errors across all 256 fits. To consider a broadly useful replacement, require a positive mean exceeding two standard errors on at least two tasks in both panels with no loss exceeding two standard errors on any task. This is a screening criterion. Keep the equal rule if neither candidate meets it.

Report the return change between budgets, its positive and negative parts, and losses larger than 1e-9. Retain all per-fit outcomes, including failures. Compare the actual observation and search costs. The experiment assumes a simulator that can query selected real state-action pairs. It does not measure on-policy data collection.
