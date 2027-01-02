# Test Return Plans in Model Search

## Freeze the Comparison

Test Lake, Cliff, and Contracts from the [pooling study](../../../../../docs/performance/budget/pooled.md). Freeze these choices before collecting either panel. Run 256 fits from 31,834,000 and 256 from 31,835,000. Use the first for description and the second for confirmation without changing the method. Smoke seeds 6,072 and 6,073 are separate. Each fit is a paired unit. Keep failures, unchanged policies, rare losses, and unavailable outcomes. Avoid pooling tasks or treating correlated paths, states, or budgets as independent fits.

Use the existing prior calibration on 510,000 through 510,063. Each new fit draws three disjoint sets of observations, each costing 16 draws per legal state and action in the grids, or per contract rate. A supplies the fitted dynamics. Solving B supplies the critic. A and the critic set the fixed priors. C supplies independent calibration labels. Hold priors and critic fixed even when changing dynamics. Use both A+B, the existing reuse control, and A+C, a comparison that spends the third stream on dynamics and keeps B separate.

## Fit from Simulated Paths

Freeze two continuation policies. U is uniform over legal actions. S is the ordinary 128-visit root recommendation in every state under A. Charge its separate search to every method using S. Sample four paths from A at every legal state and action. Force that same action for the first draw, then follow the selected policy. Pair simulator seeds across U and S by start and replica. Collect four more paths per start with a disjoint seed domain for scoring. Contracts must give identical results under U and S because all subsequent moves are forced.

End at termination or 128 decisions. Keep the critic on a live cut. This limit covers every reachable depth of the longest search. Fit a single ReturnFit across starts to the state-action values under the chosen continuation policy on C. Compute each label by dynamic programming over 512 decisions with discount 0.9, including the forced first action. Choose one constant lambda from 0, 0.25, 0.5, 0.75, and 1 by minimum squared error on the same paths and labels. Break ties toward the smaller lambda. A separate diagnostic fits S using true model labels and the same training paths. Exclude that privileged method from deployment comparisons.

## Evaluate Policies and Mismatch

Run fresh searches with eight and 128 visits using the same adaptive schedule, zero root noise, progressive widening, and explicit chance nodes. Use the planner's played action throughout. Apply each return plan on arriving at a decision, keeping chance outcomes inside the same step. Use LambdaModel for the constants. Neither method truncates the tree. Changing backups can change allocation and the number of recurrent rows. Count each arm's actual work, the extra baseline search for S, the labels, and simulator steps separately.

Evaluate every frozen policy on the true environment from its start over 512 steps. Report J at both budgets and loss max(0, J8 − J128). Check whether any apparent reduction in loss accompanies a drop in short-budget quality. Report the largest failures and separate the paired changes from baseline, from the matching constant, and from alternate behavior. For a general control recommendation require a positive mean gain minus two paired standard errors at 128 visits over ordinary search and the matching constant, with no mean loss in J8 or increase in mean budget loss, in both grid tasks and both panels. Also compare with spending the extra observations on A+C.

Measure held-out squared error R under U and S against true state-action values for each policy. The mismatch hypothesis requires positive crossed gaps R_S(plan_U) − R_S(plan_S) and R_U(plan_S) − R_U(plan_U), then a positive J128(plan_S) − J128(plan_U). Require mean minus two paired standard errors above zero on each grid and panel. Inspect ordinary search's internal decisions to check whether S reflects the actual traffic. The screens are descriptive and give no simultaneous or universal guarantee.
