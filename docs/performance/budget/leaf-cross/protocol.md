# Does Sharing a Fit Between Search Dynamics and Predictions Amplify Budget Losses?

## Preregistration

Use seeds **9300000 through 9300255** for the first panel and **9301000 through 9301255** for the second. Keep every fit on FrozenLake, slippery CliffWalking, and the forced continuation in Contracts. Reuse the [finite tasks](../../../../examples/budget/tasks.rs) and the existing temperature calibration for each task on seeds 510000 through 510063. Use no verifier on evaluation fits.

The [coupling experiment](../../returns/coupling.md) holds the policy fixed. Here MCTS changes the visited states, its action mixture, and ultimately the executed policy. The [prior intervention](../prior-cross-protocol.md) kept a single critic. This experiment keeps the prior fixed and changes the critic twice, first on **exactly the same visits** and then by rerunning search.

The primary hypothesis is that switching from a shared to a separate critic fit reduces the downside of a larger budget on both grids when the policy chooses the visited action with the highest Q. The screen requires the paired mean difference in downside plus two standard errors to be negative and the paired mean difference in signed gain plus two standard errors to be nonnegative in **each** grid and panel. This descriptive screen does not control the probability of a false positive across comparisons. Passing it alone would not justify changing the default. Report actual recommendations separately even if they disagree with this diagnostic.

## Cross Prediction Sources Without Changing the Prior

Draw streams A and B of 16 observations each per legal grid state and action or per contract. Solve A, B, and the pooled model AB to a Bellman residual of at most 1e-12 with discount 0.9. Use standardized one-step scores from AB with its own solved values and the calibrated temperature to build a single set of priors shared by all searches on the fit. This prior uses both streams. Only the dynamics and critic sources are crossed.

Run the experiment first with the dynamics from A and then with those from B. Denote the critic solved on these dynamics by **s** and the critic solved on the other stream by **x**. For each allocation critic, run fresh searches at 8 and 128 visits in every state with more than one action. Retain the original action order, progressive widening, adaptive schedule, and zero root noise. Copy forced actions. No information from the true policy evaluation enters any search or action selection.

Freeze five complete policies for each allocation and budget.

* **play** uses the actual search recommendation.
* **s** and **x** maximize the Q obtained by replaying the indicated predictions on that completed tree. Retain every root action with at least one visit. Keep all visits, incoming rewards, discounts, and covered chance weights fixed. Read both decision and chance afterstate predictions from the new critic **under the same dynamics**. This includes the prediction used at first expansion of an internal node.
* `one_s` and `one_x` maximize each corresponding one-step expected return over those same visited actions, with no later simulated choices. These controls can respond to changes in root coverage.

For the four diagnostic policies choose the smallest original index among actions within 1e-9 of the maximum. This prevents rounding alone from breaking ties in repeated payments. Leave the actual recommendation untouched. Check that replaying the allocation critic reconstructs the original Q and that both explanations reconcile at every visited edge to within 1e-9.

Contracts supplies the negative control for a depth effect with matching dynamics. With n visits to an arm and one-step references `U_s` and `U_x`, the [forced-chain equation](../calibration.md#how-depth-repeats-a-model-error) predicts

```text
Q_s(n) = U_s
Q_x(n) = U_s + (U_x − U_s) (1 − 0.9^n) / (0.1 n).
```

Check both to 1e-9 at every visited arm of both allocations. Require identical `s` and `one_s` policies. Coverage and the deployed readout can still vary across budgets. On the grids even a critic optimal for the fitted model need not reproduce its one-step Q after deeper search.

## Endpoints and Attribution

Freeze all policies before scoring on the true model. J is the expected discounted return from reset over 512 transitions with task discounts, learner discount 0.9, and a zero tail. Report J8, J128, signed gain G = J128 − J8, and downside **L = max(0, J8 − J128)**. Compute these endpoints separately in each dynamics direction before averaging the two within a fit. Use all 256 fits as paired observations per task and panel. Report means and sample standard errors, loss frequencies above 1e-9, and worst losses with seeds. Retain smaller differences in the means.

For each endpoint the first letter identifies the allocation critic and the second identifies the critic used to replay the tree. For example, `sx` allocates visits with `s` and reads predictions from `x`. Split the crossed-minus-shared change by averaging the two possible orders of intervention.

```text
direct prediction change R = ((sx − ss) + (xx − xs)) / 2
reallocation change      A = ((xs − ss) + (xx − sx)) / 2
total                       = xx − ss = R + A
```

Repeat for the one-step controls. Their allocation term can only come from changing root support. Differences from the full replay include deeper choices, repeated predictions, and partial chance coverage. They do not isolate depth alone. Compare the actual play contrast against the total to expose sensitivity to the final recommendation rule. A downside attribution acts on the nonlinear endpoint, so it can differ from the attribution of signed gain.

## Cost and Reproduction

Charge 3,276,800 fit observations across the two panels, plus 614,400 observations for the separate three-stream pilot. The 1,536 evaluation fits each require three solves and eight full policy searches. In total there are 200,704 initial model rows and 13,647,872 root visits. Record actual recurrent rows. Count the two reference traversals per tree, four diagnostic decisions per root, and offline policy scoring separately. They submit no recurrent model queries. Identical complete policies within one fit may share their offline score.

```sh
cargo test --locked -p mcts --example budget pooled::leaf_cross -- --test-threads=1
cargo run --locked --release -p mcts --example budget -- --leaf-cross > leaf-cross-cases.csv
```

The [private experiment](../../../../crates/bench/compare/budget/leaf_cross.rs) emits one header and 12,288 rows. Match on `panel,task,seed,model,alloc,budget`. Read `trust,draws_a,draws_b` once per fit and `roots,rows` once per actual full-policy search. The field `visited` counts distinct root actions with at least one visit, summed over decision states. The fields `identity_error,chain_error` give maximum reconstruction and forced-chain errors, with zero chain error recorded on grids. Each policy contributes `_j` and `_moves` in the order `play`, `s`, `x`, `one_s`, and `one_x`. Digits give actions in state order and `x` denotes a terminal.
