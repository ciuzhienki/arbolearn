# Does the Representation of Repeated Outcomes Change Search?

## Preregistration

Two slips can have exactly the same observable result. A finite search can still give them different child nodes, visit counts, and predictions. The [support study](support.md#what-counts-as-a-new-outcome) preserved the original slots in order. Its second step, from S to A+B, included changes to both event probabilities and the representation of repeated events. This experiment isolates changes in representation **at a fixed probability law**.

Freeze two new panels at **9010000 through 9010255** and **9011000 through 9011255**, inclusive, on FrozenLake, the slippery cliff, and Contracts. Retain all 256 fits per task and panel. Use the same two streams, 16 observations per estimated row and stream, and pilot seeds 510000 through 510063. Fit the critic on B. Set all priors with A and that critic once per fit. Use no verifier or real validation episodes.

Separately replay the twelve [historical fits](../../../crates/bench/measurements/index.md#budget-support) with more added slots under A+B than S. Select them by this condition alone before the new runs. Keep them out of all primary statistics. The five lake seeds are 8980027, 8980087, 8980109, 8980241, and 8981150. The seven cliff seeds are 8980087, 8981100, 8981126, 8981181, 8981192, 8981230, and 8981250. Verify the original S and A+B scores, observations, and search work against the archive.

## Preserve the Observed Law

Use S and AB (A+B) from the support study. S restores newly observed events while retaining A's relative probabilities on previously observed events. AB pools all the counts. Within one state and action on either grid, define an event by its successor, reward, and task discount. These fields must all match exactly. Each decision has the same set of observable events under S and AB. The two models can assign different probabilities to those events.

| Form | Representation of Each Event |
|---|---|
| N | Retain the model's original positive slots, in order, with their original probabilities |
| U | Divide the event probability equally over its own positive slots, retaining their order |
| E | Divide the same probability equally over the positive slots of AB for this event, in AB order |
| M | Give that probability to one slot per event, in order of first appearance |

The event order must agree under all four forms. A group has at most two slots on these grids. All probabilities are multiples of 1/1,024, including after an equal split. Check both conditions. Verify identical event labels, total probability per event, legal moves, and reset state for every transformed model. Report the maximum absolute difference from the native one-step Bellman backup under the fixed critic. The event check establishes equality of the exact laws for **any** continuation. Floating-point evaluation order and the shape of a finite tree can still differ.

The [general expected-return merge](../../../crates/mdp/src/coalesce.rs) can combine outcomes with different payoffs or different terminal identities. Here the cliff penalty and a harmless return to the same state must remain distinct. Keep each sample and its original index through fitting. Transform the model supplied to search only.

Contracts uses the original fitted mean payment per contract in every form. Each row has one deterministic successor. The means can differ between S and AB. The four representations of **each** model must agree on actions and work at both budgets. This is the negative control.

## Score and Attribute Changes

For both models and each representation, repeat the [original two independent searches](../../../examples/budget/pooled.rs) at eight and 128 visits for each decision. Copy forced actions. Freeze all sixteen policies before scoring on the true task. Let J8 and J128 denote their expected returns from reset over 512 transitions at learner discount 0.9 with task discounts and a zero tail. Let L = max(0, J8 − J128) be the downside of increasing the budget.

The primary diagnostic is whether merging exactly equivalent outcomes changes the effect of the second step from S to AB. For each form X, calculate the loss reduction R(X) and the change in absolute score G(X, b) at each budget b.

```text
R(X) = L(S, X) − L(AB, X)
G(X, b) = Jb(AB, X) − Jb(S, X)
R(N) − R(M) = [R(N) − R(U)] + [R(U) − R(E)] + [R(E) − R(M)]
```

Use the same telescoping identity for both G values. The first term changes only how a fixed number of identical outcomes share probability. The second activates missing duplicate slots only under S. The third merges the evenly divided outcomes. It can remove a chance node entirely if a row contains only one event. These effects depend on the order of the changes. E and M put both grid models on common slot layouts.

Report paired means and standard errors of these quantities across fits within each task and panel. Also report absolute J8, J128, mean L, and how often a budget loss occurs for every cell. For each model compare N with U, U with E, E with M, and N with M at both budgets. Count changed actions, fits with a changed action, and gains and losses from reset. Include a worst loss with its seed. Retain all ties, unreachable decisions, and unsuccessful interventions. Use 1e-9 only for numerical checks and event labels. This is a descriptive test of sensitivity. Equal scores on these tasks do not establish invariance elsewhere.

## Controls and Costs

Require U and E to agree on AB. Under S they must agree if AB adds no duplicate slot. Require N and U to agree when the original split is already equal. Without a repeated event under E all four forms must agree. These checks compare actions and inference counts, including the costs of unreachable decisions. Reject a failure, a non-finite value, or a one-step discrepancy above 1e-9. Verify that an unchanged policy has an unchanged score.

Charge A and B once per fit for **3,276,800 observations** in the new panels and **40,192** in the historical replay. Count all sixteen searches separately even for identical control arms. Each policy uses 25,088 initial rows in the new panels and 314 in the historical replay. Report actual recurrent rows. Model conversion, calibration, and offline scoring have separate costs.

## Reproduce

```sh
cargo test --locked -p mcts --example budget pooled::slots -- --test-threads=1
cargo run --locked --release -p mcts --example budget -- --slot-cross > slot-cross-cases.csv
```

The [private experiment](../../../crates/bench/compare/budget/slots.rs) writes a header and two rows per fit. Match on `panel,task,seed`. The two values of `law` are `S` and `AB`. Read `draws_a,draws_b,added_groups` once per fit and `roots` once per policy. The columns `duplicates,unequal,extra,collapsed` count redundant native slots, native splits with unequal probabilities, additional slots in E over U, and chance rows that become deterministic from E to M. The field `bellman_error` compares all forms with N. For every form and budget the columns `rows`, `j`, and `moves` give recurrent rows, return, and the policy in state order. Digits encode actions. The letter `x` marks a terminal.
