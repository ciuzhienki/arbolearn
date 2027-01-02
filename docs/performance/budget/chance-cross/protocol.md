# Does Correcting a Partial Expectation Protect the Longer Search?

## Plan fixed before evaluation

Use all 256 seeds starting at 9400000 and all 256 starting at 9401000 on FrozenLake, slippery CliffWalking, and Contracts. Keep all fits, including ties, identical policies, and large losses. These panels are separate from the [leaf comparison](../leaf-cross/protocol.md) and the [model checks](../paired-guard/protocol.md).

The [earlier replay](../chance.md#hold-the-allocation-fixed) studied first moves with optimal continuation on known cyclic models. Here all decisions can change, and the planner has to learn the outcome law. Use the same task and pilot definitions as the leaf comparison. Fit two streams A and B of 16 observations per estimated row. A supplies the dynamics and B supplies the solved state predictions. Use the pooled AB model with its own solution to obtain the common decision priors. Keep this direction throughout. Chance expectations use A probabilities and the B estimates.

Run fresh 8- and 128-visit adaptive searches in each decision state with progressive widening and zero root noise. Each budget has its own schedule. Do this for the original model and a copy with [centered chance rewards](../chance.md#center-only-the-known-part). Neither search sees the true scores. Terminal and forced decisions are copied. Freeze five complete policies at each budget.

| Policy | Allocation | Decision |
|---|---|---|
| play | Original | Search recommendation |
| q | Original | Largest visited Q |
| fixed | Original | Largest visited Q after centering on these same visits |
| new_q | Centered | Largest visited Q |
| new_play | Centered | Search recommendation |

The three diagnostic comparisons choose the lowest action index within 1e−9 of the maximum. Leave both actual recommendations as returned. All five policies receive the same evaluation on the true task from reset over 512 steps with discount 0.9, the task continuation and zero tail.

## What the fixed replay changes

At a chance afterstate with initial prediction z, outcome i contributes a one-step estimate uᵢ = rᵢ + dᵢ vᵢ. Here vᵢ is the fixed B prediction and z is the expectation of u under A. The centered model adds z − uᵢ to that outcome's reward. This leaves the full model expectation unchanged for any continuation. It can still change the partial expectation seen during search.

The [tree explanation](../../../../src/search/_outcome/_explain.rs) with the search model as reference accumulates the differences uᵢ − z in its chance term. It uses the same discount products, covered probability weights, visit fractions and expansion weights as the tree backup. Subtracting that term from Q therefore replays centered rewards **provided the visited edges, all weights, and all node predictions stay fixed**. This is a counterfactual revaluation of the completed tree. It does not predict which branches would have been visited. Centering cannot repair an outcome absent from A.

Check the explanation residual, differences from the stored predictions, and the remaining chance term on the centered trees to 1e−9. The Contracts chains have no chance nodes. Require the same recommendations, diagnostic choices, visit coverage and recurrent work across the centering intervention there. A difference between budgets is still possible.

## Paired endpoints

For every policy compute J8, J128, gain G = J128 − J8, downside L = max(0, −G), and a loss indicator for L above 1e−9. Use unrounded values in all means. For each endpoint Y, compute within a fit

```text
direct      = Y(fixed) − Y(q)
allocation  = Y(new_q) − Y(fixed)
readout     = [Y(new_play) − Y(new_q)] − [Y(play) − Y(q)]
total       = Y(new_play) − Y(play) = direct + allocation + readout.
```

This order first changes the estimated returns, then reallocates visits. Interactions between the two are included in allocation. This term includes changes in action coverage and all later choices. Readout measures the change in the difference between the actual recommendation and the diagnostic ranking, including tie handling. Decompose the clipped downside itself. A mean gain alone does not determine this quantity.

Report paired means and sample standard errors across 256 fits separately by task and panel for each endpoint and contrast. Retain every fit and report extrema, their seeds, and the range after omitting one fit at a time. Count losses prevented and introduced by the actual recommendations. Use the same descriptive screen for both grids in each panel. The total downside change plus two SE must be negative, and the total gain change plus two SE must be nonnegative. Also require the centered mean J128 to be at least the original mean J128. A worse short policy can otherwise appear to improve budget scaling. Contracts is a negative control outside the screen. Even a pass would need independent evaluation before changing a default.

## Work and reproduction

Charge 3,276,800 evaluation observations and 614,400 pilot observations. Each evaluation fit uses two solves, B and AB. The centered model also takes one pass over the fitted chance slots. Count initial rows, visits, distinct root edges visited and actual recurrent rows separately for the two models. The diagnostic replay and true scoring are extra offline work.

```sh
cargo test --locked -p mcts --example budget pooled::chance_cross -- --test-threads=1
cargo run --locked --release -p mcts --example budget -- --chance-cross > chance-cross.csv
python3 -BS crates/bench/compare/budget/test_chance_cross.py
python3 -BS crates/bench/compare/budget/chance_cross.py chance-cross.csv
```

The [experiment](../../../../crates/bench/compare/budget/chance_cross.rs) emits one header and 3072 rows. Pair the two budgets by task, panel and seed. Read draws and chance slots once per fit. Each score has the corresponding actions in state order, with `x` for terminals. The [analysis](../../../../crates/bench/compare/budget/chance_cross.py) checks the stored results. Add `--write` to regenerate them.
