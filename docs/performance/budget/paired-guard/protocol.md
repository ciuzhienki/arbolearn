# Does a Policy Improvement Survive Changes to the Transition Model?

## Scope Fixed Before Running the Guards

This is a **retrospective comparison**. The [prediction replay](../leaf-cross/README.md) already exposed losses on these fits. Its largest losses came from a diagnostic Q readout. Use only the actual recommendations to compare deployable policies. Do not tune a margin, change the fitted models, or select a subset of fits. Any positive finding requires a fresh experiment.

Keep both complete panels 9300 and 9301 on FrozenLake, slippery CliffWalking, and Contracts. In each panel use all 256 seeds from `1000 * panel` through `1000 * panel + 255`. Each of the original streams A and B supplies 16 observations per estimated row. Pool raw counts into AB. Share the original pilot calibration and AB prior from the [earlier protocol](../leaf-cross/protocol.md). No new simulator draws, verifier samples, or oracle labels enter selection.

The [pooling comparison](../pooled.md) and [prior comparison](../prior-cross-protocol.md) kept the B critic even after pooling observations. Here **one** takes the policy greedy in the solved AB continuation, with ties broken by lowest action index. This is a full model solve followed by a one-step decision. Charge the solve. A further pair of searches uses AB throughout, including its own critic.

## Reuse the Original Short and Long Recommendations

Validate the historical file against its archived checksums before extracting the input. Pass only `task,seed,source,rows8,rows128,short,long`. The source is the model used during search. A uses the critic from B and B uses the critic from A. Both come from the original `x` allocations. Reconstruct the models from the same seeds. Add source AB by running two fresh searches with the original schedules of 8 and 128 visits in every decision state. Copy forced actions and terminals.

For each source let S be the complete short policy and L the long one. Freeze three more policies by comparing only the two proposed actions at states where they differ. At every other state retain S. A switch requires an advantage greater than 1e−9, the numerical tolerance for all three checks. Evaluate all value iterations at discount 0.9 to Bellman residual at most 1e−12 with at most 1024 updates. Use the task discount on each transition and zero continuation after termination.

* **pooled** tests the advantage of the long action under AB, following S thereafter on AB.
* **pair** requires positive advantages separately under A and B, each time following S in that same model.
* **robust** tests against a model family in which each state and action can independently mix its A and B rows. This family includes AB. It need not contain the true model. This check applies even when search itself used AB.

The AB greedy policy is a separate comparator. Using it as the incumbent would make strict improvement on AB impossible at the exact optimum.

## Account for a Common Continuation

For the incumbent S, construct two auxiliary Markov decision processes. At each live state, choose between the A and B outcome rows for the **same** action S would take. Maximize rewards in one process and their negatives in the other. This gives upper and lower bounds u and l for the continuation of S under every model in the family. Enlarge both bounds by the contraction error `residual / (1 − gamma)` at live states. A terminal has value zero.

Fix a pair of rows i and j for the L and S actions. Let r be the expected immediate reward. Let p(y) sum probability times task and learner discount over all branches reaching live state y. With c = pᵢ − pⱼ the lower bound is

```text
rᵢ − rⱼ + Σ_y c(y) × [ l(y) if c(y) ≥ 0 else u(y) ].
```

The two actions share a continuation. Identical successor weights cancel, even if the continuation itself is highly uncertain. Check all four row pairs. For any fixed continuation within the bounds, linearity extends the comparison to mixtures. Taking the minimum over the interval box can reject sound changes when different state values depend on each other.

In exact arithmetic every accepted change has positive advantage for the incumbent continuation under each represented stationary model. Repeating the policy improvement inequality with nonnegative discounts gives a value at least as high as S at every state on those models. This guarantee covers only the family of fitted rows. Both samples can miss an outcome, so the check provides no statistical guarantee of safety on the true task.

Replay 512-step returns at **every state** for pooled on AB, pair on A and B, and robust on A, B, and AB. For these tasks absolute rewards are at most 100. The omitted tail of a policy difference is at most `200 × 0.9^512 / 0.1`. Reject discrepancies above 1e−9 or any robust switch rejected by pooled or pair.

## Outcomes and Cost

Freeze policies before evaluating the true task. J is the expected discounted return from reset through 512 transitions with a zero tail. Compute each policy's downside `max(0, Jshort − J)` and the retained part of the long policy's gain `min(max(0, J − Jshort), max(0, Jlong − Jshort))`. Report J, downside, loss frequency above 1e−9, the most severe losses with their seeds, retained gains, changed actions, and computation. Keep the unrounded values for means. Pair A and B directions by averaging within a fit **after** computing each outcome. Analyze AB separately. Use 256 paired fits per task and panel, reporting sample standard errors.

The primary comparison uses the historical A and B recommendations. Advance robust to fresh evaluation only if all of the following hold on each task in both panels.

1. Downside relative to long has a negative mean difference after adding two paired standard errors.
2. Mean J is at least as high as long, and its improvement over short remains positive after subtracting two paired standard errors.
3. Mean J exceeds that of each cheaper policy, including the AB one-step and AB search alternatives whenever cheaper.

These are descriptive screens. They penalize both rejecting every change and buying a tiny apparent gain with a dominated policy. Report the separate AB stratum even when the primary screen fails.

Count all 3,276,800 original observations once and the separate pilot's 614,400 draws once. Source AB adds 50,176 initial rows and 3,411,968 visits. Count actual recurrent rows. For each fitted table record both action rows and positive outcome slots including duplicates. Charge every value iteration its update sweeps plus the final residual sweep. Count the following work at deployment even when tables or historical policy records are reused during analysis.

* One pays for the AB solve. Search also pays for one AB prior scan and, for sources A or B, solving the other critic.
* Each search pays one initial row per decision state plus actual recurrent rows. Each filter needs both searches. Identical S and L skip further checks.
* Pooled evaluates one policy and reads two action rows per disagreement. Pair performs two such evaluations and reads four rows per disagreement. Robust solves both auxiliary models with two actions per live state. It then reads 16 rows per disagreement across four row pairs. Each pair uses two rows to compute the continuation coefficients and two to evaluate the signed difference.

Use total positive outcome slots plus initial and recurrent rows as the cost proxy. Model construction, comparisons, allocations, archived data validation, and offline scoring are separate. This proxy makes no wall-clock claim.

## Reproduction

From the repository root, use the original [leaf-cross CSV](../leaf-cross/protocol.md#cost-and-reproduction).

```sh
python3 -BS crates/bench/compare/budget/paired_guard.py prepare leaf-cross-cases.csv paired-input.csv
cargo test --locked -p mcts-validation --features tuning --example paired_guard -- --test-threads=1
cargo run --locked --release -p mcts-validation --features tuning --example paired_guard -- paired-input.csv > paired-guard.csv
```

The [Rust experiment](../../../../crates/validation/examples/paired_guard.rs) emits a header and 4,608 rows in task, panel, seed, and source order. Sources are A, B, and AB. Count the draws, AB solve, and prior scan once per fit. The `changed` count compares S and L. The field `proof_error` is the largest observed violation of a model-specific policy improvement. The work columns report rows and slots. Each `_j` column pairs with `_moves`, a string of actions in state order with `x` for terminals.
