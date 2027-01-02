# Which Changed Moves Cost Return?

## Preregistration

The [single-root study](calibration.md) used an optimal continuation. The [tail analysis](tails.md) selected twelve extreme fits. The [guard study](guard.md) compared actions on an independent model with a different decision for every remaining horizon. Here we keep the two actions proposed at each state, vary **how we compare those two moves**, and score complete, stationary policies on every fit.

Freeze seeds **9000000 through 9000255** and **9001000 through 9001255**, inclusive, for FrozenLake, the slippery cliff, and Contracts. Keep all 256 fits in each of the six groups. Use the [original sampling and calibration](prior-cross-protocol.md), including 16 observations from each of two streams per estimated row. Use A for search dynamics and priors, B for the critic, and no verifier. Freeze the same two fresh searches at 8 and 128 visits per decision state. Copy forced moves.

## Compare the Same Pair of Actions

Call the short and long policies S and L. At a state where they differ, compare the long action with the short action. **A positive gap picks the long action. Zero or a negative gap keeps the short action.** Unchanged states retain the common action. All five policies use one decision per state, even on a later visit.

| Policy | Rule at a Disagreement |
|---|---|
| S | Use the original short move |
| L | Use the original long move |
| Q | Compare the two visited Q estimates on the same long tree |
| F | Compare the two actions under A with S as the continuation under A |
| T | Compare the two actions under the true dynamics with S as the continuation under the true dynamics |

L must have visited its own move. If L never visited the short move, Q retains L and records the missing alternative. **No third move is eligible**, even if its Q exceeds both. Build S, L, Q, and F before using the true law for either T or scoring. T serves only as an oracle diagnostic.

Take H = 512, learner discount γ = 0.9, and a zero tail. For each of F and T, evaluate S for H − 1 transitions under the indicated model. Use each action's full one-step law, including the task discount, to back up those values. Score each stationary policy for H transitions from reset under the true law. Record the model scores of S and F separately.

## Measure Changes to the Complete Policy

Report all five mean returns in each group. Form paired differences within each fit before averaging. Our primary diagnostic identity uses true expected returns J.

```text
J(T) − J(L) = [J(Q) − J(L)] + [J(F) − J(Q)] + [J(T) − J(F)]
```

The first comparison changes the final readout for the pair. The second replaces the tree estimates with complete backups under a fixed continuation. It includes coverage when the short action was absent. The third changes both the one-step model and the model used for that continuation. Each step can alter future visits. None of the three differences isolates the response of an independently rerun search. T need not beat L.

For every step and the original budget change J(L) − J(S), report the paired mean, standard error across fits, gains, losses, and extreme cases. Report the frequency and mean amount of downside below J(S) for L, Q, F, and T, including zero losses in the denominator of the mean. Count missing comparisons over all changed states and fits with a missing comparison over all fits. Keep ties and identical policies. This is a descriptive study. The fit is the unit of replication. Do not use the counts of visits or changed states as a sample size for inference.

## Explain the Original Budget Change

Use [the finite policy comparison](../../../src/rl/mdp/_policy/_comparison.rs) to obtain exact finite-horizon state contributions C to J(L) − J(S), up to rounding. The comparison follows L under the true law and values each deviation with S at the actual remaining horizon. Let d be the expected discounted visits under L. Positive C indicates a beneficial change. These contributions differ from the effect of undoing individual moves and rerunning the policy.

On the frozen long tree use [the tree decomposition](../../../src/search/_outcome/_explain.rs) with S's fitted continuation as the reference. For visited pairs take each contrast in the same order, long action minus short action. Let q, f, and t denote the gaps used by Q, F, and T. The three tree terms record prediction errors, later decisions, and chance allocation relative to this reference. They can have either sign.

```text
q = f + predictions + choices + chance
C ≈ d × [q − predictions − choices − chance + (t − f)]
```

Sum each weighted term within a fit before averaging. For a missing pair retain its C separately. Include unreachable disagreements with zero weight. Report positive and negative contributions separately to expose cancellation. Keep absolute scores and the worst losses even if aggregate exposure is small.

## Check the Approximation

In exact arithmetic, the only approximation in replacing C by d × t is the continuation horizon. At transition i counting from zero, the continuation for S has H − 1 − i transitions left. Replacing it by H − 1 changes each action value by at most γ^(H − i) × R / (1 − γ), where R = 100 bounds absolute one-step rewards. The total discounted mass at i is at most γ^i. Summing over the two actions and H transitions gives

```text
Σ over states |C − d × t| ≤ B = 2 H γ^H R / (1 − γ) < 4 × 10^−18.
```

The argument holds for any candidate policy, any starting state, and either model with its own continuation. F and T accept only positive advantages under their respective models. Summing their nonnegative weighted advantages proves that their H-step gains over S on those same models are at least −B at **every state**. This gives no lower bound for F on the true law.

Use 1e-9 for event labels and numerical checks only. Report the actual residuals and B separately. Reject a run with NaN or infinite scores, a violated bound beyond tolerance, a missing long move, an inconsistent reconstruction, or unequal root counts. Contracts has one irreversible choice. T must attain the better true endpoint and F must attain the better fitted endpoint up to tolerance. No claim of general safety or change to the default planner follows from this comparison.

## Reproduce and Read the Tables

```sh
cargo test --locked -p mcts --example budget pooled -- --test-threads=1
cargo run --locked --release -p mcts --example budget -- --action-cross > action-cross.txt
sed -n 's/^action_fit,//p' action-cross.txt > action-cross-cases.csv
sed -n 's/^action_state,//p' action-cross.txt > action-cross-states.csv
python3 -B -S crates/bench/compare/budget/action_cross.py action-cross-cases.csv action-cross-states.csv > action-cross-summary.csv
```

The [experiment](../../../examples/budget/pooled/actions.rs) emits two tables, each with one header. Join on `panel,task,seed`. Keep every fit, even when it has no state rows. The final command optionally checks and summarizes the two tables with the Python standard library.

- `action_fit` records `trust`, both observation counts, `roots` per search, actual recurrent `rows8` and `rows128`, and counts of `changed` actions and `missing` comparisons. The score columns `j8,j128,q_j,f_j,t_j` use the true law. The columns `model_j8,model_f_j` use A. The minimum gains across all states on the corresponding models are `min_f,min_t`. The column `tail_bound` gives B. The absolute residual of the original policy comparison is `policy_residual`. The sum of absolute state errors using d × t is `credit_error`. The largest discrepancy in a tree reconstruction or reference gap is `tree_error`.
- `action_state` records each changed `state`, actions `short,long`, and their visits `n_short,n_long` **both in the long tree**. A zero `n_short` leaves `q_gap,predictions,choices,chance` empty. Record `fit_gap,true_gap` even in that case. The final columns `visits,contribution` give d and C.

Charge A and B once for 3,276,800 observations. Expect 25,088 initial rows per budget across the 1,536 fits. Q needs no new tree evaluations. F additionally requires policy evaluation under A and two action backups per disagreement. Calibration, fitting, explanation, oracle calculations, and true scoring are separate costs.
