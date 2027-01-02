# A Certificate for the First Move

## Merge at the Cut

Consider a complete finite deterministic cost problem. Every move minimizes the same total. A prefix ends at one of finitely many states h. Its cost is known and the remaining optimal cost lies in a valid interval. Histories may merge only when they have the same continuation, including legal choices, accrued effects, and units. The two [models](models.py) have unit discount. An unknown suffix with different multipliers on different paths would need a different test.

For state h, let `C_h` be its minimum prefix cost. Call each first action attaining this cost an owner. Any more expensive prefix to h loses against a cheaper one with the **same** continuation, including when the best decisions below the cut change. Write `[L_h, U_h]` for the suffix interval shifted by `C_h`. The best cost is the minimum of the shifted true values. Only owners can attain it.

This generalizes the [reverse pass](../resolution/README.md) for the restricted graph above the cut. The unknown suffix cancels in comparisons of prefixes to the same state. A forward pass stores just their winners. There is no need to resolve the optimal action at each intermediate state over the whole box, or to normalize a noisy evaluator.

## Preserving the Exact Tie Order

Let `a_h` be the smallest owner. Compare cost first and then the first action's index. Take the minimum upper pair `B = min_h (U_h, a_h)` and let a be its label. Return a exactly when

```text
for every h with (L_h, a_h) < B, the label a_h is a.
```

At all upper ends the canonical choice is a. If an offending h exists, set its value to its lower end with all others at their upper ends. That other label wins. Conversely the true winning pair is at most B. A strict improvement requires a lower pair below B, and all such pairs have label a. Equality also returns a. These arguments prove necessity and sufficiency over the full product of intervals.

The [ordinary check](planner.py) gives each first action its own interval. It uses the same B, but also tests competing prefixes to states already owned by a. For such a state the least prefix pair with a different label suffices. Keeping the best two distinct first labels at each intermediate state is exact for this comparison. Any discarded third label has two no worse labels able to take all its subsequent moves. At least one of them differs from any specified first action. The proposed check requires only one label per state.

If only some assignments are feasible, either test remains sufficient. Necessity can fail. Suppose the two states have costs v and v + 1 with a common downstream v in `[0,3]`. The first always wins. Independent intervals also allow costs 3 and 1. Merging the common continuation farther down can recover this proof. Options without a valid state identity cannot use that shortcut.

## Allowing Any Optimal First Action

Let M be the owner mask at each state and U the minimum upper cost. Under arbitrary assignments the actions always attaining an optimum are exactly

```text
(union of M_h over U_h = U) intersect (intersection of M_h over L_h < U).
```

An empty intersection admits every label. The all-upper assignment proves the first restriction. Lowering one state strictly below U proves each remaining restriction. If the best actual cost is below U, every winning state has the proposed action as an owner. Otherwise a state witnessing the first restriction attains U. Thus all tied actions survive when all prefixes tie at every state. The [tests](test_certify.py) check this weaker claim separately from the measured tie order.

## The Fewest Answers with Hindsight

This bound prices one answer per distinct suffix. It grants knowledge of the correct order, but requires an actual certificate using only the queried values and original intervals. It ignores any extra implications of a solved state for distinct states. Use the true winning pair W and label a. Let T be the lowest initial upper pair among states owned canonically by a. Call every other state a rival. Write N(P) for the number of rivals whose lower pair is strictly below P.

- Without improving T, every rival counted by N(T) needs a query. These queries suffice if all actual rival pairs are at least T. Otherwise this option fails.
- After improving T, one paid owner must witness the new upper bound. No bound can improve on W. If T exceeds W, one answer at a winning state and N(W) rival queries attain that limit. Each counted rival really needs a query since its unobserved lower pair could still win.

Take the smaller feasible count. When T equals W only the first case matters. This is a minimum in the product model. It gives no lower bound on the cost of a different cut, on a solver using implications across distinct states, or on the number of transitions under caching.

## Exact Cost Bounds

For Jobs, scheduling each unfinished job immediately gives individual completion lower bounds. Replacing positive lateness by signed lateness also gives a lower bound. In an adjacent pair, the difference between orders `ij` and `ji` for the signed objective is `p_i w_j − p_j w_i` for processing times p and weights w. Sorting by increasing time per unit weight minimizes that objective. Scoring the same order with positive lateness gives a feasible upper cost. The specialized solver visits remaining branches by their lower costs. At the root it includes label order in pruning. Below the root only the optimal cost matters.

For Stations, dropping the revisit charge leaves a problem depending only on turn and current station. Its value is a lower cost. Replaying its moves with all charges restored gives an upper cost. In a paid exact solve, sort base costs with **exact** remaining values before charging for the previous station. All later candidates cost at least the next sorted base. Once this cannot improve the best value, the remaining checks can stop. This is the [earlier fare control](../../parallel/requests/cpu.rs) evaluated on demand.
