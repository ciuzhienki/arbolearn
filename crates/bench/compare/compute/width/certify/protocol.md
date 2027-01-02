# Proving a First Action at a Shared State

## Scope and Decision

This development screen tests a prediction from the [leaf analysis](../resolution/README.md). An unknown continuation can cancel in a comparison. In a deterministic problem with one objective, can a proof using that identity reduce the work of choosing the **same first action** as a full solve? Include downstream choices that can still switch. Keep the first label in ties. Count logical computation, with no elapsed-time or search-strength claim.

Use public inputs and integer costs. There are no fitted parameters, statistical tests, or blind panels. Fix both cuts, the orders, the controls, and the continuation criterion before evaluating the cases. Allow one correction for implementation or arithmetic errors, recording its reason. A mismatch in an exact method invalidates the comparison. Keep negative results. Do not tune on these cases.

## Existing Tasks

- [Jobs](../divisor/schedule.md) uses the existing generator, all twelve jobs, and weighted tardiness. The state is the remaining set. Use seeds `0xd6ce0000 + i` for i from zero through seven. Cut after two or four jobs. At a cut state, order the remaining jobs by increasing duration divided by weight, then label. This gives a feasible upper cost. Lower bounds are zero, the cost of starting every remaining job immediately, and the signed lateness of that ordered schedule. Use their maximum.
- [Stations](../../parallel/waves/world.md) uses the existing public eight-stage model with 32 actions. Minimize negative ticks. The state includes time and both station identifiers. Use map seeds `0xd6ce1000 + i` and one start `(137i + 29) mod 1024` per map for the same eight indices. Cut after two or three moves. The earlier cut retains the first action in every state. The later cut can merge first actions. Compute a lower cost by dropping the nonnegative revisit charge for the remaining turns. Run that relaxed policy with the original charges for a feasible upper cost.
- [Tag](../../parallel/waves/world.md) checks a failure boundary. On all 2,352 starts of map `0xd6ceff00`, give the planner the correct values after two moves. Compare the correct first action with treating the opponent's first reply as cooperative, keeping all rewards unchanged. Report wrong actions, strictly harmful changes, and the worst loss. This deliberately invalid shortcut cannot pass as a solver.

A first action is its job or destination index, or the move slot in Tag. Report regret with optimal subsequent decisions in each task's units. Do not average ticks with tardiness. Each start is a separate request with no populated cache.

## Proof and Allocation

Use a forward pass up to the cut. For suffix h retain its cheapest prefix, the first action of that prefix, and the cheapest prefix starting with a different action for the ordinary check. Compare costs first and action labels second. Add the suffix bounds to those prefix costs. The **owner** is the canonical first label of the cheapest prefix. Keep ties separately when checking the weaker claim that any optimal action suffices.

At each check take the lowest upper pair. The ordinary test requires every prefix starting with another action to have at least that lower pair. The proposed test only checks the best prefix at each suffix. Each suffix has one true cost across all paths. For exact costs the test must return the reference action. Prove necessity over a product of suffix intervals and test why necessity can fail with constraints across distinct suffixes. Include all-equal costs and a shared downstream cost without a distinct independent choice.

| Plan | Next Exact Suffix | Required Certificate |
| --- | --- | --- |
| Value | Least lower pair | The optimum value and canonical first action |
| Ordinary | Same order | Separate action bounds |
| Owner | Same order | Shared suffix bounds |
| Rival | Least lower pair starting with another action | Separate action bounds |
| Other | Least lower pair with a different owner | Shared suffix bounds |

Break remaining ties by suffix state. Never ask for an exact interval twice. Recheck after each answer. Cache results for states inside each paid solver request. Count repetitions even when a lookup is free of new transitions. Do not infer tight bounds from a predictor or feed survey answers to the planner. As a diagnostic, choose the best feasible upper pair without paying for a suffix. This is a biased prediction. Count both harmful choices and tied changes from the canonical action. Separately compute the minimum number of answers that would prove that action with hindsight. This lower bound only covers the stated box and unit-price queries.

## Controls and Work

Use full memoized dynamic programming on reachable states, checking answers against an independent full reference. Include an exact specialized control starting at the root. For Jobs use the above lower and upper bounds to prune branches with memoization. For Stations use the [sorted fare bounds](../../parallel/requests/cpu.rs) with only needed states. Also use these specialized rules in paid suffix solves. Compare the direct dispatch rule and fixing each first job before dispatch, or immediate reward and the best two-step reward in Stations. Include the independent reference work separately.

Count distinct requested suffixes, newly expanded candidates, prefix transitions, bound evaluations, feasible moves, and penalty checks. Count priority keys sorted, prefix labels propagated, and frontier checks separately. Give direct controls credit for skipped setup. Share a computed subproblem across counterfactual replays only if each planner is charged the work of its own initially empty cache. Never reuse future answers in stopping.

For each family select the least total work across its eight requests within each fixed group. Use two proxies. The first adds candidate steps, including each prefix transition, bound item, feasible move, and station penalty check. Count a fused bound and schedule placement once. The second adds sorted keys, prefix labels propagated, and checks of frontier entries. These counts assign equal weight to different operations. Report components and never translate a ratio into a speedup. Record worst paired differences. Compare with full, specialized, Value, both ordinary rules, and any direct or prediction control matching every canonical action. Compare Owner with Ordinary at the same order even when another control wins.

Continue toward a timing test only if a single fixed shared plan strictly reduces both proxies against the strongest eligible alternatives, uses fewer suffix answers than the best ordinary plan, and matches every reference action in that family. Otherwise stop at an opportunity bound or a negative case. Distinguish the benefit of an exact certificate from the cost of obtaining its inputs. No remote time, training, or product change is budgeted here.
