# Bounds

This document defines one algebra of value intervals that covers win-loss solving, score bounds, chance nodes, and games of `N` players, and states how bounds prune allocation, stop the search, and survive transpositions. The derivations are in [bounds algebra](details/bounds-algebra.md).

## Averages without Proofs

**Convention.** Many neural searches keep only averages: AlphaZero and `mctx` have no solver [@silver2018general; @danihelka2022policy].

**Critique.** An average needs many visits to absorb a forced loss that a single terminal proves, and it keeps spending visits on lines whose outcome is already known. Othello endgames and Go life-and-death fights are where this hurts most. Classic solvers, in turn, assume two players, binary outcomes, and trees, and break on draws, scores, chance, more players, or graphs.

**Alternatives.** MCTS-Solver propagates proven wins and losses [@winands2008solver]; Score Bounded MCTS keeps an interval of scores per node and handles draws [@cazenave2011score]; proof-number search counts the leaves still needed for a proof [@allis1994proof], and proof-number MCTS adds that count to selection [@kowalski2024proof]; `*-minimax` bounds chance nodes by convex combinations [@ballard1983minimax]; @korf1991multiplayer shows which pruning remains sound with more than two players.

## The Interval Algebra

**Decision.** A node carries, for every player `i`, an interval `[L_i, U_i]` that contains its exact game value. Unexpanded nodes take the declared utility range, terminals take the point `[u_i, u_i]`, and backups follow the node kind:

- Chance node: Every interval is the probability-weighted sum of the child intervals, with unexpanded outcomes at the declared range. This is the bound behind Star1 pruning [@ballard1983minimax].
- Decision node of player `i`: `L_i` and `U_i` are the maxima of the child bounds of player `i`. For every other player `j`, the interval spans the minimum of `L_j` and the maximum of `U_j` over the children that player `i` might still choose, those whose `U_i` reaches the current `L_i`.

For two players with zero sum, the rule reduces to the score bounds of @cazenave2011score, and for outcomes in `{-1, 1}` to MCTS-Solver [@winands2008solver]. A [preserved constant sum](details/bounds-algebra.md#constant-sum) can tighten decision intervals further. `[published]` for two players and for chance nodes. The box rule of `N` players, which [bounds algebra](details/bounds-algebra.md) derives, passed an exhaustive test on random three-player trees and graphs: every box held every `max^n` value that some breaking of ties gives, every exact node had a single such value, and every solved root played an action of the best one. The same held on Rolit, a multi-player Othello of the literature, with three and four players ([results](../../archives/research/experiments-stage-7.md#box-bounds-for-n-players)). A box is sound but loses which values of one player go with which of another, so it can miss a decision the reference settles. In the original experiment on 300 trees of depth 4 with utilities in `{0, 1, 2}`, the reference settled 37 decisions and found a single `max^n` value at 22. The original stopping rule proved those 22. The current rule also recognizes a proven choice when other players' intervals remain open.

**Parameters.** None. The utility range comes from the environment.

### Protect a Proof from Rounding Errors

The default rules use the game's floating-point arithmetic. Set `Game::ENCLOSE_RETURNS` to `true` when a proof should enclose the real return of the stored inputs. [Finite table games](graph.md#use-a-finite-table-as-a-game) do this automatically. A learned prediction is still an estimate. Terminal utilities and any external proof must be correct for the model.

A reward edge estimates `r + d x` with one fused operation. To get bounds, [enclose each endpoint](../../src/utility/_interval.rs) with outward rounding. A visit can then certify a best move by separating its interval from all rivals even when its value lies between representable numbers. When overlapping intervals make the order uncertain, retain the uncertainty. If all children are exact the parent may still lack a point proof.

For a fused result `z`, compare the rounded product `d x` with the rounded difference `z − r`. Distinct rounded numbers establish the direction of the exact inequality. On a tie the implementation compares the residuals. It scales both residuals by a power of two near underflow. This keeps exact endpoints fixed and widens only the side that needs rounding.

For example, let `m = 2⁵⁴`. Evaluating `−m + (m + 1)` in double precision gives zero. A rival paying one half then looks strictly better. The inner backup gives the interval `[m, m + 4]` and the outer one gives `[0, 4]`. Search can no longer prove the wrong choice. The interval need not identify the winner.

At a chance node the [accumulator](../../crates/numerics/src/binary/average.rs) represents products of weights and endpoint values as integers in units of 2⁻²¹⁴⁸. The sum of the stored binary64 weights uses units of 2⁻¹⁰⁷⁴. Subtract opposing products before division. The quotient gives the lower representable magnitude, and a nonzero remainder calls for the next float as the upper magnitude. Reverse the endpoints for a negative result. The proof concerns the probability weights present in the search after input conversion and normalization. It cannot recover precision already lost in the inputs.

## Pruning and Stopping

Bounds act on the search in four ways, none of which needs a constant:

1. Clamping: The value estimate of a node is clamped into its interval when allocators and the record read it, so a proven node reports its exact value at once; the sums and the caches of the backup keep raw values, so clamping never changes what later backups add. Clamping applies at every node; against clamping at the root only, it gained 4 positions and lost 2 of 6000 in the [experiments of the fourth stage](../../archives/research/experiments-stage-4.md), too few to matter but enough for the rule.
2. When the proof preserves a constant total for two players, prune a move when its upper bound cannot beat another move's guaranteed value. Among tied guarantees, retain the largest upper bound, then break ties by [proof length](#proof-length) and stored order. With more players or an uncertain total, prune only on strict inequality because a tie can affect another player's utility. An unexplored move carries the declared range. In a zero-sum game this removes a proven loss as soon as it has an unexplored rival. [Sequential halving](root.md#sequential-halving-at-the-root) removes refuted candidates from both allocation and recommendation even before the root is solved.
3. An exact child supplies a value immediately and keeps its place in the improved policy if it survives pruning. Tracking freezes it for allocation. Repeated visits to an exact child can sharpen the target so much that the tracker stops exploring. Index rules and halving still count visits to exact actions while the schedule has open candidates. If all survivors have been solved or pruned, the interior rule freezes exact moves for the rest of that search and explores the remaining choices. A proven draw stays available for play while the search looks for a win.
4. Stopping: When the lower bound of one root action reaches the upper bounds of all others, the decision is proven and the search stops with the reason `Solved` once nothing is in flight ([root](root.md#stopping)). The root need not be exact then, since a forced move or a lost position is decided before every action is proven. The record reads the root value inside its bounds.

The [root check](../../src/search/_bounds.rs) compares the strongest lower bound with the largest rival upper bound in one pass. When a new move takes the lead, the preceding leader becomes a rival. One remaining unexplored move can win by elimination. Only allocation and reports need the actual sets of pruned and frozen moves. The allocator sorts exclusions for binary search, even when a transposition or a returned packet put them out of order.

Routing refreshes bounds because children can tighten through other parents. The search skips repeated work using a counter that advances on bound changes, on adding a narrower child, or on connecting one through a transposition. A node with no pruned or frozen moves records that result for its full support. A masked root always recomputes membership.

After the last pending evaluation or an immediate result, a drained search checks whether it has proved the decision. If the root is still open, the [next step](../../src/search.rs) skips that same check once while the counter is unchanged. Starting another search or moving the root clears the result. Even with identical bounds, excluding an unknown action can settle a draw. The [measurements](../design-evidence.md#halving-with-proofs) separate proof-heavy workloads from ordinary allocation.

With rewards enabled, a zero discount fixes the return of a move as soon as its reward is known. With bounds enabled this gives the edge a remaining proof length of zero. The immediate reward still contributes to the policy target after a statistics reset. Advancing to the child leaves its own value open unless it has a separate proof.

## Graph History Interaction

Bounds combine by maximum, minimum, and convex combination, and these operations are idempotent or linear, so a child that is reached by several paths contributes the same bounds through each of them. Bounds are therefore sound on a graph, and a parent whose bounds are stale because a child tightened through another parent remains correct but loose until routing or a backup reaches it again. Proof numbers, by contrast, sum over children and double-count shared descendants [@kishimoto2010dealing], which is one reason we keep them out of the core.

Repetition and superko can change the admissible moves or terminal utilities at the same board on different histories [@kishimoto2004general]. A path-dependence bit set only after a path check fails cannot protect a winning proof that the search reuses before visiting the forbidden continuation. Rechecking only a proving edge also misses later differences in the line. We therefore separate the two operating modes.

## Bounds over the Legal Superset

For exact solving, wrap the rules state in [`HistoryTree::new(state, (low, high))`](../../src/game/_history.rs). Supply return bounds covering path terminals and edge rewards. Evaluate the wrapper's filtered legal actions. The wrapper omits the Markov key, filters illegal moves and chance outcomes before expansion and materializes a path terminal as a terminal node. The search renormalizes the remaining positive chance mass. The same position under two different histories receives two separate nodes. Advancing to a child preserves proofs for that subtree. This costs extra path checks and memory. The [exhaustive checks](../design-evidence.md#algorithm-catalogue-checks) include repetitions ending in a draw and illegal repetitions.

## Proof Length

Several actions can share the same exact value: two moves that both win, or every move of a lost position. Choosing among them by visits or values is arbitrary, and on a graph with cycles a winning move that returns toward an earlier position can delay the win until a repetition rule takes it away. Exact nodes therefore also carry the length of their proof, the number of moves to the end along the line that proves the value, and the root prefers the shortest proof, except when the exact value for the player to move is the minimum of the declared range, a certain loss, where it prefers the longest; chess engines do the same with distances to mate `[engine]`. A decision node takes one plus the length of the child it would choose by this rule among its exact-best children, and a chance node takes one plus the longest length of its outcomes, which bounds the distance rather than averaging it. The length is fixed when a node becomes exact and never changes afterward, so a cycle cannot make it grow without end. It is therefore the length of a proof, not of the shortest one: a winning child proven later with a shorter line does not shorten its parent, and the played action is the shortest among the wins proven when the search stops. `[hypothesis]`

## Learned Models

A learned model has no exact terminals and no exact legality, so proofs on its transitions mean nothing. The bounds capability requires exact terminals, and a learned environment does not provide it: it declares no utility range, and every bound branch is one predictable test of an absent range.

## The Capability

A game declares the corners of a utility box through `Game::utility_range` on the root state, so the range may depend on the board size. For `ZeroSum` the two numbers bound player 0 and negating them in reverse order bounds player 1. With `GeneralSum<N>` each player has a separate interval. Every edge return, including its reward and discount, must lie in the declared box. Bounds, proof lengths, and proving edges survive `Reset` and the compaction of `advance`.

An [exact evaluation](interface.md#exact-evaluations) closes the box at the evaluated node before backup. Its value excludes the incoming reward and discount, which the parent applies once. Like a terminal, it contributes nothing to the estimate of evaluator noise. A certified decision keeps its actions and priors so the caller can still advance or exclude the certified move. When available at the root, the certified move alone receives the policy mass. Its action bounds equal the certified return, and its remaining proof length is one less than the length at the root.

For graph search under path rules, leave `Game::utility_range` unset. This mode keeps averages and checks each traversed action against the current history. As a guard, a path answer also disables bounds for the search object. This guard alone cannot undo earlier proof sharing. Use `HistoryTree` whenever a proof is needed.

## Parameters

| Constant | Status |
|---|---|
| Proof-number bias weight | Not introduced; proof numbers stay out of the core |
| Utility range | Declared by the environment, not tuned |
