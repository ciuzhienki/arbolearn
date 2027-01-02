# Bounds Algebra

This derivation states the backup rules of the interval algebra in [bounds](../bounds.md), shows that the rules for two players reduce to published solvers, and lists what remains to be proven for `N` players.

## Notation

A node `n` carries a box `B(n) = [L_1, U_1] x ... x [L_N, U_N]` that contains the vector of exact game values `v*(n)`. The environment declares a range `[lo_i, hi_i]` for each player; when it declares a constant sum `S`, every value vector satisfies `sum_i v*_i = S`. Rewards and discounts on edges transform child boxes by the affine map `x -> r + g x`, which preserves interval containment because `g >= 0`.

## Terminal and Unexpanded Nodes

A terminal with utility `u` has `B = {u}`. An unexpanded node, or an unexpanded chance outcome, has the full declared box.

## Chance Nodes

For a chance node with outcome probabilities `p_k`, the exact value is `sum_k p_k v*(c_k)`, so

`L_i(n) = sum_k p_k L_i(c_k)` and `U_i(n) = sum_k p_k U_i(c_k)`.

With unexpanded outcomes at the declared range, this is the Star1 bound of @ballard1983minimax.

Floating-point arithmetic can round a weighted mean past an endpoint or erase the width of an interval. For example, weights 4 and 1 on two payouts of 0.1 give a mean just above 0.1 in double precision. The search clamps both endpoints to the previous interval. If they coincide, the search keeps the previous interval for each player whose return still depends on an unresolved outcome. A zero probability or zero discount removes that dependence. The [rounding tests](../../../src/search/_chance/_lotteries.rs) cover both endpoints, a rare outcome that contributes to variance, and a decision that settles one player's return before another's.

## Decision Nodes

Let player `i` move at `n`. The exact value is `v*(c_a*)` for some optimal edge `a*`, so `L_i(n) = max_a L_i(c_a)` and `U_i(n) = max_a U_i(c_a)` hold for the mover. The candidate set `A* = { a : U_i(c_a) >= L_i(n) }` contains every edge that can still be optimal for the mover. For any other player `j`, the exact value is the value of some edge in `A*`, so

`L_j(n) = min_{a in A*} L_j(c_a)` and `U_j(n) = max_{a in A*} U_j(c_a)`.

When the mover has several optimal edges with different consequences for others, the exact value of `j` depends on how the mover breaks ties, and the box encloses all such choices. The rule is therefore sound for every tie-breaking convention, which is the most that `max^n` values allow [@luckhardt1986algorithmic; @korf1991multiplayer].

## Constant Sum

Suppose the total of the exact coordinates is `S` at every child. At a decision the search may intersect the box with each consequence of `sum_i v*_i = S`. Player `i` has upper bound `S − sum_{j != i} L_j` and lower bound `S − sum_{j != i} U_j`. For two players with zero sum, negating the endpoints in reverse order is exact. The rule reduces to taking maxima for player 1 at that player's nodes and minima at the opponent's. These are the score bounds of @cazenave2011score. With outcomes in `{-1, 1}` they give the proven wins and losses of @winands2008solver.

There are two ways to preserve the premise in a [floating-point proof](../bounds.md#protect-a-proof-from-rounding-errors).

- With `Game::ENCLOSE_RETURNS` the proof encloses real returns. In a game that pays only at terminals, the stored terminal coordinates must add to `S` **in real arithmetic**. For example, binary64 `0.1` and `0.9` add to slightly more than one, even though their floating-point sum rounds to one. The search trusts the declaration. It takes weighted endpoints directly at chance nodes. At decisions it starts each difference at `S` and rounds each subtraction outward using the original box. It leaves point coordinates and coordinates with an intermediate overflow unchanged.
- With ordinary rounded returns, tightening and pruning on equality require two players and a utility type that fixes the sum at zero. An independent rounding of each player's chance return can break a declared terminal total. The search retains the declaration for validating external proofs.

The [regressions](../../../src/search/_bounds/_sum_tests.rs) show both failure modes. Write `e = 2⁻⁵⁴`. A chance edge can pay player zero `1/8 + e` while the other expectation rounds to `7/8`. Computing the first coordinate from the second loses a strict advantage over `1/8`. Even with exact terminals, two lower bounds `3/8 − e` and `1/2` add to a midpoint which rounds up to `7/8`. Subtraction from one then caps the third player at `1/8`, ruling out `1/8 + e`. In the three-player example that changes a later choice and costs the root player `1/8 + e`.

## Idempotence on Graphs

Maximum and minimum are idempotent, and the chance rule is linear in each child box. A child reached through several edges of the same parent, or through several parents, therefore contributes the same constraint each time, and recomputing a parent from the current boxes of its children never double-counts. A stale parent box is the box of an earlier, larger set of possibilities, so it still contains `v*`.

## Open Points

1. Rewards and discounts on edges change the sum along a path, `sum_i (r_i + g v_i) = sum_i r_i + g S`, so constant-sum tightening is disabled for environments that declare them, except when the utility type fixes the sum at zero, as `ZeroSum` does for its rewards too, where the sum stays zero. Every child box moves through its edge by the affine map `x -> r + g x` before the rules above read it, and boxes held the exact discounted values of random trees of one, two, and three players, with and without chance, in an exhaustive test; the epoch that skips recomputation counts every new node and every new link under rewards, since a child at the declared range, moved through its edge, can narrow its parent.
2. Soundness of the box rule for `N` players, with the argument above, passed an exhaustive test against the `max^n` values of random three-player trees and graphs, over every breaking of ties ([bounds](../bounds.md#the-interval-algebra)). The box is not tight. It keeps every value of a child that the mover might still choose, so it loses the pairing of coordinates, and a tighter rule would carry sets of value vectors instead of boxes.
3. Paranoid bounds, which assume that all opponents minimize the utility of one player [@sturtevant2000pruning], give a tighter lower bound for that player and could be added per player as a separate field.
4. Whether one path-dependence bit is enough to keep proofs sound under superko, or whether proofs need the ancestor information of @kishimoto2004general, is an [open question](../../open-questions.md#path-dependence-bit).
