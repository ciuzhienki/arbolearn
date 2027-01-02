# Two Finite Tasks for Batched Search

[world::build(width, seed)](world.rs) creates one public transition table
and a separate exact reference for all first decisions. Both tasks are
deterministic. All legal moves are present at every live state. Every root
belongs to player zero. Rewards and estimates in the [table](../segments/layout.rs)
use player zero's perspective, a discount of one and units of 1/32 per tick.

| Task | Actions | Roots | Moves | Total Rows | DP Edges | DP Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tag | 4 | 2,352 | 6 | 14,113 | 56,448 | 131,716 |
| Stations | 32 | 1,024 | 8 | 8,193 | 262,144 | 294,916 |

The first `roots` rows are valid starts. Each subsequent layer repeats the
same position order. The final row is a zero-reward self-loop with zero
estimate, actor zero, and all weights one. Queries after absorption spend
search budget without changing the return. Roots on the same map share
transitions and rewards. Raw row order groups similar positions together.

## Tag

Two players alternate moves on a 7 by 7 board with wraparound. Number
cells in row-major order. List all distinct ordered pairs of cells in
lexicographic order, with the mover first. The four actions move one
square north, east, south or west, respectively. The mover scores the
destination's fixed tile value from 0 through 7 on every visit. Landing on
the opponent adds 16 ticks and ends play. Otherwise the opponent moves
next. Play ends after six moves even without a capture. Player zero
maximizes the difference between the two scores.

At zero-based move `t`, the mover's local estimate for an action is its
immediate gain on a capture or the final move. When the destination is
adjacent to the opponent, the estimate is −16 because an immediate
capture would cancel the tile gain. In other live positions, subtract six
ticks from the gain if `t` is even, to allow for one unmatched reply. Use
the gain unchanged if `t` is odd. This estimate reads only the current
position, move number, and tile map.

## Stations

One agent visits eight destinations on an 8 by 4 board with wraparound.
Each action chooses any station, including the current one. A state stores
the previous and current stations `(p, h)` with index `32p + h` within
the layer. The next pair is `(h, a)`. Moving changes both the next travel
cost and the area penalized for a recent visit.

Let `d` be the shortest Manhattan distance with wraparound. For destination
`a` on turn `t`, the reward in ticks and the local estimate are both

```text
fare[t,a] − 8 − 2 d(h,a) − max(0, 6 − 2 d(p,a)) − 4 [a = h].
```

Fares are public integers from 0 through 15. The estimate ignores future
fares. The exact reference uses all eight turns.

## Map Generation and Priors

Each map entry uses the high four bits of one SplitMix64 output, taking
the low three of those four for Tag. The input to the increment and mixing
steps in [draw](world.rs) is `(seed << 32) | (width << 24) | i`, with a
32-bit seed, a cell index `i` for Tag or `i = 32t + a` for Stations.

The state estimate is the mover's best local estimate converted to player
zero's perspective. An action's rank is the number of strictly better
local estimates. Ties receive equal integer weights. Tag uses `6, 3, 2, 1`
in order of increasing rank. Stations uses `32, 16, 8, 4, 2` followed by
ones. Ties can only increase the total weight relative to a strict order.
Thus each prior probability is positive and at most `6/12` or `32/89`.

For an edge budget `B` the root has `B + 1` credits. A child of a node
with `k` credits has at most `ceil((k − 1) p_max)` credits under systematic
allocation. Iterating this [bound](bounds.rs) gives maximum edge depths
of 5 and 7 for Tag at budgets 32 and 128. The corresponding bounds for
Stations are 4 and 5.

## Exact Reference and Cost

Construction finishes before the solver starts. The solver reads successors,
rewards, and actors. It works backward in integer ticks with zero sink value,
taking a maximum for player zero or a minimum for player one. It checks
that all live edges advance and all rewards convert exactly to ticks.
`q[root * width + a]` is the return for forcing `a` and playing optimally
thereafter. Root regret is the row maximum minus that entry.

`table_ns` includes map generation, allocation, transitions, and local
heuristics. `dp_ns` measures the separate CPU solve including allocations
and creation of the root Q array. `dp_edges` counts the live edges inspected
by the solver. `dp_bytes` counts the peak vector payload in bytes using
the allocated capacities of one `i32` per state and one `f64` per root
action. The table and allocator overhead are excluded. These are per-map
costs. The same reference serves all root subsets and search budgets.

The [offline check](world_test.rs) recovers the public map from selected
moves and checks its fingerprint for seeds 0 and `u32::MAX`. It independently
reconstructs geometry and transitions, checks every row, and recomputes
every root action by memoized recursion in the mover's perspective.
Three distinct starts also exercise the CPU search at both budgets.
Run from the repository root with Rust 1.91 or later.

```sh
d=crates/bench/compare/compute/parallel/waves
work=$(mktemp -d)
rustc --edition=2024 --test -C opt-level=2 "$d/world_test.rs" -o "$work/world-test"
"$work/world-test" --test-threads=1 --nocapture
rm -- "$work/world-test"
rmdir -- "$work"
```
