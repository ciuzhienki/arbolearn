# Graph Store

This document describes how nodes, edges, and states are stored, how transpositions merge nodes, how keys avoid false merges, and how the graph survives from one move to the next.

## Search Structure

**Convention.** The search builds a tree, and a cache of network outputs avoids re-evaluating repeated positions `[engine]` (Leela Chess Zero, KataGo).

**Critique.** A cache saves the evaluation but not the search: a refutation found under one move order is invisible under another, which restarts from the raw evaluation. Go fights, Othello endgames, and chess endgames commute moves freely, so the waste grows with depth [@childs2008transpositions].

**Alternatives.** Node statistics shared without edge statistics, which is unsound [@childs2008transpositions]; UCD, which parameterizes how deep sharing reaches [@saffidine2012ucd]; Monte Carlo graph search with separate edge and node statistics [@czech2021improving]; the formulation of KataGo in which a node value is recomputed from its children `[engine]` [@katago-graphsearch].

**Decision.** The store is a graph. Edge statistics count the visits that a parent sent through an edge; node statistics hold the evaluation and the value of a state; the two are kept apart. Selection reads edge visits, and backup recomputes node values ([estimation](estimation.md#values-from-children)). An environment without a key gets a tree with the same layout and no table.

**Parameters.** `Config::catch_up_limit` controls how much of a shared child's lead an incoming edge can reuse. This preserves the state key, node statistics, and evaluator cache. The [router](details/routing.md#catch-up) applies the limit independently at each incoming edge. See [the budget experiment](../performance/budget/critical.md#separate-shared-states-from-reused-visits) before choosing a cap.

### Use a Finite Table as a Game

Use `table.game::<U>(start)?` on a [packed table](../../crates/device/src/table/graph.rs) to drive the host `Search` with `TableEvaluator`. Call `game.at(index)?` to start at another row without repeating validation. Use `with_sharing(false)` and `with_proofs(false)` independently to isolate the contributions of graph keys and bounds. The direct fixed-width forest remains useful for large independent batches and allows cycles under a finite horizon.

The [validation pass](../../crates/device/src/table/graph/validation.rs) orders the graph without recursion. It rejects cycles even on legal zero-prior actions. Each row without actions must represent a true terminal. The pass checks that the requested utility type preserves every coordinate of each reward, prediction, and terminal payoff. The host uses double precision, with single-precision decision priors. It rejects a positive decision weight if conversion loses that support.

In reverse order, enclose every possible return by taking the hull of all child intervals after reward and discount. Repeat for each coordinate with the same temporary storage. This computes one box for the whole game. It needs no knowledge of which move wins. The table enables [outward rounding](bounds.md#protect-a-proof-from-rounding-errors) even after a kept subtree becomes the new root.

## Layout

**Convention.** Nodes are heap objects linked by pointers, each owning a vector of children.

**Critique.** Selection reads the visits, values, and priors of all edges of a node; scattered children cost a cache miss each, and 64-bit pointers double the size of links that rarely need more than `2^32` targets. Dense arrays as wide as the action space, as in `mctx`, avoid pointers but waste memory when legal moves are few [@danihelka2022policy].

**Decision.** Nodes and edges live in arenas addressed by 32-bit indices. Each node keeps all actions from the [evaluation](interface.md#lifecycle) in decreasing prior order. For decisions, the default order among equal stored priors comes from the evaluator. `Config::shuffle_equal_priors` [permutes each tied group](../../src/search/_store/_policy.rs) once on installation. It uses the search seed and node allocation order, so resolving outstanding evaluations in another order cannot change a given group directly. Future allocations can still depend on earlier backups. Compaction copies installed permutations and advances the stream for new nodes. Chance nodes keep their original order within each probability group. It stores a uniform policy once per node, a nonuniform policy as a slice of single-precision priors, and a chance distribution as a slice of double-precision probabilities. The diagram shows how a node points to its static slices, lazy statistics block, and optional arrays.

```mermaid
flowchart LR
    N[Node in arena] --> A[Actions slice]
    N --> P[Policy or chance weights]
    N --> B[Touched stats block]
    N -. out-of-order touch .-> T[Edge-to-slot table]
    N -. if enabled .-> O[Bounds and variance arrays]
```

Only touched edges receive statistics. The block holds each edge's local index, visit and in-flight counts, cached value, and child index. A touch appends a slot even when routing later returns every visit. On growth the store copies the block to the next power-of-two size class and recycles the old block. Paths name a node and an edge so they survive these moves.

While edges are touched in order from zero, the edge index is also the slot. Allocation can jump straight to the first untouched edge. If a path check, mask, or root selection skips an edge, the store builds an [edge-to-slot table](../../src/search/_store/_slots.rs) for that node. For fewer than 1,024 actions the table holds one entry per action. Wider nodes use a directory with one offset per 32 actions and allocate only the pages that contain touched actions. Both lookups take constant time. [Compaction](../../src/search/_store/_reuse.rs) moves the directories, remaps their pages and copies the policies and probabilities of reachable nodes with independent offsets.

For example, 4,096 actions of type `u16` need 8 KiB for the action list. A nonuniform policy adds 16 KiB. With a gap, the directory needs 512 bytes and each touched page costs 128 bytes. At 65,536 actions with 64 pages touched, the slot table occupies 16 KiB, down from 256 KiB for a flat table. If every page fills, the directory adds about 3% to the flat layout. These figures exclude the node, statistics, and unused capacity. The [slot tests](../../src/search/_store/_blocks.rs) and [policy tests](../../src/search/_store/_policy_tests.rs) check both layouts before and after compaction.

Bounds and second moments have separate arrays that stay empty when disabled. Ordinary decisions can share one copy of an open utility range while every child has the same bounds. This requires that neither rewards nor a constant sum can narrow the range. The first terminal, chance node or solver proof gives each existing node a separate copy. Results of path-dependent terminals live in a sparse table keyed by node and edge. `[engine]` Leela Chess Zero also separates small edges from lazily allocated nodes.

[Backup](details/routing.md#backup) sums visited edges in touch order and stores the resulting mean beside the visit count. Reading a node now takes the cached value unless a proof overrides it. The mean occupies the slot that previously held the sum. Until proofs can change an edge's value, an unchanged sibling with a single incoming edge can reuse its cached value. A second link marks the child as shared, so each parent reads its latest value even if a different parent sent the visit.

**Parameters.** Chunk sizes are internal. The caller may set a [node limit](#node-limit).

## Node Limit

`Config::node_limit` bounds the node count for a rules or model search. The default `None` leaves it unrestricted. With `Some(n)` the graph can hold up to `max(n, 1)` nodes. The root always has a slot. Waiting nodes, chance nodes, and terminals each count once. The caller can read the current count through `outcome().node_count()`.

At capacity the search can still use its cached predictions and link an edge to an existing node. The first request for a new slot ends routing, even partway through a packet. The search charges only visits already placed and waits for their results or cancellation. A proof, completed budget, or invariant decision takes precedence over `StopReason::NodeLimit`. Otherwise that reason reports the partial search. A node limit can affect which move wins. It confers no proof of optimality.

Calling `begin` resumes with the existing structure. A statistics reset keeps the slots. Advancing the root frees unreachable nodes. Action lists, edge statistics, evaluator buffers and temporary copies during [compaction](#reuse-across-moves) still need memory in addition to the nodes. See the [allocation tests](../../src/search/_route/_limit_tests.rs) and [model handle tests](../../src/search/model/_handles.rs).

## State Storage

**Convention.** Either every node stores its state, or none does and every simulation replays moves from the root.

**Critique.** A state of Othello fits in sixteen bytes and costs nothing to store, whereas a state of Go with chains, liberties, and history costs kilobytes; replaying from the root costs nothing for Othello and many microseconds for deep Go lines; a learned model cannot replay at all, because each step runs the network [@schrittwieser2020mastering].

**Decision.** By default the store keeps no states: a packet steps a scratch copy of the root state along its routing tree and clones it only where the packet splits ([routing](details/routing.md#cost-model)). A learned model stores an opaque handle into a buffer that the evaluator owns, so latent states can stay on the device. Routing makes replay cheap enough for 19 by 19 Go, where one search thread needs a fraction of the time that a small network takes per request ([cost model](details/routing.md#cost-model)); a per-node state cache (including an adaptive policy derived from step cost and state size) is therefore [deferred](../open-questions.md#adaptive-state-cache).

## Keys and Collisions

**Convention.** Engines use 64-bit Zobrist keys and accept collisions, following the finding that collisions barely hurt alpha-beta search [@zobrist1970new; @hyatt2005effect].

**Critique.** In alpha-beta search a collision corrupts one cached bound. In a graph, a collision merges two different states into one node, whose edges may be illegal for one of them and whose bounds may be false proofs. With `M` nodes and a `b`-bit key, the chance of a collision is about `M^2 / 2^(b+1)`, which reaches `10^-4` for `10^8` nodes at 64 bits and is negligible at 128 bits.

**Decision.** The table owns each full 128-bit key once, paired with a 32-bit node index. A hash collision still compares the entire key. The [Othello adapter](../../crates/bench/compare/src/adapters/ours.rs) mixes both boards, the player to move, and the pass count. The search looks up a key when linking a new edge. Later descents follow the stored child index.

**Parameters.** None.

## Reuse across Moves

**Convention.** After a move, the engine keeps the subtree under the played edge and frees the rest, often on a background thread to hide the cost of freeing millions of nodes `[engine]` (Leela Chess Zero).

**Critique.** On a graph, the subtree is not a subtree: nodes below a discarded sibling may be reachable from the new root through transpositions. Reference counting costs atomic operations in the hot path and leaks cycles. Reused statistics also bias policy targets and break the assumptions of sequential halving, which expects every candidate to start without visits ([root](root.md#reuse-of-statistics)).

**Decision.** Reuse copies the part of the graph reachable from the new root into a fresh arena and drops the old arena whole. A map from old to new node indices handles cycles and transpositions. Compaction initializes the map for the old arena and scans the old key and path tables to remap surviving entries. It copies node and edge data only for reachable nodes, in breadth-first order. That traversal counts the required actions and statistics slots. The new store reserves the main arrays once and appends each occupied block in slot order, remapping child indices and initializing only the padding. Cached bound stamps start at zero so each copied node refreshes against the new graph. See the [move and capacity measurements](../performance.md#reusing-a-graph-after-a-move). Reuse requires a drained search with no request in flight. Every token carries the generation of its search, and the core rejects late results from an older generation ([routing](details/routing.md#backup)).

What survives is a choice of the caller ([root](root.md#reuse-of-statistics)). Evaluations, proofs, and the structure of the graph always survive. Kept statistics keep the `visited` flags, so no evaluation is counted twice. A reset sets every edge count, visit in flight, and path-dependent result to zero, keeps statistics slots and child links, sets the value of every node back to its evaluation, and clears the `visited` flags of nodes that have an evaluation; a chance node without an evaluation stays visited with no completed visits. A visit that reaches an evaluated node that is not yet visited backs up the evaluation of that node at once and stops there, exactly as if the node had just been evaluated, so a reset graph behaves like a fresh search with a cache of evaluations and proofs, and a first visit cannot run through a whole old line on one unit of budget; exact nodes absorb visits as terminals do.

**Parameters.** The [node limit](#node-limit) also applies after a move.
