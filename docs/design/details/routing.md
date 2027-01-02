# Routing

This document specifies how a packet of visits travels through the graph, what happens to visits that cannot be placed, how results return, and what routing costs. It supports the [allocation](../allocation.md) and [runtime](../runtime.md) designs.

## Routing Tree

A packet traces a tree even when the graph is not one: each node of the routing tree is a pair of a graph node and the path that reached it. Routing keeps that path on a stack of `(node, edge)` pairs, and every result carries a copy, because a node of a graph may have several parents and a backup must follow the path that the visit took.

The [packet router](../../../src/search/_route/_packet.rs) keeps a separate stack of frames on the heap. A frame saves the state, the next sibling to try, and the counts needed to spill unused visits. A child returns the number it could not place. Only then does the parent charge its edge. The search retains the space for frames between steps and drops the states when the packet returns.

This lets a single packet pass through many chance nodes without a call stack proportional to the path length. The [deep path tests](../../../src/search/_route/_deep_tests.rs) cover 16,384 transitions before a terminal, cancelling and retrying an evaluation, and hitting a node limit. Memory still grows with path length and the size of the game state. The game must still end any cycle.

## Environment Calls

A rules engine answers three calls; a learned model answers only the evaluations ([model](../model.md#the-environment-boundary)).

| Call | Answer |
|---|---|
| `try_play(&mut s, a)` | `Legal`, `Illegal` on this path, or `Terminal(u)` on this path; the state is unchanged unless the answer is `Legal`. The rules engine supplies rewards and discounts from the state before the action |
| `classify(&s)` | `Terminal(u)`, `Chance(outcomes, p)`, or `Decision(player)` for a rules state, or `Pending` for a model transition |
| `evaluate(batch)` | A decision value with actions and priors or a chance afterstate value. A learned model supplies a full [transition](../interface.md#learned-models) |

## Step

`step(k)` routes one packet from the root. The root has no parent edge, so it is handled here rather than in `route`.

```text
step(k):
    if finished: return (0, Finished)
    if waiting for results: return (0, Waiting)
    if an expansion reached the node limit: finish once drained, else return (0, Waiting)
    if k = 0: return (0, Running)
    if root awaits evaluation:
        if its request is in flight: return (0, Waiting)
        emit a request for the root with an empty path; return (0, Running)
    if root is terminal or its support is empty: finish
    if root is a decision with one supported action:
        if budget is unbounded or search_single_action is off: finish
    if bounds prove the decision or the chance expectation: finish once drained
    if not visited(root): visited(root) <- true          # the root evaluation is not part of the budget
    k' <- min(k, budget - visits placed by this search, u32::MAX - visits in flight)
    if k' = 0: return Finished when nothing is in flight, else Waiting
    unused <- route(root, k', borrowed root state, empty stack)
    apply the immediate results queued during routing
    placed <- k' - unused
    if placed = 0 and nothing is in flight: finish, because no visit can be placed
    if solved, decided, budget spent, or expansion refused: finish once drained, else report Waiting
    return (placed, Running if placed > 0 else Waiting)
```

## Route

`route(node, j, state, stack)` places up to `j >= 1` visits below `node` and returns the number it did not place. Every node carries a flag `visited` that says whether the current search has counted a visit to it; a new node is visited when its evaluation returns, and a reset clears the flag. The diagram shows how one packet branches across edges and handles immediate results, pending evaluations, and held or spilled visits.

```mermaid
flowchart TD
    P[Packet j at node] --> A[Allocate across support]
    A --> C{Edge check and child state}
    C -->|Illegal| S[Block and spill at node]
    C -->|Terminal or exact| Q[Queue immediate results]
    C -->|Awaiting request| H{Spill policy}
    H -->|Spill::Root| R[Hold on path and return to root]
    H -->|Spill::Lateral| S
    C -->|No free node| L[Return unused visits and drain requests]
    C -->|New leaf| E[Emit 1 request, hold or spill rest]
    C -->|Expanded child| D[Catch-up then recurse]
```

```text
route(node, j, state, stack):
    if node is terminal or (not root and node is exact):
        queue j immediate results along stack; return 0
    if node awaits evaluation:
        if its request is already pending: return j     # parent already held or will spill
        emit a fresh request for node with stack        # previous request was cancelled
        hold(j - 1, stack); return j - 1
    if not visited(node):
        visited(node) <- true; absorb(parent edge, 1)
        queue 1 immediate result along stack; return j - 1
    support <- edges of node minus those excluded by bounds, the root schedule, or this step
    blocked <- {}; held <- 0
    repeat:                                             # one round, then spill rounds
        x <- allocate(node, j, support minus blocked)   # unclipped, sum x = j unless capped or empty
        unused <- j; blocked_before <- |blocked|; held_before <- visits held so far
        for each edge e with x[e] > 0, in static order:
            s <- copy of state
            answer <- try_play(s, e)                    # the path check, before the edge is touched
            if answer is Illegal: blocked += e; continue
            if answer is Legal and child(e) has an outstanding request:
                hold(x[e], stack + (node, e))
                if spill: blocked += e
                continue
            give e a statistics slot if it has none
            if answer is Terminal(u): queue x[e] path results with u along stack + (node, e); left <- 0
            else if e has no child: left <- expand(node, e, s, stack + (node, e), x[e])
            else:
                a <- catch_up(e, x[e]); queue a immediate results along stack + (node, e)
                left <- if x[e] > a then route(child(e), x[e] - a, s, stack + (node, e)) else 0
            placed <- x[e] - left
            in_flight(e) += placed; unused -= placed
            if an expansion hit the node limit: break
            if spill and left > 0: blocked += e
            if node is the root under halving and left = x[e] and in_flight(e) = 0
                and (Spill::Root or no requests pending):
                saturate e; blocked += e                # it stops claiming visits in this search
        h <- visits held so far - held_before; held += h; unused -= h   # held visits do not spill
        if an expansion hit the node limit: return unused + held
        if unused = 0: return held
        if spill: repeat while unused < j or |blocked| > blocked_before
        else: repeat while |blocked| > blocked_before
        if loop ends: return unused + held
        j <- unused                                     # spill the returned visits
```

`hold(m, path)` does nothing under `Spill::Lateral`. Under `Spill::Root`, the default, it counts `m` more visits in flight on every edge of `path` and records them with the request in flight at the end of `path`, which removes them when it resolves; until then they turn the allocation of every node on `path` away from it. Held visits return unplaced through every ancestor to `step`, which reports them as not placed, and the driver routes them again from the root ([allocation](../allocation.md#support-and-capacities)).

Visits that the children of a node return and did not hold spill to its other edges: the node allocates them again over the edges that returned nothing in this step, so that the target renormalizes over them, and repeats until a round places nothing. Only then do the remaining visits return to the parent. Under `Spill::Root` the visits that meet a child awaiting evaluation, and those that a new leaf returns beyond the one it takes, are held and never spill, so spill rounds remain for edges illegal on this path and for the saturation of candidates under halving; under `Spill::Lateral` every returned visit spills. A root under sequential halving does not spill, because its quotas fix how many visits each candidate receives in a phase. A candidate whose route returned every visit with nothing in flight below it, as when every line below it is illegal on this path, can take no more visits in this search; it is saturated, the allocation skips it and counts its phase as done, and the root allocates the returned visits again. After the last phase, survivors that are not saturated share whatever saturated candidates left of the budget. Lateral spill of every returned visit raised the batch that one tree fills by up to three and a half times in Othello endgames, without a significant loss of accuracy, but with several batches in flight it sent later packets down the line of the first and lost in Go, which is why holding became the default ([allocation](../allocation.md#support-and-capacities)). Chance nodes, which allocate by the probabilities of their outcomes, must not spill: visits that an outcome returns go back to the parent, and a chance node allocates again only after an outcome turned out illegal on this path, over the outcomes that remain. A round that places nothing ends the spill unless it blocked an edge, because an edge that is illegal on this path or whose child awaits evaluation changes the next allocation; a node has finitely many edges, so the rounds end. The path check comes before the edge is touched, so an edge illegal on this path gets no statistics slot, reaches neither catch-up nor its child, and the tracker removes its prior from the untouched mass for the rest of the route.

The allocator receives the support and returns an unclipped allocation; clipping happens in the loop, once per edge, when the edge turns out to await an evaluation or to need its first one ([support and capacities](../allocation.md#support-and-capacities)). A rules engine learns what an unexpanded edge leads to only when it steps the state, so capacities cannot be known before allocation. The static order is the order of the static slice, decreasing prior with ties in the order of the environment, and it makes the routing of a packet deterministic.

An edge whose route returned every visit while nothing is in flight below it would claim the same visits at every step without ever placing one, as happens when every action of a node is illegal on the current path; blocking it ends the spill loop and halving marks the candidate saturated. At a [node limit](../graph.md#node-limit), the search stops attempting new visits and drains outstanding requests. It keeps the original support for its final report.

## Single Visits

[Single-visit routing](../../../src/search/_route/_single.rs) can use one state from the root through the last transition. It works for all four interior rules, including with widening. It starts at a halving root, an unrestricted decision root that uses its interior rule, or a chance root without value bounds. A halving root reads the [same quotas and elimination barriers](../../../src/search/_root/_quota.rs) as a packet and skips the temporary packet counts. For other roots, the regular allocator selects the first move and the direct route can start at its child. Both paths use the same allocation and expansion rules. Pending requests, queued results, and distinct bounds keep the packet router in charge.

At a chance node without value bounds the same probability tracker selects one outcome. If another parent has put the child ahead of this edge, the visit ends with [catch-up](#catch-up) after the path check. The packet router takes over at chance nodes with bounds, at unvisited nodes retained across a reset, and when a new edge needs its parent's state to compute a reward. A path check that rejects a move or returns a utility leaves the state unchanged, so the packet router can handle that move too.

The stack records the prefix without charging its edges until a suffix accepts the visit. If no continuation on that path can accept it, the packet router retries from the start of the direct route to allow spill at any earlier decision. When that start is a root child, it replays the assigned root action once and preserves the original allocation. The [equivalence tests](../../../src/search/_route/_single_tests.rs) compare requests, cancellations, and the final root between the two routes.

## Expand

`expand(node, e, s, path, m)` creates the child of a new edge from the stepped state and returns the visits of `m` it did not place.

```text
expand(node, e, s, path, m):
    if a key already names a node: link e to that node and descend through e
    if no node slot remains: flag the node limit and return m
    match classify(s):
        Terminal(u): create a terminal child with utility u; link e; queue m results along path; return 0
        Pending:
            create a child awaiting prediction; link e; emit the parent handle and action
            hold(m - 1, path); return m - 1
        Decision(player):
            create a child awaiting evaluation with its player
            register its key; link e; emit a request owning s with path; hold(m - 1, path); return m - 1
        Chance(outcomes, p):
            if the evaluator scores afterstates: create it awaiting evaluation, as above; return m - 1
            create a visited chance child with its outcomes and p; link e; return route(it, m, s, path)
```

A rules request owns the state that the driver encodes. An evaluator lists the actions and their priors together, so the core can defer the edges of a new decision node until resolution. A model request carries the parent handle and action. Its result supplies the child kind, including a predicted terminal.

## Resolve

`resolve(token, evaluation)` checks the generation and the token, then:

```text
resolve(token, evaluation):
    leaf <- the node that the path of the token ends at; it must await evaluation
    validate the evaluation or transition before changing the leaf
    for a model transition below the root: set the incoming reward and discount
    install the value and node kind, plus the handle of a predicted nonterminal
    on a decision: write the actions and priors, then sort by decreasing prior
    on a predicted chance node: normalize and store the outcome distribution
    visited(leaf) <- true; V(leaf) <- U(leaf)
    release held visits and clear the wait for this request
    record the evaluation difference for a decision or afterstate with a decision ancestor
    if leaf is not the root: back up one visit along the path
    free the path; finish the search if its budget is spent and nothing is in flight
```

## Catch-Up

With the default `Config::catch_up_limit = None` the rule is `catch_up(e, m) = min(m, max(0, N(c) - N_child(e) - a))`, where `N(c)` is the visit count of the child in the current search, `N_child(e)` the completed visits that reached the child through `e`, and `a` the visits that `e` already absorbed in this packet: its catch-up visits, plus the first visit of a child that this packet visits for the first time, which the child counts at once while the edge receives it only when the immediate result is backed up. Without that first visit in `a`, a shared node reached twice in one packet would catch up the first visits of its children a second time. The core records `a` by node and edge index, because a statistics block moves when it grows. The child value already reflects more visits than the edge has sent, so these visits back up the current child value without descending. Catch-up is zero for terminal and exact children, which absorb visits anyway, and for children not yet visited in this search. KataGo describes stopping at such a child as an option whose benefit is not obvious [@katago-graphsearch]; whether it helps is the [catch-up](../../open-questions.md#catch-up-at-transpositions) question. `[hypothesis]`

For `Some(k)` replace `N(c)` by `min(k, N(c))` **before** subtracting the incoming visits and claims. Once that edge has sent `k` visits through this child, it receives no further credit, even across packets. A limit of zero keeps sharing but sends visits deeper. [The comparison on two games](../../performance/budget/critical.md#separate-shared-states-from-reused-visits) measures both the extra work and its effect on the chosen move.

A return to an ancestor on the current path takes no catch-up visits. Each visit absorbed on that edge would also add one visit to the ancestor, maintaining its lead forever. In a game where the third occurrence ends the game, that could stop every single visit at the second occurrence. The [router](../../../src/search/_route.rs) checks the active path only if the child has a lead. A transposition across branches can still use the lead.

## Path-Dependent Terminals

A path-dependent terminal, such as a draw by repetition, has no node: the same edge leads to a shared node on other paths. Its results are kept per edge, as a count `N_path(n, a)` and a sum of utilities `S_path(n, a)` in a sparse side table, and the value of the edge counts them together with the visits that reached the child:

`Q(n, a) = r(n, a) + g(n, a) * (N_child(n, a) * V(c_a) + S_path(n, a)) / (N_child(n, a) + N_path(n, a))`,

where the first term is used only when `N_child(n, a) > 0`. This mixes values from different paths into the shared parent, an approximation accepted provisionally after a test in 9 by 9 Go ([model](../model.md#markov-keys-and-path-dependent-rules)); the bounds of the parent ignore these results ([bounds](../bounds.md#graph-history-interaction)).

The [path table](../../../src/search/_store/_path.rs) keeps the ordinary sum until it would overflow. That entry then stores the mean and combines each later group by count. Mixing with the shared child follows the same rule. The count survives either representation and continues to determine how many visits actually reached the child.

## Termination

Each node computes its allocation once, plus once more for each edge that turns out illegal on the current path, so a node runs at most `1 + b` allocations, where `b` is its number of edges. Each node of the graph appears in the routing tree at most once per distinct path, and paths are finite provided the environment makes them so: either its keys admit no cycle, or a path rule eventually breaks every cycle, as superko and draws by repetition do. Under that condition the routing of one packet terminates, and the exclusion of edges that return everything keeps successive steps from repeating a packet that cannot place anything.

## Immediate Results

Terminals, exact nodes, catch-up visits, first visits to nodes evaluated in an earlier search, and path-dependent terminals produce results during routing. Leela Chess Zero applies such results ahead of pending ones and calls this out-of-order evaluation `[engine]`. To keep the values of every node frozen while a packet is routed, the core queues immediate results and applies them after routing ends, before it returns the requests to the driver. Results that share a path, such as `j` visits absorbed by one terminal, back up as one result with a count.

## Backup

Walking the path of a result from the leaf upward, the core does the following at every node:

1. Move the visits of the result from in flight to completed on the edge of the path.
2. Recompute the value of the node from its evaluation and the current values of all its visited children, and store each child value in the cache of its edge ([estimation](../estimation.md#values-from-children)). At a chance node the values are weighted by the probabilities of the outcomes; an edge with path-dependent terminals counts `S_path` with the value of its child.
3. Recompute the bounds of the node from its children if bounds are enabled; `refresh_bounds` runs along the backup path and skips unchanged subtrees via the store's `bound_epoch` counter ([bounds](../bounds.md#pruning-and-stopping)).

Step 2 sums all visited edges of each node on the path in their original order. At decisions, [single-parent children](../graph.md#layout) off the path can reuse their cached values while no proof can change them. The path edge and edges to shared children always read their current values. Updating only the edge on the path by its difference, `N_new * Q_new - N_old * Q_cached`, would cost constant time, but it leaves the caches of other edges stale when their children change through other parents on a graph. The first design added a full refresh whenever the visit count of a node crossed a power of two, which amortizes to constant cost but does not bound the error of a stale cache. In the Othello endgame experiment with keys, recomputing at every backup played optimal moves at least as often in every configuration, significantly more often in one of eight, for up to 7 % more time per visit with cheap evaluators ([results](../../../archives/research/experiments-stage-2.md#refresh-schedule)). It also clears floating-point drift at every backup. KataGo recomputes from the children at every backup as well `[engine]`. For several immediate results or a [batch of replies](../runtime.md#batch-replies), the core can [refresh the root once](../../../src/search/_backup.rs) after counting them all.

The combined pass requires a root with no incoming edge and no active proof bounds. No descendant can read a partial root estimate and no early certificate needs to win a tie. The search backs up each path below the root in order. It preserves the order of path results and noise observations, then refreshes every visited root edge in the original summation order. This changes the cost of the root pass for `r` results and `w` touched edges from `O(rw)` to `O(r + w)`. [Compaction](../../../src/search/_store/_reuse.rs) checks for a surviving edge back to the new root. Cycles, proofs, and individual evaluator replies still use one refresh per result.

A pending node stores the slot of its path. A collision can attach held visits directly to that slot. Reuse keeps the path buffers. The token identifies the slot, generation, and individual request. Moving the root or cancelling all requests changes the generation. Cancelling one request releases its slot without invalidating its siblings. Every new request gets a fresh identifier even within a generation. The core rejects late, foreign, and repeated results before modifying the graph.

Live ranking and early stopping count each requested visit on the first edge of its path. A later crossing of the root in a cycle and a held visit consume no extra budget. The [cycle tests](../../../src/search/_route/_cycle_tests.rs) exercise single visits and packets, with and without an initial path before the cycle. They check that a move excluded at the root can receive completed visits deeper in the graph, and that cancelling a request across a cycle returns exactly one visit. If several requests can overlap, the first such read builds a count per touched root slot from the open paths. Later requests, returns, and withdrawals maintain those counts until the next move. A search that drains each batch before reading the result needs no such index.

The core applies results in the order in which the driver delivers them. Given the same sequence of calls and responses, the search produces the same graph; a driver that needs reproducible runs delivers results in the order of their requests.

## Cost Model

Let `d` be the depth of the frontier, `t_step` the time to apply an action, and `t_clone` the time to copy a scratch state. Count each attempt to step an edge, including retries, and count the initial copy of the root among the state copies. With `E` edges and `S` clones, a packet costs

`E * t_step + S * t_clone`.

A [single visit](#single-visits) that stays on the direct route needs just one copy. General packet routing borrows the root and takes one copy per attempted edge because spill or another round of halving may need the parent state again. A Go state with a fixed board and a shared history copies in about 100 nanoseconds, `1%` to `2%` of the search time per request on 19 by 19 ([results](../../../archives/research/experiments-stage-3.md#replay-amortization)).

Without path rules, if every routed edge places at least one visit, no result is immediate, and the `k'` placed visits end at distinct leaves of depth `d`, then `d + k' - 1 <= E <= k' * d` and the general router uses `S = E` without the single-visit shortcut, while independent single visits on the direct route would cost `k' * (d * t_step + t_clone)`. The packet saves most when the paths share the upper plies, which a tracker produces when it sends several visits down the same strong edge. Two effects break these bounds: an edge whose subtree returns all its visits costs steps without placing any, and immediate results place visits without reaching depth `d`. Benchmarks measure state copies and path checks by wrapping the game state in `crates/bench/go/src/bin/profile.rs` alongside `StepReport::placed`. For 19 by 19 Go, where a step with capture and superko tracking may take on the order of a microsecond and depths reach thirty, the saving decides whether one thread can feed a device. It does: with evaluators of near zero cost that shape broad or deep trees, one search thread spends 13 to 24 µs per request within one tree at a budget of 20000 and 18 to 32 µs across 256 trees, under a quarter of the 133 µs per request that a small network takes at a batch of 256. Copies of the state take `1%` to `2%` of that time and path checks `4%` to `32%`, growing with the length of the game, so a state cache would save little ([results](../../../archives/research/experiments-stage-3.md#replay-amortization)).
