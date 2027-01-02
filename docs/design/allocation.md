# Allocation

This document replaces the selection phase of Monte Carlo tree search with the allocation of visit packets. It explains why a search step should not descend once per visit, defines the allocator that every node policy implements, and specifies what happens to visits that cannot be placed. The derivations are in [water-filling](details/water-filling.md) and [routing](details/routing.md).

## One Leaf per Iteration

**Convention.** Each iteration descends from the root to one leaf, evaluates it, and backs up the result before the next iteration starts [@kocsis2006bandit; @browne2012survey].

**Critique.** The convention comes from bandits with immediate feedback and from rollouts that cost microseconds. A neural evaluator wants dozens of leaves at once, and the fixes that engines use to obtain them each add a constant or a bias:

- Virtual loss pretends that pending visits lost, which repels later descents through a pessimistic `Q`; its weight interacts with the value scale and the exploration constant [@chaslot2008parallel; @segal2010scalability].
- Collision handling caps how often a batch may re-select a pending leaf, with thresholds such as `max_collision_events` and `max_collision_visits` `[engine]` (Leela Chess Zero).
- Root contention appears when many threads traverse the same top plies [@enzenberger2010lockfree].

Bandit theory shows that full adaptivity is not necessary. In batched bandits, a number of batches that grows like `log log T` suffices for near-optimal minimax regret, although regret bounds that depend on the instance need about `log T` batches [@perchet2016batched; @gao2019batched]. Keeping `Q` unchanged while counting unobserved visits removes the bias of virtual loss in sequential parallel search [@liu2020watch; @cazenave2022batch].

**Alternatives.** Virtual loss and its variants; WU-UCT, which counts in-flight visits in the exploration term only [@liu2020watch]; virtual mean, which pretends that pending visits return the current mean [@cazenave2022batch]; recursive distribution of a batch of visits over edges, as in the `lc3` design of Leela Chess Zero `[engine]`.

**Decision.** A search step routes a packet of `k` visits. At each node an allocator splits the visits that arrive among the edges, and each edge forwards its share to its child. A visit stops at an edge whose child needs an evaluation, at a terminal or exact child, or at an edge that absorbs it by catching up with a transposed child ([routing](details/routing.md)). With `k = 1` and no visits in flight, a packet is one descent of the classic loop. Packets of up to a thirty-second of the budget played optimal moves in Othello endgames as often as single visits, and larger ones did not with sharp priors ([packet size](#packet-size)).

**Parameters.** Removed: the virtual loss weight and collision caps. The packet size is `1` when a driver batches across trees; within one tree, drivers cap the visits in flight at a thirty-second of the budget, a [structural constant](../parameters.md#structural-constants) that the experiment below fixed.

## The Allocator

An allocator maps four inputs to integer increments, one per edge of the support, that sum to exactly `k` unless the support is empty or a root schedule caps the phase:

1. A snapshot of the node: Its completed edge visits, value estimates, priors, and bounds before the packet arrived.
2. The visits in flight on each edge, from earlier packets and from earlier edges of this packet.
3. The packet size `k`.
4. The support of the node, the edges that may still receive visits ([support and capacities](#support-and-capacities)).

The allocator does not see capacities: a rules engine learns whether an unexpanded edge needs an evaluation only when it steps the state, so routing clips the allocation afterward ([routing](details/routing.md#route)).

Three families implement this signature, and each node kind uses one of them.

| Family | Instances | Used At |
|---|---|---|
| Target tracker | Gumbel improved policy [@danihelka2022policy], regularized policy [@grill2020monte], outcome probabilities | Decision and chance nodes |
| Index rule by water-filling | PUCT [@silver2018general], UCT [@kocsis2006bandit] | Decision nodes, as baselines |
| Root schedule | Sequential halving [@karnin2013almost] | The root |

A target tracker computes a distribution `pi` over the support and assigns increments by largest deficit against the target counts `pi * (n_total + k)`, where `n` counts completed and in-flight visits and `n_total` sums it over the support; the scale of `sigma` uses the largest completed count over the support. With `k = 1` it is the interior rule of Gumbel MuZero, `argmax pi(a) - n(a) / (1 + sum n)`, which resembles the D-tracking rule of @garivier2016optimal without its forced exploration. For `k > 1` the tracker is a quota rule at the end-of-packet total and does not equal `k` sequential steps, even for a fixed `pi` (see the [three-edge counterexample](../../src/alloc/_tracker.rs) in `a_packet_differs_from_sequential_steps`). An index rule assigns each unit to the edge with the largest index; with a frozen snapshot, the `k` greedy assignments equal one threshold search, which we call water-filling ([water-filling](details/water-filling.md)). A root schedule fixes the counts of a whole phase in advance ([root](root.md#sequential-halving-at-the-root)).

## Packet Semantics

**Decision.** Within a packet, two kinds of state behave differently:

- Values are frozen: Value estimates, the completed value `v_mix`, the scale of the Gumbel transform, and the parent count of an index rule keep their pre-packet values while the packet is routed. Only results change them, when they return.
- Structure is live: Pending children, in-flight counts, held visits included, and new nodes take effect at once, so a second route that reaches the same node within the packet sees them and cannot issue a duplicate request.

Edges are processed in their static order, decreasing prior with ties in the order of the environment, so a packet that reaches a shared node through two parents produces the same requests in every run. `[hypothesis]`

**Rationale.** In-flight visits carry no information about values, so they should change where the search looks next but not what it believes; this is the principle of WU-UCT [@liu2020watch], which applies it one visit at a time. Freezing values makes the allocation at a node a single solve whose result does not depend on the order in which that node considers its edges.

**Gap to the sequential loop.** Sequential search would update values and the parent count after every visit. For index rules the growing parent count rescales the exploration term against `Q`; for trackers the end-of-packet quota differs from stepwise deficits.

### Packet Size

The gap was measured as the rate of optimal moves in Othello endgames with 14 empty squares, whose moves an exact solver classifies, at budgets `N` of 64, 256, and 1024, against packets of `k = 1` at the same budget ([verification](../verification.md#endgame-accuracy), [results](../../archives/research/experiments-stage-2.md#packet-gap)). A first run on 400 positions, with spill, could not resolve the bound of its rule from noise; a confirmation on 1600 fresh positions decided the limit.

- Sharp priors, from a heuristic: The rate falls steadily with `k / N`. At `N = 256` packets of a sixteenth of the budget lost 1.5 points (p = 0.028) and an eighth lost 2.9 points; at `N = 1024`, an eighth lost 2.9 points. Packets of up to a thirty-second lost at most 0.9 points, never significantly.
- Flat priors, from random rollouts: Larger packets played better, by up to 9.7 points at `N = 1024`. Visits that a packet spreads over edges with frozen values add the breadth that sequential tracking lacks with a flat target.

An [ARM64 replay](../../archives/research/experiments-followup.md#packet-size-on-1600-positions) compared both configurations on the same 1,600 positions. Under today's defaults, standardized values and spill to the root, a thirty-second passed all six settings with hit changes from −0.9 to +0.9 percentage points. A sixteenth lost 1.5 points at 1,024 visits with sharp priors (`p = 0.022`). Under the historical Gumbel transform and lateral spill, a thirty-second lost 1.7 points in that setting (`p = 0.040`), and only a sixty-fourth passed. This differs from the archived stage-two run. Two settings changed between the paired configurations, so neither change alone explains the difference.

Drivers retain the default limit of a thirty-second of the budget, or of the visits of the root when reuse kept more, and at least one (`Search::packet_limit`). Under the historical combination, try a smaller packet. The evidence covers one game with CPU evaluators. At a self-play budget of 800, 25 visits can be in flight, so self-play batches across trees.

## Target Trackers

The default decision allocator tracks the improved policy of Gumbel MuZero:

`pi'(a) = softmax(logits(a) + sigma(q(a)))`, with `sigma(q) = sqrt(max_b N(b)) * q / s`,

where `q` is the completed value of the edge for the player to move, `s` an estimate of the noise of one evaluation, and `N` counts completed visits only ([estimation](estimation.md#unvisited-edges)); the option `Transform::Gumbel` uses `sigma(q) = (c_visit + max_b N(b)) * c_scale * q` on values that each node rescales, as Gumbel MuZero does ([normalization](estimation.md#normalization)). @danihelka2022policy prove that the root action of their procedure improves on the prior when the values are correct; at interior nodes, tracking `pi'` is their heuristic, which we adopt. @grill2020monte show, for one node with fixed values, that the visit distribution of PUCT approximately tracks the solution `pi_bar` of a policy optimization regularized by `KL(pi_theta || y)`; tracking `pi_bar` directly is the second instance of this family.

The store keeps priors, not logits, so the tracker computes the unnormalized weight `w(a) = prior(a) * exp(sigma(q(a)) - s_max)` for every edge of the support, where `s_max` is the largest `sigma(q)` over the support, including the shared value of unvisited edges, so that no weight overflows when visits are many; which equals `softmax(logits + sigma(q))` up to normalization for edges with a positive prior; `q` is the normalized completed value. Edges without completed visits all share `q(v_mix)`, so their weights are their priors times one factor, and the tracker computes the exponential function only for edges with completed visits. Edges with visits in flight but none completed share that factor but have their own deficits, so the tracker handles them one by one. The remaining edges, untouched by any visit, form one block of known prior mass; because they are sorted by prior and their first marginals are therefore in decreasing order, a packet of `k` visits can only reach the first `k` untouched edges of the support. The cost of an allocation grows with the visited edges plus `k`, not with the branching factor, which matters in Go with about 250 legal moves. For `k = 1` a scan finds the largest deficit. The shortcut and the full computation pick the same visits except at exact ties, which they may break differently because they sum the normalizer in different orders; each is deterministic on its own.

In Rust, [`Interior::Regularized`](details/water-filling.md#regularized-policy) tracks the reverse-KL target. The same sparse allocation handles visits in flight, exclusion, and widening. Its [accuracy relative to tracking](../design-evidence.md#algorithm-catalogue-checks) depends on the evaluator.

At a chance node the target is the outcome distribution `p` itself. The allocator uses probability deficits without sampling noise. [Exact packet checks](../design-evidence.md#algorithm-catalogue-checks) compare counts and weighted estimates with integer arithmetic. A small budget can still leave important outcomes unvisited. The effects on move quality and estimation error are [separate questions](../open-questions.md#deficit-tracking-at-chance-nodes).

## Index Rules by Water-Filling

PUCT and UCT use raw values for the player to move. With [bounds](bounds.md) enabled, the search clamps each value to its proof interval. Without bounds, an edge can combine a cached terminal with [different results on other histories](details/routing.md#path-dependent-terminals). Both rules use that combined value and treat the edge as unvisited after a statistics reset. With values and the parent count frozen, the score of an edge can only decrease or stay constant as it receives more visits. Greedy assignment of `k` units therefore selects the `k` largest marginal scores. The [water-filling derivation](details/water-filling.md) covers the tournament, threshold search, and tie rule.

`Interior::Puct` follows `medit`. It adds `c * sqrt(parent) * prior / (1 + n)` to each value and values an unvisited action at the parent value less `fpu * sqrt(visited prior)`. The comparison uses `c = 1.25` and `fpu = 0.2`.

`Interior::Uct` assigns an infinite score to an action with no visits even when its prior or exploration strength is zero. Otherwise it adds `c * sqrt(ln(parent) / n)`. Both rules count pending visits in `n` and `parent`. The parent includes one evaluation. UCT uses the parent value while the first result is pending. The [reference tests](../../src/search/_baselines.rs) compare both rules with independent sequential searches on tic-tac-toe and Othello. The [test-only sampler](../design-evidence.md#interior-selection-and-unvisited-actions) for the regularized policy `pi_bar` lost to PUCT on two static Othello sets. On two new static sets, [tracking that policy](../design-evidence.md#replication-and-regularized-tracking) recovered 29 and 25 optimal moves against sampling but still trailed default tracking.

## Support and Capacities

**Problem.** A packet of `j` visits that reaches an edge whose child awaits evaluation can place none of them, and one that reaches an unevaluated child can place only one, since a second request for the same state would be wasted. Engines call this a collision and cap it with constants `[engine]`. A design without such constants must say where the other visits go.

**Decision.** Edges fall into three classes for the current packet:

| Class | Edges | Treatment |
|---|---|---|
| Excluded | Illegal on the current path, dominated by bounds, eliminated by sequential halving | Removed from the support before allocation; a tracker renormalizes its target over the rest |
| Capped | Child awaiting evaluation (cap 0); child needing its first evaluation, or evaluated but not yet visited after a reset (cap 1) | Allocated as if uncapped, then clipped; the excess returns to the parent |
| Open | Expanded child, terminal child, exact child, transposed child | Uncapped |

Clipped visits are held: they stay counted in flight on every edge of their path until the request they met or made resolves, and return unplaced through every ancestor to the driver, which routes them once more from the root ([runtime](runtime.md#drivers)). The counts on their path turn that route away from the line at the shallowest node whose other edges are close, as the batches of Leela Chess Zero `[engine]` and of virtual mean [@cazenave2022batch] turn away from a collision. Sequential search, by contrast, discards a visit that selects a leaf still being evaluated. Visits that an edge returns for other reasons, such as an edge that turns out illegal on this path, spill to the sibling edges that returned nothing in this step: the node allocates them again with its target renormalized over those edges, until a round places nothing, and what remains returns to the parent, which spills or returns it in turn. A root under sequential halving does not spill, because its quotas fix the visits of each candidate in a phase. Visits in flight, held ones included, lower the deficit of their edge, so an edge whose target share is large takes the next packets only until its count in flight covers that share, and later routes turn to other edges. Exclusion must remove an edge from the support rather than cap it, because an excluded edge never returns, and a capped deficit would claim visits on every packet forever. A node with an empty support returns everything; a root with an empty support ends the search and records why.

The batch that one tree can fill is therefore the number of distinct leaves that its targets point to, not a constant: a broad target fills a large batch, and a concentrated one, such as a forced line, fills a batch of one. A driver that wants a full batch calls `step` again with the remainder until a call places nothing, then waits for results ([runtime](runtime.md#drivers)); each call starts at the root, so a narrow tree degrades toward the cost of sequential descent. Batching across trees does not have this limit. Spill can route too many visits to rare outcomes. Chance nodes allocate by outcome probability and must not spill.

**Lateral spill.** Until the sixth stage, clipped visits spilled to the siblings as well, and only visits actually pending counted in flight, so an edge whose target share was large kept claiming the next packets until its result returned. Lateral spill fills larger batches from one tree: in Othello endgames at a budget of 1024 it raised the mean batch by 14 % to 250 %, more for larger packets, and changed the rate of optimal moves by -0.5 to +2.0 points, never significantly ([results](../../archives/research/experiments-stage-2.md#lateral-spill)). With several batches in flight in Go with a network, however, a later packet followed the frozen values of the first down the same line, collided at its leaves, and spilled about a tenth of its visits to siblings of low prior deep in that line; the library lost to `medit` at equal time, 41.5 % of 200 games, and with clipped visits held it won 58.5 % of 200 in a sequential test ([results](../../archives/research/experiments-stage-6.md#sequential-test-of-design-b)). On the Othello endgames, holding played optimal moves as often as lateral spill or more in 22 of 24 settings of packet size, batches in flight, and rule below the root, but its batches are smaller with large packets, by up to 11 % at packets of 16, 22 % at 32, and 32 % at 64, since it no longer fills a batch with the siblings of leaves already requested ([results](../../archives/research/experiments-stage-6.md#design-b-at-larger-packets)). Holding is now the default. Callers that need the largest batches from one tree with one batch in flight can select `Spill::Lateral`.

### Discrete Progressive Widening

Set `Config::progressive_widening` to restrict each allocation at an interior decision to the first `max(k + f, 1 + floor(sqrt(n)))` available actions in decreasing prior order. Here `n` counts completed visits on outgoing edges, including retained visits. A reset restarts the square-root term at one, even with cached children.

The packet needs room for the `k` visits to allocate and the `f` visits already in flight, including held visits. This part of the width can shrink when results arrive. Without it, even uniform priors can force a whole packet to collide at one pending leaf. An illegal, pruned, or blocked action frees a place on the next allocation, so spill can reach later actions. The tracker normalizes over the admitted actions, while PUCT uses the stored priors.

The option is off by default. It limits the number of edges competing for visits. It still requires every legal action and prior at evaluation. Root selection and training targets retain the full root support. Chance nodes still account for all outcomes. The solver still uses the declared range for unexplored actions, including those beyond the prefix. The [performance question](../open-questions.md#discrete-progressive-widening) remains open.

## Descending from the Root

**Convention.** Every simulation starts at the root.

**Critique.** On deep lines, every descent re-scores the siblings of every ancestor to reach the same subtree, and parallel workers contend for the top plies. Depth-first UCT avoids this by staying in a subtree while its index exceeds a threshold from the parent [@yoshizoe2011scalable]; best-first minimax search follows the principal variation [@korf1996best].

**Decision.** A packet visits each node of its routing tree once, however many of its visits pass through, so the cost of reaching the frontier grows with the number of distinct edges routed, not with `k` times the depth. This captures the locality of depth-first UCT without its thresholds. The search still starts every packet at the root, because a backup deep in the graph can change the best line at the top.

## Expanding One Child

**Convention.** Rollout-based search adds one node per simulation; neural search evaluates a leaf once and stores priors for all of its children [@coulom2007efficient; @silver2017mastering].

**Critique.** Allocating a child node for every legal action wastes memory, because most edges are never visited. Storing priors without values forces a first-play value for unvisited edges [@gelly2006exploration; @wang2007modifications], which Gumbel completion replaces [@danihelka2022policy]. Evaluating all children of a node at once, as Descent does [@cohensolal2020learning], removes first-play values but multiplies evaluations by the branching factor.

**Decision.** An evaluation stores priors on the edges of the node; a child node is allocated when its edge first receives a visit. Unvisited edges take completed values. Whether a packet that brings several visits to a newly evaluated node should expand several of its children at once, letting the batch decide the width, is an [open question](../open-questions.md#width-from-surplus-budget).

## Parameters

| Constant | Status | Reference |
|---|---|---|
| Virtual loss weight | Removed by packet semantics | [ledger](../parameters.md#removed-constants) |
| Collision caps | Removed by clip-and-return | [ledger](../parameters.md#removed-constants) |
| `visits_before_expansion` | Removed; every first visit evaluates | [ledger](../parameters.md#removed-constants) |
| `c_visit`, `c_scale` | Kept for the option `Transform::Gumbel`; the default transform has none | [ledger](../parameters.md#prior-strength) |
| `c` of PUCT and UCT | Caller-supplied exploration strength | [ledger](../parameters.md#constants-of-optional-features) |
