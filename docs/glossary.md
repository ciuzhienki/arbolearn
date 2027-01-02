# Glossary

This glossary defines the terms that the design documents use in a specific sense, ordered alphabetically, and the abbreviations, ordered alphabetically.

## Terms

Afterstate
:   The state after a decision and before the response of nature; a chance node [@sutton2018reinforcement].

Allocator
:   A rule that turns a snapshot of a node, visits in flight, a packet size, and the support of the node into integer increments per edge.

Bound epoch
:   A store counter that increments whenever any node's bounds tighten, a bounded node is created, or a transposition links one, letting routing skip redundant bound recomputation and pruning checks on unchanged subtrees ([bounds](design/bounds.md#pruning-and-stopping)).

Capacity
:   The number of visits that an edge can accept from the current packet: zero while its child awaits evaluation, one when the child needs its first evaluation, unbounded otherwise.

Catch-up
:   Absorbing visits at an edge whose transposed child has more visits than the edge, without descending.

Certified evaluation
:   An exact evaluation supplied by a solver through `Search::resolve_exact` or `Evaluator::take_proof`, closing a node's value box and optionally recording its optimal move and proof length ([interface](design/interface.md#exact-evaluations)).

Clip-and-return
:   Clipping an allocation to the capacities of the edges and returning the excess to the parent: held, by default, or spilled first to the sibling edges that returned nothing.

Completed value
:   The value of an edge with visits, or `v_mix` for an edge without.

Edge statistics
:   Counts that belong to a parent and one of its edges, such as edge visits and in-flight visits.

Exact node
:   A node whose bounds have met, proven to have one value; it reports that value and absorbs the visits that reach it, as a terminal does.

Freezing
:   Leaving an exact child out of the target of the tracker while keeping its value in the comparison, so that absorbed visits never sharpen the improved policy toward it.

Generation
:   A counter of searches over one graph; tokens carry it, and results from an older generation are rejected.

Held visits
:   Visits clipped at a child awaiting evaluation, or returned by a new leaf beyond the one it takes, which stay counted in flight on every edge of their path until the request they met or made resolves, and return unplaced to the driver, which routes them again from the root; the default, `Spill::Root`.

Improved policy
:   The distribution `pi'` of Gumbel MuZero, `softmax(logits + sigma(q))` over completed values [@danihelka2022policy].

Latent handle
:   An opaque identifier owned by a learned-model evaluator and stored per predicted decision or chance node in `ModelSearch`, reclaimed through `take_released` and `into_handles` ([interface](design/interface.md#learned-models)).

Luck
:   The part of the variance of a value that nature adds, which no search removes and which is no error of the value ([estimation](design/estimation.md#variance-and-uncertainty)).

Markov key
:   A key such that equal keys imply equal futures; the condition for merging histories into one node.

Mixed value
:   `v_mix`, the blend of the evaluation of a node with the prior-weighted mean of its visited edges [@danihelka2022policy].

Node statistics
:   Data that belong to a state whatever path reached it: its evaluation, value, and bounds.

Noise
:   The part of the variance of one visit that more visits average away, from the evaluations and the moves tried ([estimation](design/estimation.md#variance-and-uncertainty)).

Packet
:   A number of visits routed together from the root in one step.

Path check
:   The answer that `try_play` gives when descent steps an edge on the current path: legal, illegal on this path, or a path-dependent terminal.

Path-dependence bit
:   A planned flag on a bound that depends on the history of the current path and must not tighten a shared node ([bounds](design/bounds.md#graph-history-interaction)).

Prior strength
:   The scaling factor `sigma` that weighs completed value estimates against the network prior: measured automatically from evaluator noise `s` in the default `Transform::Standardized`, or set by `c_visit` and `c_scale` in `Transform::Gumbel` ([parameters](parameters.md#prior-strength)).

Progressive widening
:   An optional interior-node rule (`Config::progressive_widening`) that restricts allocation to the first `max(k + f, 1 + floor(sqrt(n)))` available actions in decreasing prior order ([allocation](design/allocation.md#discrete-progressive-widening)).

Proof length
:   The number of moves to termination along the proving line of an exact node, used to prefer shorter wins and longer losses ([bounds](design/bounds.md#proof-length)).

Pruning
:   Removing a dominated edge from the support: `U_i(b) <= max_{a != b} L_i(a)` (keeping one tie-broken witness) in two-player constant-sum games, and strictly `U_i(b) < L_i(n)` in general-sum or multiplayer games ([bounds](design/bounds.md#pruning-and-stopping)).

Routing tree
:   The tree of paths that one packet traverses, which is a tree even on a graph.

Sequential halving
:   A fixed-budget algorithm for best-arm identification that halves the candidates in each phase [@karnin2013almost].

Simple regret
:   The loss of the recommended action relative to the best one, as opposed to cumulative regret, the summed loss of all simulations.

Snapshot
:   The values of a node before a packet arrives, which stay frozen while the packet is split; structural state such as pending children and in-flight counts is live.

Spill
:   Allocating the visits that the children of a node returned and did not hold again over its other edges, with the target renormalized over them; a root under sequential halving does not spill. Lateral spill, `Spill::Lateral`, spills clipped visits too.

Standardized transform
:   The default value transform `Transform::Standardized`, `sigma(q) = sqrt(max_b N(b)) * q / s`, which scales raw completed values by an online estimate `s` of single-evaluation noise ([estimation](design/estimation.md#normalization)).

Support
:   The edges of a node that may receive visits in the current route, after removing those excluded by bounds, by the root schedule, or by a path check.

Target tracker
:   An allocator that assigns visits so that counts approach a target distribution.

Water-filling
:   Assigning `k` units by one threshold over decreasing marginal scores, equivalent to `k` greedy steps.

## Abbreviations

DAG
:   Directed acyclic graph.

EFG
:   Extensive-form game.

FOSG
:   Factored-observation stochastic game [@kovarik2022rethinking].

FPU
:   First-play urgency, the value assigned to unvisited edges under PUCT.

GHI
:   Graph history interaction [@palay1985searching; @campbell1985graph].

GTP
:   Go Text Protocol, supported by the `bench` crate for external matches.

LCB
:   Lower confidence bound, optional move selection `Q - z * e` under PUCT or UCT.

MCGS
:   Monte Carlo graph search [@czech2021improving].

PUCT
:   Polynomial upper confidence bounds for trees, the index rule of AlphaZero [@rosin2011multi; @silver2018general].

UCT
:   Upper confidence bounds applied to trees [@kocsis2006bandit].
