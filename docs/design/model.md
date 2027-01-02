# Model

This document defines the objects that the search operates on and the contract between the library and an environment. Each section follows the same order: the convention, our critique, the alternatives, the decision, and the parameters that the decision adds or removes.

## Scope of the Model

The graph search covers turn-based games of perfect information, chance events with enumerable outcomes, games of `N` players with general-sum utilities, and learned models whose states are opaque handles. The [sampled Rust engine](sampled.md) has its own statistics and contracts for the following cases.

| Class | Sampled Search | Limits |
|---|---|---|
| Simultaneous moves | Players draw independently with `EXP3-IX` and commit jointly | No general equilibrium guarantee [@lisy2013convergence] |
| Imperfect information | Draw a fresh world at the root and share action statistics within each player's information sets [@cowling2012information] | Solving public belief states requires different methods [@brown2020combining; @schmid2023student] |
| Large or continuous chance | Draw one outcome in the rules engine | Fresh information keys can prevent revisits [@couetoux2011continuous] |
| Very many moves | Generate a finite set by index, with optional widening | Continuous actions must map to a discrete set for indexed search. Training on a sampled policy can require correction [@hubert2021learning] |

## Nodes as Classes of Histories

**Convention.** A node holds a game state, and the search structure is a tree.

**Critique.** A tree indexes histories, not states. When two move orders reach the same position, the tree searches it twice; when a rule depends on history, as superko does, the state alone does not determine the future. The two failures pull in opposite directions, and a design that names neither cannot handle both [@childs2008transpositions; @kishimoto2004general].

**Decision.** A node is an equivalence class of histories. The environment may declare a key; two histories with equal keys share a node, and the key must be a Markov state: equal keys must imply equal legal actions, equal transition distributions, equal rewards, and equal player to move. Without a key, the class of a history is the history itself, and the graph is a tree. `[published]` @kovarik2022rethinking show that unrolling a factored-observation stochastic game yields an extensive-form game, which is the same relation between states and histories.

**Parameters.** None.

## Node Kinds and Afterstates

**Convention.** An edge combines the choice of a player with the response of nature, as in `step(state, action) -> next_state`.

**Critique.** Folding chance into the edge hides the point at which the decision ends and nature begins. The search then cannot weight outcomes by their probabilities, and a learned model cannot predict the value of the position before the dice fall [@antonoglou2022planning].

**Decision.** Three node kinds:

- `Decision(i)`: Player `i` chooses among the edges.
- `Chance(p)`: Nature chooses among the edges with the distribution `p`, which a rules engine knows and a learned model predicts; the node is an afterstate [@sutton2018reinforcement].
- `Terminal(u)`: The game ended with the utility vector `u`.

A deterministic game never creates a chance node and pays one predictable branch per expansion and per backup step for them, which the profile of 19 by 19 Go could not tell from noise. `[published]` Stochastic MuZero uses the same alternation of decision nodes and chance nodes, with learned chance codes [@antonoglou2022planning].

**Parameters.** None. The outcome distribution comes from the environment.

## Values in Player Coordinates

**Convention.** A value is a scalar from the perspective of the player to move, negated at every change of turn; `mctx` encodes the negation as a discount of `-1` and termination as a discount of `0` [@danihelka2022policy].

**Critique.** Negation works only when utilities live on a line through the origin, that is, for two players with zero sum. With three players, a change of turn is a change of coordinates, not a sign. Overloading the discount also conflates three things: time preference, perspective, and termination; a solver cannot tell a proven terminal from a heavily discounted estimate.

**Alternatives.** Vector backups in the style of `max^n` [@luckhardt1986algorithmic; @sturtevant2008analysis]; the paranoid reduction, which turns `N` players into two [@sturtevant2000pruning]; best-reply search [@schadd2011best].

**Decision.** Values are vectors in `R^N` in the coordinates of the players. A decision node of player `i` reads coordinate `i` when it allocates visits; nothing is negated. A value type with `N = 2` and zero sum stores one coordinate and derives the other, so the common case costs one float. The discount lies in `[0, 1]`, and termination is a node kind. `[published]` @sturtevant2008analysis shows that UCT with vector values outperforms `max^n` and paranoid search in several multiplayer games.

**Parameters.** None.

## Actions and Their Two Identities

**Convention.** An action is an index into the output of the policy network, and every node has an array as wide as that output [@danihelka2022policy].

**Critique.** A dense array wastes memory when legal moves are few compared with the action space, and it cannot hold sampled or structured actions. The search needs only to tell the edges of one node apart.

**Decision.** An action is a value of a user type that is `Copy`. The search addresses edges by their local index within a node. Any mapping between actions and global indices of a policy network head lives inside the evaluator rather than on `Game`. Edges are stored in order of decreasing prior, with ties kept in the order in which the environment listed the actions, so that progressive widening takes a prefix and every tie-break is deterministic [@coulom2007computing; @chaslot2008progressive]; the candidate set of the Gumbel root comes from perturbed logits and is not a prefix ([root](root.md#sequential-halving-at-the-root)). `[published]` Sampled MuZero searches over a sampled local action set in the same way [@hubert2021learning], but it corrects the policy target for the sampling, which this design does not; a game whose actions cannot all be listed is outside the graph search (see the scope table). For large enumerable sets, the search stores all actions and priors at evaluation and adds statistics as it touches edges. [Discrete progressive widening](allocation.md#discrete-progressive-widening) can restrict allocation to a growing prefix below the root.

**Parameters.** None.

## Markov Keys and Path-Dependent Rules

**Convention.** A transposition key is the Zobrist hash of the board and the player to move [@zobrist1970new].

**Critique.** Under positional superko, legality depends on every board seen before, so a board key is not a Markov state; a full-history key is Markov but prevents all transpositions. This is the graph history interaction problem: a value or proof computed under one path is reused under another path for which it is false [@palay1985searching; @campbell1985graph; @kishimoto2004general].

**Alternatives.** Separate nodes per distinct history near repetitions [@breuker2001solution]; tag proofs that depend on the path and refuse to share them [@kishimoto2004general]; a key that includes recent history, with cycles detected along the current path `[engine]` [@katago-graphsearch].

**Decision.** The environment declares a key for the Markov core of a position, such as board, player to move, simple ko point, and consecutive passes. A node stores the legal actions of that core, which is a superset of the actions legal on any particular path, and the evaluator masks its priors by this superset, not by the rules of one path. During descent, the search steps a scratch state that carries the real history, and every step of an edge, new or expanded, is a path check with three answers:

- Legal: The visits proceed.
- Illegal on this path: The edge leaves the support of this route; the shared node does not change.
- Path-dependent terminal `u`: The visits end with utility `u` on this path, as a draw by repetition does, and no shared node is created.

In the full design, a bound that depends on a path answer carries a planned [path-dependence bit](bounds.md#graph-history-interaction) and never tightens the shared node; until that bit is implemented, games with path rules leave `utility_range` unset ([bounds](bounds.md#the-capability)). Values are not protected in the same way: the value of a shared node mixes visits from paths on which different edges were legal. We accept this approximation provisionally. On 9 by 9 Go under positional superko, at 800 visits with random playouts, the engine with keys won `49.3%` of 1200 games against the same engine without keys in stage 3 (`46.6%` to `52.1%`, [results](../../archives/research/experiments-stage-3.md#path-dependent-values)), and `48.8%` of 400 games in stage 5 (`43.6%` to `53.9%`, [results](../../archives/research/experiments-stage-5.md#path-dependent-values)), leaving the [question](../open-questions.md#path-dependent-values) open. KataGo avoids it instead with a history-sensitive key [@katago-graphsearch]; that alternative remains open to a game author. Othello has no repetitions, so its key is the whole state and every path check answers legal.

**Parameters.** None. The choice of what the key contains belongs to the game author.

## The Environment Boundary

**Convention.** The search calls `step` and `evaluate` itself, one leaf at a time.

**Critique.** A search that calls the network cannot batch across trees, cannot pipeline, and cannot serve a learned model, in which the step itself runs on the device. The two kinds of environment differ in when the identity of a child becomes known: a rules engine knows it at once, whereas a learned model knows it only after the device has run.

**Decision.** A rules engine answers three calls: `try_play` plays an action on the scratch state and reports that it was legal, illegal on the current path, or a path-dependent terminal, and a game that declares rewards gives the reward and discount of the edge from the state before it; `classify` says whether a state is terminal, a chance node with its outcomes and probabilities, or a decision node with its player; and the evaluator scores the states that the core requests. The [routing](details/routing.md#environment-calls) derivation lists the answers. Expanding an edge gives one of two results:

- `Immediate(child)`: The child is terminal, already present under its key, or a chance node whose outcomes the rules engine lists; no evaluation is needed.
- `Pending(request)`: The child needs an evaluation; the request carries what the evaluator needs, a state for a rules engine, or a parent handle and an action for a learned model.

At a decision node, an evaluation returns the value vector and a list of actions paired with priors. The rules root already lists its actions so the caller can inspect or play one before evaluation. Other decision nodes receive their actions with the evaluation. The rules engine lists chance outcomes, and the evaluator can supply an afterstate value. A [learned model](interface.md#learned-models) supplies the node kind, its value, and the predicted actions or chance distribution. Recurrent inference also supplies the reward and discount for the incoming edge. Predicted terminals have no actions.

**Parameters.** None.

## Capabilities

The game declares optional capabilities through methods and constants. The search keeps optional data in separate arrays. A learned model always supplies edge rewards and discounts, and its chance predictions always include an afterstate value.

| Capability | Unlocks | Cost When Absent |
|---|---|---|
| Markov key | Transpositions ([graph](graph.md)) | No table, tree semantics |
| Exact terminals and utility range | Bounds and solving ([bounds](bounds.md)) | No bound fields |
| Chance outcomes | Chance nodes ([estimation](estimation.md#chance-nodes)) | One predictable branch per expansion and per backup step |
| Path check in `try_play` | Superko and repetition rules | Stepping cannot fail |
| Rewards and discounts | Utilities paid along the way, discounting | No reward or discount fields on edges |
| Afterstate value | Blending a prior estimate into chance values | Renormalized mean of visited outcomes |

## Symmetry

Board games such as Go and Othello are invariant under the dihedral group of order eight. Engines exploit this at evaluation time, by transforming the input and averaging or sampling [@silver2017mastering; @wu2019accelerating], which is the business of the evaluator. Merging symmetric positions in the graph would need a group element on every edge and orbit merging at symmetric nodes; we record it as a hypothesis in the [open questions](../open-questions.md#symmetric-quotient-graph) and keep it out of the first design.
