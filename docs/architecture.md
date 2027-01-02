# Architecture

The Rust core uses the same decision, backup, and target calculations across learning and planning. [Training](design/details/learning-systems.md) can start with stored examples, [interaction](design/learning.md) with an environment, and [search](design/search-guide.md) with a position or a prediction. Callers provide the task and choose when to collect data, update weights, and run evaluation. The algorithm catalogue distinguishes published results, engine practice, and [project measurements](design-evidence.md#algorithm-catalogue-checks). The [verification plan](verification.md) covers tests and the [research register](open-questions.md) tracks remaining hypotheses.

## Learning and Planning

The [planning operations](design/details/planning-operators.md) separate proposing actions, predicting outcomes, assigning work, improving a policy, backing up values, and producing decisions or targets. A tree records one possible history of this process. A compact representation can replace it if the retained information suffices for the next update and all requested outputs.

The `learning` feature provides data handling, models, and evaluation. The `rl` feature includes `learning` and adds interaction, replay, and control. The `search` feature can stand alone. The default build includes all three for [learning with a planner](design/planning.md). The [shared utility types](../src/utility.rs) preserve fixed player coordinates across the boundary.

Every feature includes the [root module](../src/root.rs). A branch contains an action, a return in player coordinates, and a visit count. A rule turns eligible branches into `TrainingTargets`. [Fixed scores, complete expansions, and adaptive trees](design/equivalence.md) differ in how they obtain the evidence. They can use identical target logic without allocating a tree for a table lookup. [Generated actions](design/continuous.md) use proposal slots in place of global action IDs.

The diagram separates real steps from search simulations. Only real steps enter a trajectory. All paths can use the same independent evaluation seeds.

```mermaid
flowchart TD
    E[Environment] -->|observation| P[Policy]
    P -->|action| E
    P -. simulations .-> S[Search]
    S -->|visited branches| B[Root targets]
    V[Table or value model] --> B
    B -. action distribution .-> P
    S -. recommendation .-> P
    E -->|successor and reward| T[Transition]
    P -->|action and policy data| T
    T -->|ordered per environment| O[Trajectory]
    T -->|optional multi-step returns| R[Replay]
    O --> L[Learner]
    D[Examples] -->|borrowed batches| L
    L -->|frozen model| A[Evaluation]
    R --> L
    R -. stored observations .-> S
    B -. refreshed labels .-> L
    L -->|new policy snapshot| P
```

- [Interaction](../src/rl.rs) needs an observation and an action. An environment can keep private state and deal with external failures. The runner has separate random streams for each role. [Wrappers](../src/rl/wrappers.rs) transform observations, actions, or rewards and can keep a history of observations.
- [Control](../src/rl/control.rs) updates a table of values from legal actions. [Policy search](../src/rl/evolution.rs) can instead fit a small controller using the return from whole episodes.
- [Simulation](../src/rl/_simulator.rs) turns a reset and a transition function into an environment. [Linear predictors](../src/learning/linear.rs) can learn changes in continuous state from interaction. Use the same fitted step in a simulator for validation and in a decision tree for planning. A [controller comparison](../src/rl/_evaluation/_selection.rs) checks evaluation settings and can also choose a policy that acts directly.
- [Learning from search](design/planning.md) supports exact rules and recurrent predictions. A planner can act in the real task or [refresh targets from replay](../src/rl/training/_reanalysis.rs). A [finite model](../src/rl/mdp/_empirical.rs) can learn its transitions directly from observations.
- [Standard tasks](design/environments.md) run in process or through [persistent workers](design/distributed.md). The learner owns inference and updates. A finite model can serve as a simulator, a dynamic programming problem, and a [search table](design/device.md#search-a-table).
- [Neural learning](../crates/burn/src/lib.rs) is a separate Rust crate. Actor snapshots survive later updates. Device tensors remain outside the search and interaction protocols.

### Shared Operations

| Question | Rust Operation | What the Caller Supplies |
|---|---|---|
| Which branch gets more evidence? | [`alloc`](../src/alloc.rs) and the search driver | Admissible slots, existing visits and budget. Generated slots keep their identities even when actions repeat. |
| What flows back along an edge? | [`Backup::apply` and `Backup::then`](../src/utility.rs), [`Continuation`](../src/utility/_continuation.rs) | Reward, effective discount, and continuation in fixed player coordinates. A zero discount cuts the path. |
| How should these branches be valued? | [`BranchRule::write_values`](../src/root/_tree/sweep.rs) or [`BranchRule::evaluate_root`](../src/root/_tree/evaluation.rs) | One ordered expansion or measured branches, with separate selection and evaluation scores where applicable. |
| What should the actor do? | [`Selection`](../src/root/_selection.rs) | An existing distribution, an execution rule and, for sampling, a stream. Keep the executed action's probability for later corrections. |
| How do two frozen choices compare? | [`PairedSamples`](../src/root/_samples/paired.rs) | Scores from the same held-out rows or starts. The mean and standard error use within-pair differences. |
| What should a model learn? | [`TrainingTargets`](../src/root.rs) and [`Learner`](../src/learning.rs) | The labels, optimizer, and schedule. A learner can use a batch of labels without replaying any simulations. |

The complete expansion of a finite state can stream through these operations in action order. A sampled search can grow the support on demand. A graph can share states or handle cycles. Each engine owns the storage and traversal required for its evidence. Compare [the equivalence conditions](design/equivalence.md) before interchanging them.

A [halving root](../src/sampled/_schedule/halving/batch.rs) accepts an ordered stream of scores for the current proposals. An error or a length mismatch leaves the round unchanged. The caller still owns any work done while producing scores. [Training trials](design/tuning.md) and [controller comparisons](../src/rl/_evaluation/_halving.rs) reuse this allocation rule. They use the same paired readout even if the budget ends during a round.

### How Much Can Search Share?

| Relationship | Example | What the Shared Code Guarantees |
| --- | --- | --- |
| Same computation | [Class decision](../examples/classification.rs) or first maximum over complete depth-one returns | Identical scores, legal support, and order give the same choice. Changing the cost table changes the scores. |
| Same computation | [Nearest center](../src/learning/_kmeans.rs) and [first maximum](../src/root/_winner.rs) | The ranking uses negative squared distance. The reported cost is the positive square. Updating the centers is a separate learning step. |
| Same computation | [Supervised head or DQN](../crates/burn/src/_inference/policy.rs) and one-step decisions | A frozen snapshot extracts legal scores in observation order and delegates to the same rule. Class logits rank actions. Off-policy value targets need scores in payoff units. |
| Shared operation | [Feature scaling](../src/learning/_standardizer.rs) and [continuous action targets](../src/root/_moments.rs) | Uniform mass on each training row gives the same coordinate means and population deviations. One pass over a new batch of observations cannot change a frozen transform. |
| Same objective | [Categorical regression](../src/learning/linear/_classification.rs) and uniform-prior policy distillation | Class-specific blocks of features yield the same logits and penalty. The compact solver avoids expanding every feature block. |
| Same objective | [Joint supervision](../crates/burn/src/supervised.rs) and [policy and value fitting](../crates/burn/src/planning/_batch.rs) | With all actions legal, matched labels, and equal weights, one categorical head and one value head share projections and loss. [Tests](../crates/burn/src/supervised/tests/heads.rs) check three Adam steps. |
| Shared operation | [Validation](../src/learning/_data.rs) and a sampled root | The branch mean and observation count agree. Independence and generalization still depend on the dataset. |
| Scheduling | [WorkRoot](design/computation.md) chooses which job to run | The scheduler accounts for measured work and observed improvement. It requires a comparable reward across decisions. |

Encoders, tensor operations, automatic differentiation, and Adam belong to the learner or its backend. A [checkpoint](../crates/burn/src/_checkpoint.rs) captures model and optimizer state. Save the [batch cursor](../src/learning/_order/cursor.rs) with it to recover sampling order and counts. The caller also saves schedule state and the environment. See the [capability register](progress.md) for measured limits.

### Where Extensions Belong

Keep branch statistics, allocation, backup and policy targets in `arbolearn` when the operations have the same meaning for several callers. A controller comparison can [expose its returns as branches](design/equivalence.md) without retaining a search tree. It needs only the `rl` feature.

[Integer sampling](../crates/sampling/src/lib.rs) accepts a source of uniform words. The main generator implements that interface. A posterior plan lists the distinct scores that the caller must obtain before finishing a draw. The sampling library has no model or environment dependency.

[Finite transition tables](../crates/mdp/src/lib.rs) own the branching laws and the [synchronous solver](../crates/mdp/src/solve.rs). The [environment adapter](../src/rl/mdp.rs) owns the current state. An [internal library](../crates/numerics/src/lib.rs) shares the exact arithmetic, reduction of chance outcomes and stable choice of maxima with the rest of the workspace. This keeps the solver independent of search without copying its numerical fallbacks.

The [finite MDP extension](../src/rl/mdp/_lookahead.rs) expands the complete chance law and reuses solutions across states and depths. A fixed point or an exact policy evaluation needs its own stopping rule. [CEM](../src/rl/evolution/_learning.rs) fits the moments of a proposal. [PPO](../crates/burn/src/ppo.rs) updates a differentiable policy. Both can consume search targets through the [training interface](design/learning.md#fit-a-learner-to-search-labels). Their optimization steps carry no visit counts.

Backend code belongs in [`arbolearn-device`](../crates/device/src/lib.rs) and [`arbolearn-burn`](../crates/burn/src/lib.rs). The [environment suite](../crates/envs/src/lib.rs) provides reusable tasks. Reproduction recipes and workload-specific interventions live in [examples](../examples) or [experiments](../crates/bench/compare). The [JAX reference](../research/jax/README.md) implements batched search independently for numerical checks and performance comparisons. The Rust libraries run without this package or the [timing driver](../crates/device/bench/regression.py).

The [validation crate](../crates/validation/src/lib.rs) adds a statistical decision about replacing one frozen controller with another. Its assumptions concern the distribution of independent trials. Search visits can share a leaf, reuse an estimate, or adapt to earlier results. Conflating these observations would invalidate the test. Attach this extension to [evaluation reports](performance/validation.md), keeping it out of the search loop. Task-specific diagnostics and training choices stay in examples.

## Problem

Given a position, a model of the environment, and a budget of visits, the search must return three things: an action with low simple regret for the player to move, an improved policy that a learner can imitate, and a value estimate. The root decision is a pure exploration problem, in which only the final recommendation counts, whereas the classic tree policy minimizes cumulative regret, as if every simulation were played for real [@kocsis2006bandit; @tolpin2012mcts; @feldman2014simple]. Much of the design follows from taking this mismatch seriously.

The graph engine `search::Search` supports turn-based games of perfect information, enumerable chance outcomes, multiple players, learned models, transpositions, and exact solving. Use [HistoryTree](design/bounds.md#bounds-over-the-legal-superset) for proofs that depend on the path. The [sampled Rust engine](design/sampled.md) handles hidden information, simultaneous moves, indexed actions, and continuous proposals. It stores statistics by acting player and information set.

## Formal Model

We model the search space as a rooted graph whose nodes are equivalence classes of histories, which is how the extensive-form game becomes a graph once transpositions are merged [@kuhn1953extensive; @kovarik2022rethinking; @czech2021improving]. A node has one of three kinds:

- `Decision(i)`: Player `i` chooses an edge.
- `Chance(p)`: Nature draws an outcome from a known distribution `p`; this node is an afterstate in the sense of @sutton2018reinforcement and @antonoglou2022planning.
- `Terminal(u)`: The game ends with the utility vector `u`.

An edge may carry a reward vector and a discount in `[0, 1]`, when the game declares rewards. Utilities live in `R^N`, in the coordinates of the players rather than of the player to move; the two-player zero-sum case stores one coordinate. Two histories may share a node only if a user-declared key says that their futures are identical, that is, if the key is a Markov state. The [model](design/model.md) document defines these objects and the boundary between the library and an environment.

## Principles

1. Allocation replaces selection. A search step routes a packet of `k` visits from the root and splits it at every node, instead of descending once per visit. The case `k = 1` is the classic loop.
2. Evaluations, estimates, and proofs are separate data. The network output of a node never changes, its value estimate is recomputed from its children, and its bounds only tighten.
3. The core performs no input or output. It emits evaluation requests and accepts responses; batching, threads, and devices belong to drivers.
4. Capabilities cost next to nothing when unused. A game without chance, keys, or bounds pays a predictable branch where each would act, and no statistics per edge for them.
5. Every constant appears in the [parameter ledger](parameters.md), with the reason it cannot be derived. The default search keeps one tuned number, `m`, the number of root candidates; it weighs its values against the prior by an estimate of the noise of the evaluator rather than by the constants `c_visit` and `c_scale` of Gumbel MuZero, which the option `Transform::Gumbel` keeps.

## Layers

The diagram shows how a search step flows through the layers, from the request of the driver to the environment and back.

```mermaid
flowchart TD
    D[Driver] -->|budget k| R[Root policy]
    R -->|packet| A[Allocation]
    A -->|edge increments| S[Store]
    S -->|step, key| E[Environment]
    A -->|requests| D
    D -->|evaluations| X[Estimation]
    X -->|values| S
    B[Bounds] -->|caps| A
    X --> B
```

**Model.** The model layer fixes what a node, an edge, a value, and an action are, and how an environment answers an expansion: at once, for terminal, illegal, or transposed children, or later, through an evaluation request. Path-dependent rules such as superko are answered on the path, not stored on the shared node ([model](design/model.md)).

**Store.** Nodes and edges live in an arena with 32-bit indices. Nodes keep actions in prior order, share a single weight for a uniform policy, and add statistics as edges are touched. Consecutive touches from the first action need no lookup table. A transposition table maps keys to nodes. Reuse across moves copies the reachable part of the graph into a fresh arena ([graph](design/graph.md)).

**Estimation.** A node value is defined from its own evaluation and the values of its children weighted by edge visits, which equals the running mean on a tree and stays sound on a graph; backups recompute it on their path from all visited children [@czech2021improving; @katago-graphsearch]. Chance nodes weight children by their probabilities, unvisited edges take a completed value instead of a first-play constant [@danihelka2022policy], and optional second-moment tracking separates estimation noise from chance luck ([estimation](design/estimation.md)).

**Bounds.** One interval algebra covers win-loss solving, score bounds, chance nodes, and games of `N` players; its operations are idempotent, so they remain sound on a graph [@winands2008solver; @cazenave2011score; @ballard1983minimax] ([bounds](design/bounds.md)).

**Allocation.** An allocator turns a frozen snapshot of a node, the visits in flight, a packet size, and the support of the node into integer increments. Target trackers, index rules solved by water-filling, and root schedules all implement it [@grill2020monte; @danihelka2022policy; @karnin2013almost]. Visits that an edge cannot take, because its child awaits evaluation, are held in flight on their path and return to the root instead of colliding, so the frontier of the graph sets the batch size ([allocation](design/allocation.md)).

**Root.** The root chooses between sequential halving with Gumbel sampling, when the budget is known, and the interior rule otherwise; it decides when to stop and returns a record from which training code reads its targets without search constants [@karnin2013almost; @danihelka2022policy] ([root](design/root.md)).

**Runtime.** The core is a deterministic state machine for one tree. Drivers batch requests across trees, within a tree, or both, and pipeline them against the device; one tree runs on one thread, because the shared-tree parallelism of the literature adds contention and nondeterminism that a device-bound search does not need [@enzenberger2010lockfree; @segal2010scalability] ([runtime](design/runtime.md)).

## Tasks and Interface

The same core serves self-play, arenas, matches, analysis, solving, and planning; [tasks](design/tasks.md) classifies them and states what each needs, and [interface](design/interface.md) gives the traits, the inputs of a search, and the drivers that serve them.

## Documentation Map

| Document | Scope |
|---|---|
| [Learning](design/learning.md) | Environments, policies, trajectories, replay, evaluation, and optional Burn models |
| [Shared backups](design/equivalence.md) | When a value update, a recorded trajectory, and a tree give the same return |
| [Learning with a planner](design/planning.md) | Model interfaces, simulation, and refreshing targets from replay |
| [Standard environments](design/environments.md) | Native tasks, runtime selection, finite models, and the optional Gymnasium bridge |
| [Parallel training](design/distributed.md) | Environment workers, fault recovery, and synchronous data parallel learning |
| [Standard benchmarks](performance/standard.md) | Seeded task scores, worker checks, and device timings |
| [Learning experiments](performance/learning.md) | Seeded control and self-play checks with separate evaluation data |
| [Planning experiments](performance/planning.md) | Controller selection, search schedules, and frozen or refreshed teachers |
| [Search guide](design/search-guide.md) | Running, inspecting, and tuning a rules search |
| [Model](design/model.md) | Scope, node kinds, vector utilities, Markov keys, and path rules |
| [Graph store](design/graph.md) | Arena layout, compact edges, transposition table, and reuse compaction |
| [Estimation](design/estimation.md) | Child-recomputed backups, chance expectations, `v_mix`, normalization, and variance |
| [Bounds](design/bounds.md) | Interval algebra, pruning, absorption, proof lengths, and exact evaluations |
| [Allocation](design/allocation.md) | Packet semantics, target trackers, PUCT and UCT water-filling, spill, and widening |
| [Root](design/root.md) | Sequential halving, Gumbel noise, stopping rules, training targets, and reuse |
| [Runtime](design/runtime.md) | State-machine protocol, drivers, threading model, and learned-model handles |
| [Rust device search](design/device.md) | Tables, Rust transition functions, CPU and CUDA kernels, and integration with learning |
| [JAX search reference](design/accelerator.md) | JAX arrays, recurrent predictions, chance afterstates, and the comparison with Rust |
| [Rust and JAX from Python](performance/tables.md) | Precision, agreement, and latency when returning batched results to the host |
| [Tasks](design/tasks.md) | Eight task profiles and their driver and root configurations |
| [Interface](design/interface.md) | Public Rust traits, search lifecycle, exact proofs, and `ModelSearch` |
| [Bounds algebra](design/details/bounds-algebra.md) | Derivation of multi-player, constant-sum, and discounted box bounds |
| [Routing](design/details/routing.md) | Pseudocode for `step`, `route`, `expand`, `resolve`, catch-up, and cost model |
| [Water-filling](design/details/water-filling.md) | Derivation of monotone marginal allocation, threshold search, and halving schedule |
| [Parameter ledger](parameters.md) | Every kept, optional, structural, internal, and removed constant |
| [Open questions](open-questions.md) | Active hypotheses, deferred ideas, and links to settled experiments |
| [Verification](verification.md) | Exact test oracles, statistical protocols, and benchmark commands |
| [Implementation stages](staging.md) | Stage-by-stage milestones and exit-gate status |
| [Glossary](glossary.md) | Domain terminology and abbreviations |
| [References](references.bib) | Bibliography verified against `Crossref`, `arXiv`, or Semantic Scholar |
| [Style guides](style/general.md) | Repository conventions and formal [writing rules](style/writing.md) |

The [experiment archive](../archives/research/) records the measurements behind these decisions. The design documents describe the current interfaces.
