# Search with Rules

Implement `game::Game` for a position. For a first search, pass [`driver::Uniform`](../../src/driver.rs) to a driver. It gives each legal move equal weight and each player a zero leaf estimate. The game supplies terminal payoffs and chance probabilities.

For a custom batch evaluator, implement `driver::Evaluator`. [Take away](../../examples/take_away.rs) uses `Uniform::predict` to build each row in the legal action order of the [shared rules](../../examples/common/mod.rs). When a player can win in one move, the evaluator replaces the leaf value and supplies a [proof](interface.md#exact-evaluations). The search merges positions reached in different orders and proves that taking two of eight stones wins.

1. Create a `search::Search` for the position. Call `begin` with `search::Spec::halving(128)` for 128 visits with up to 16 candidates and Gumbel noise. Use `search::Spec::adaptive(128)` to derive the cap from the budget (25 here). Set `noise` to `Noise::Zero` for deterministic play.
2. Call `driver::single` for one tree, `lockstep` for a batch of trees, or `threaded` for several evaluators on one tree. If evaluators run at different speeds, `threaded_ready` [accepts the next available batch](runtime.md#threads). Timing can then affect the move. Use `lockstep_bounded` to cap the number of rows sent to a device per call. With several CPU evaluators, [`lockstep_parallel`](runtime.md#independent-groups) distributes independent groups of searches across workers. The [custom driver example](../../examples/requests.rs) calls `step`, submits out-of-order replies with [`resolve_batch`](runtime.md#batch-replies), monitors `pending_requests()` and withdraws one timed-out request with [`cancel_request(token)`](interface.md).
3. Read `outcome().played_action()` for play. For training, `outcome().training_targets()` returns the improved policy and its value together. When nature moves, supply the observed outcome to `advance`. Start the next search with `begin` and choose whether to keep visits.

## Inspect and Resume a Search

For [progress checks](runtime.md#progress-and-pause), use `single_until` to pause one search between batches or `lockstep_until` to pause trees independently in a shared batch. Inspect [`outcome().halving()`](interface.md#inspecting-sequential-halving) for its candidates, survivors, and phase quota. Resume with the same evaluator.

Use `config.node_limit = Some(50_000)` to cap the graph at 50,000 nodes including the root. A search that runs out of slots drains its requests and can return `StopReason::NodeLimit`. See [what counts toward the limit](graph.md#node-limit). After a large packet, [`release_scratch()`](runtime.md#code-shape) frees temporary buffers while preserving the graph and outstanding requests.

For progress reports, both rules and model searches expose `outcome().visits()` and `outcome().node_count()` in constant time. Use `outcome().visit_counts()` to read the counts per action without allocating a policy. Follow [`outcome().root_node().touched_edges()`](interface.md#inspecting-the-graph) to inspect visits in flight, backed-up returns, and alternate continuations.

## Choose the Allocation Rule

The default search tracks the improved policy below the root. In Rust, `config.interior = Interior::Regularized` uses a reverse-KL policy scaled by visits, width, and observed value range. It needs no exploration constant. The [paired tests](../design-evidence.md#algorithm-catalogue-checks) show how the choice depends on the evaluator.

For a rollout evaluator with uniform priors, try `search::Config { interior: Interior::Uct { c: 2.0 }, ..Config::default() }` and set `spec.root = RootPolicy::Interior` to use UCT at every decision. The exploration strength here matches the Othello comparison. Both [index rules](allocation.md#index-rules-by-water-filling) play the most visited root action by default.

For wide roots with weak priors, try `Spec::adaptive(budget)` or `candidates=None` in JAX. Strong priors can benefit from the default cap of 16 because it concentrates samples on the leading actions. See the [paired measurements](../design-evidence.md#when-to-adapt-the-candidate-count). In Rust, enable `config.stop_when_decided` when only the action matters. A certified early exit can change training targets.

For PUCT at the root, `config.lower_bound = Some(search::LowerBound::adaptive(budget))` derives the uncertainty penalty and visit threshold from the budget. `LowerBound::default()` keeps the fixed alternative. Both use per-node variance estimates. The [paired Othello results](../design-evidence.md#confidence-penalties-and-index-rules) favor different choices for UCT and PUCT.

## Wide Actions and Proofs

If the evaluator reorders a wide legal list, `Search::new_ordered` uses `Action: Ord` for faster validation and root exclusions. Games with expensive transitions can implement `Game::check_play` for [read-only path checks](interface.md).

For a large enumerable action set, `Config::progressive_widening` limits how many actions compete for visits below the root. Enable it when the early actions in prior order are useful candidates. The evaluator must still list them all. See [how the width grows](allocation.md#discrete-progressive-widening).

If your game supplies `utility_range`, sequential halving discards moves ruled out by proofs. When every remaining candidate has a known value, the search spends any unused budget on unresolved alternatives using the configured interior rule. This can reach a winning move outside the initial candidate set. See the [paired solver checks](../design-evidence.md#halving-with-proofs).

For proofs under repetition or history-dependent legality, pass `game::HistoryTree::new(state, (low, high))` to `Search::new`. Keep the full history in the state and use the wrapper's filtered moves in the evaluator. This [tree](bounds.md#bounds-over-the-legal-superset) keeps proofs separate at the cost of transposition sharing.
