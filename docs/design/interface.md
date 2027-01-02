# Interface

The [rules example](../../examples/take_away.rs) and [model example](../../examples/learned.rs) show the two entry points for the same [search tasks](tasks.md).

## Game

A game state lists legal actions, plays one, and reports the end.

```rust
pub trait Game: Clone {
    type Action: Copy + Eq + Debug;
    type Utility: Utility;
    const REWARDS: bool = false;
    fn to_move(&self) -> Player;
    fn legal_actions(&self, out: &mut Vec<Self::Action>);
    fn play(&mut self, action: Self::Action);
    fn try_play(&mut self, action: Self::Action) -> Step<Self::Utility> { self.play(action); Step::Legal }
    fn check_play(&self, action: Self::Action) -> Step<Self::Utility> { self.clone().try_play(action) }
    fn outcome(&self) -> Option<Self::Utility>;
    fn reward(&self, action: Self::Action) -> (Self::Utility, f64) { (Self::Utility::zero(), 1.0) }
    fn chance_outcomes(&self, out: &mut Vec<(Self::Action, f64)>) -> bool { false }
    fn key(&self) -> Option<u128> { None }
    fn utility_range(&self) -> Option<(Self::Utility, Self::Utility)> { None }
    fn constant_sum(&self) -> Option<f64> { None }
}

pub trait Utility: Copy + Debug + PartialEq {
    const PLAYERS: Player;
    fn zero() -> Self;
    fn of(&self, p: Player) -> f64;
    fn from_coordinates(f: impl Fn(Player) -> f64) -> Self;
    fn fixed_sum() -> Option<f64> { None }
    fn plus_scaled(self, other: Self, weight: f64) -> Self;
    fn scaled(self, weight: f64) -> Self;
}
```

- `legal_actions` appends each action once, in a stable order. Terminals have no actions. Only decision states need `to_move`.
- [Utilities](model.md#values-in-player-coordinates) stay in player coordinates. `ZeroSum` stores player 0's return and negates it for player 1. `GeneralSum<N>` stores 1 to 255 coordinates, including the single coordinate of a solitaire game.
- A [Markov key](model.md#markov-keys-and-path-dependent-rules) enables [transpositions](graph.md). Use an exact identifier or a 128-bit hash. Equal keys must admit the same actions before history checks.
- For repetition or superko, `try_play` checks the real history. Only `Legal` changes the state. `Illegal` and `Terminal(u)` apply on this path. The check must end every cycle. Leave `utility_range` unset when these answers are possible.
- `check_play` gives the same answer as `try_play` for a listed action without changing the state. The default tries the move on a copy. The root and `HistoryTree` use it to filter candidates. For example, [Go](../../crates/bench/go/src/go.rs) checks the resulting board hash and compares the stones on a match. A game without path rules can return `Step::Legal` for every listed move.
- `utility_range` enables [proofs](bounds.md). The two corners must enclose every terminal value and edge return. `constant_sum` can [narrow intervals](details/bounds-algebra.md#constant-sum) when the sum is fixed across outcomes.
- Set `REWARDS` to read `reward` before each action, including chance outcomes. An edge returns `r + g * V(child)` for a discount `g` in `[0, 1]`. With rewards the search uses a constant sum only when the utility type fixes it at zero.
- `chance_outcomes` supplies the actions of nature and finite nonnegative weights. The search normalizes them and [tracks their probabilities](estimation.md#chance-nodes). A [learned model](#learned-models) predicts these outcomes.

## One Search

A `Search` owns the graph of one game and runs one search at a time on its root.

| Input of `begin` | Values | Notes |
|---|---|---|
| Budget | Visits, or none | The visits this search adds, or under `Extend` the visits below the root, inherited ones included |
| Root policy | `Halving { candidates }` or `Interior` | `Spec::halving(n)` caps the candidate count at 16. `Spec::adaptive(n)` derives it from the budget. `Interior` applies the interior rule at the root and also accepts an open budget. |
| Root noise | `Drawn` or `Zero` | Gumbel variables from the seeded generator |
| Statistics | `Reset`, `Keep`, or `Extend` | Evaluations always survive; `Extend` keeps statistics and counts the visits below the root toward the budget |
| Root constraints | `exclude`, a list of actions to avoid | Restrict the root support |

`Config` holds settings that belong to a search object across calls to `begin`:

| Field | Default | Effect |
|---|---|---|
| `seed` | `0` | Seed for Gumbel root noise and deterministic tie-breaking |
| `shuffle_equal_priors` | `false` | Permute [equal stored decision priors](graph.md) once per new node, including the root. Chance keeps the original tie order. This option is independent of `Noise::Zero`. |
| `node_limit` | `None` | [Maximum number of nodes](graph.md#node-limit), including the root and outstanding predictions. Zero leaves space for the root. |
| `interior` | `Interior::Tracking` | Improved-policy tracking, `Interior::Regularized` for [reverse KL](details/water-filling.md#regularized-policy), or PUCT and UCT [index rules](allocation.md#index-rules-by-water-filling) |
| `transform` | `Transform::Standardized` | Completed-value transform: noise-standardized (default) or `Transform::Gumbel` ([normalization](estimation.md#normalization)) |
| `sigma` | `Sigma::default()` | `c_visit = 50` and `c_scale = 0.1`, read only when `transform` is `Transform::Gumbel` |
| `progressive_widening` | `false` | Restrict interior decisions to a [growing prefix](allocation.md#discrete-progressive-widening) in prior order |
| `stop_when_decided` | `false` | [Stop on a fixed choice](root.md#stopping) for UCT and PUCT leaders, a single halving candidate, a certified terminal pair or worst-case Gumbel score separation. Requires proof bounds off. With `lower_bound`, only UCT and PUCT roots can stop early, and every rival must fall short of the minimum visit share even with all remaining visits. |
| `afterstates` | `false` | Ask a rules evaluator for a chance estimate with the weight of one visit |
| `variance` | `false` | Track per-node noise and luck second moments ([variance](estimation.md#variance-and-uncertainty)) |
| `lower_bound` | `None` | Rank eligible actions by `Q - level * error` at PUCT or UCT roots. `LowerBound::adaptive(n)` derives the level and minimum visit share from the budget. Both fixed and adaptive bounds enable `variance`. |
| `spill` | `Spill::Root` | Return clipped visits held on their path to the root (default), or `Spill::Lateral` to spill them to siblings |

A negative `c`, or any non-finite `c`, `fpu`, or virtual loss makes `begin` return `Error::InvalidExploration`. The same error applies to non-finite confidence parameters (`level` and `share`) for index rules and non-finite `sigma` parameters (`c_visit` and `c_scale`) under `Transform::Gumbel`. Standardized search ignores `sigma`.

## Lifecycle

The diagram shows the state transitions of one `Search` or `ModelSearch` across `begin`, `step`, `resolve`, `cancel`, and `advance`.

```mermaid
stateDiagram-v2
    [*] --> Drained: new
    Drained --> Running: begin
    Running --> Waiting: step (requests pending)
    Waiting --> Running: resolve
    Running --> Finished: budget, node limit, solved, or decided
    Waiting --> Finished: final resolve
    Running --> Drained: cancel
    Waiting --> Drained: cancel
    Finished --> Drained: advance or begin
    Drained --> Drained: advance
```

```rust
impl<G: Game> Search<G> {
    pub fn new(root: G, config: Config) -> Self;
    pub fn begin(&mut self, spec: Spec<G::Action>) -> Result<(), Error>;
    pub fn step(&mut self, k: u32, requests: &mut Vec<Request<G>>) -> StepReport;
    pub fn resolve(&mut self, token: Token, evaluation: Evaluation<'_, G::Action, G::Utility>) -> Result<(), Error>;
    pub fn resolve_batch(&mut self, replies: &[Reply<Evaluation<'_, G::Action, G::Utility>>]) -> Result<(), BatchError>;
    pub fn resolve_exact(&mut self, token: Token, evaluation: Evaluation<'_, G::Action, G::Utility>, proof: &Proof<G::Action>) -> Result<(), Error>;
    pub fn outcome(&self) -> Outcome<'_, G>;
    pub fn pending_requests(&self) -> usize;
    pub fn cancel_request(&mut self, token: Token) -> Result<(), Error>;
    pub fn cancel(&mut self);
    pub fn release_scratch(&mut self);
    pub fn advance(&mut self, action: G::Action) -> Result<(), Error>;
}
```

- `begin` and `advance` require a drained search with no outstanding visits or requests.
- `step` attempts up to `k` visits and appends requests. It reports the number placed and returns `Running`, `Waiting` for results, or `Finished` with a reason.
- Use `Evaluated::as_evaluation()` to borrow the actions and priors of an owned row for `resolve`, `resolve_batch`, or `resolve_exact`. The [request example](../../examples/requests.rs) resolves replies in reverse order and rejects a late reply after reusing its slot.
- `resolve` accepts a finite value and one finite prior per action in any order. Negative weights become zero. A zero total gives a uniform prior. At chance nodes it reads only the value.
- [`resolve_batch`](runtime.md#batch-replies) accepts a slice of `(token, evaluation)` pairs. If a row fails, the call returns `BatchError { index, error }` and leaves every request open for correction.
- With `Action: Ord`, `Search::new_ordered` speeds up checks on long lists of actions in a different order. It can also search large exclusion lists by binary search. By default both constructors preserve the supplied order for tied priors. Matching lists in the same order takes one pass.
- The root action set must match `legal_actions`. Further down the tree, the evaluator supplies that list to [avoid generating it twice](../../archives/research/experiments-stage-6.md#diagnosis). Drivers check it in debug builds.
- `outcome` reports the played action, legal principal variation, and [training targets](root.md#training-targets). `evaluation()` is the raw estimate, `value()` the backed-up value, and `policy_value()` the estimate under the improved policy. Use `training_targets()` when you need both `improved_policy()` and `policy_value()`. It returns `TrainingTargets { policy, value }` after pruning and normalizing once. The terminal target has an empty policy and the final utilities. `bounds_for` and `action_bounds` give intervals by player. `Config::variance` enables [noise, luck, and standard errors](estimation.md#variance-and-uncertainty). `action_visits(a)` returns 64-bit completed and newly placed counts. The corresponding `ActionStats` fields saturate at `u32::MAX`.
- `pending_requests()` counts evaluator inputs in constant time, including a root evaluation. That request costs no visit, so `in_flight()` stays zero while only the root is pending.
- A rejected response leaves its request open for correction. Use `cancel_request(token)` to withdraw a timed-out row, release its holds and return its visit to the budget. Other tokens stay valid. A retry gets a new token even when it reuses the path slot.
- `cancel()` withdraws every outstanding request and starts a new generation. A response from the old generation returns `StaleToken`. A previously completed or individually withdrawn request in the current generation returns `UnknownToken`.
- `advance` retains the chosen subtree. Nature supplies the action at a chance root. The policy gives the outcome probabilities.

In constant time, `outcome().visits()` gives the 64-bit totals `(completed, added)` below the root and `outcome().node_count()` counts retained nodes. Completed visits include retained statistics. Added visits include pending requests and decrease on cancellation. `outcome().visit_counts()` iterates over `(action, completed, added)` in stored order without building the policy.

### Inspecting Sequential Halving

Call `outcome().halving()` to borrow the root schedule. The view is absent before the draw, for an empty shortlist at the draw and on chance or interior roots. A completed search keeps its view until `begin` or `advance`. Reading the view needs no allocation and never advances a phase.

- `candidates()` walks the initial draw in root order. `survivors()` lists the current shortlist in unspecified order. Use `survivor_count()` to read its length in constant time.
- `schedule()` lists planned round widths and cumulative new visits per move. A partial round can fund fewer actions than the length of the shortlist. Proofs can shrink that list between eliminations.
- `phase_index()` starts at zero. Routing moves to the next phase only after outstanding requests drain. `quota()` gives the current cumulative limit per move, including pending visits. It returns `None` for an empty schedule or after the scheduled rounds.

The shortlist controls allocation. [The playing rule](root.md#the-played-action) compares completed new visits across the original candidates, with scores breaking ties. The [training target](root.md#training-targets) can still favor an eliminated action.

### Inspecting the Graph

For a diagnostic view of alternate lines, start at `outcome().root_node()`. Each `NodeView` borrows the search. Its `edges()` iterator reads actions in prior order, with their probabilities, full completed visit counts, and optional children. The iterator neither clones states nor computes the policy. On a wide node, `touched_edges()` visits just the edges with statistics slots in order of first touch. A reset or cancellation can leave a slot with zero completed visits. A solver can certify an untouched move even when it has no statistics slot.

To inspect one action, `node.edge(action)` scans the actions and reads statistics only for the matching edge. To page through a large node, read `edge_count()` and use `edge_at(index)` for any zero-based position in stored order. Both take constant time. Evaluating a node can change that order. The size of `touched_edges()` is `touched_count()`.

- `node.pending()` distinguishes a live evaluation request from an unissued or cancelled one. `edge.in_flight()` includes visits held behind a request. Use `search.pending_requests()` for the number of evaluations owed.
- `node.evaluation()` gives the raw prediction. `node.value()` gives the current estimate in player coordinates before incoming rewards and discounts. A node awaiting evaluation has neither.
- `edge.value()` gives the backed-up return to the parent, including rewards and discounts. A zero discount can prove an edge while its child remains open.
- Nodes and edges both expose `bounds_for(player)` and `proof()`. The proof length on an edge counts the moves remaining after taking it.

A node's `visits()` counts completed outgoing visits. Parents can [catch up](details/routing.md#catch-up) to a shared child without descending through it again. Use `id()` to detect shared nodes and cycles within one borrowed graph. Advancing the root can change these identifiers. The iterator includes masked actions and actions that other histories allow. Use `principal_variation()` for a continuation checked against the root history.

To compare alternatives, call `variation(action, max_plies)` on the outcome. The limit includes the first move. The method returns `None` for an excluded, unknown, or illegal root move. A chance root can show a line for each outcome even though it recommends no move. Later decisions follow the most visited legal edge unless a solver certified a move. The [implementation](../../src/search/_outcome/_variation.rs) ranks alternatives only when history rules reject the leading edge. Use `variations` to visit several lines in stored order. It scans the root once and plays only the lines you read.

```rust
let out = search.outcome();
for (action, line) in out.variations(6).take(3) {
    println!("After {action:?}, the line is {line:?}");
}
```

## Requests and Evaluators

A `Request` owns the state to evaluate and a token unique to the request. Drivers call the evaluator with a cleared output buffer.

```rust
pub trait Evaluator<G: Game> {
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<G::Action, G::Utility>>);
    fn take_proof(&mut self, index: usize) -> Option<Proof<G::Action>> { None }
}
```

Append one `Evaluated` per input in batch order, with its value, actions, and priors.

### Exact Evaluations

With `Game::utility_range` and history-independent rules, a solver can call `resolve_exact` or implement `Evaluator::take_proof` as in [Take away](../../examples/take_away.rs). After checking the output count, all rules drivers call it once per row in batch order on the evaluator thread. Return `None` for ordinary estimates. The principal variation includes the solver's move even if no visits reached its child.

- Supply `Proof::decision(action, length)` for an optimal action together with all actions and priors. Excluding that move lets the search compare the others. The played action and training policy respect the exclusion. The root value and proof still describe the unrestricted position.
- Supply `Proof::chance(length)` for an exact expectation with `Config::afterstates`. Count moves to the end, taking the longest branch at chance nodes.
- Set `proof.luck` to the variance of each player's return under proven play. Empty means zero.

The search checks the [bounds](bounds.md#the-capability), any active constant sum, membership of the move in the supplied actions, a positive length, and finite nonnegative variances. It trusts the solver to establish each player's value under every tie break. `Error::InvalidProof` leaves the request open. Cancel outstanding requests before restarting a failed driver.

### Learned Models

`arbolearn::model::ModelSearch<H, A, U>` searches a tree of predictions. The evaluator owns the latent states, `H` identifies one of them, `A` is an action or chance outcome, and `U` is the same player utility vector as in a rules search. The caller performs initial inference and passes its result to `ModelSearch::new`. The search uses the same `Config`, `Spec<A>`, and result view as a rules search.

For a wide action space with `A: Ord`, call `ModelSearch::new_ordered` instead. Both constructors reject duplicate actions at the root and on later predictions, including chance outcomes with zero weight. The default equality check compares every pair in a valid list. The ordered check takes one pass for strictly increasing actions and sorts a temporary copy otherwise. Validation preserves the input order. Optional permutation follows validation and normalization.

| Prediction | Contents | Search Behavior |
|---|---|---|
| `Decision` | Handle, player, value, distinct actions, and priors | Allocate by the configured policy |
| `Chance` | Handle, afterstate value, and distinct outcomes with finite nonnegative weights of positive total mass | Normalize the weights and blend the estimate as one visit, regardless of `Config::afterstates` |
| `Terminal` | Utility vector | End this line without making a proof |

`step` appends a request for each new transition. Its `state` is an `Input { parent, action }`. For each input, `model::Evaluator::evaluate` returns a `Transition { reward, discount, child }` in batch order. The child is a prediction, and the incoming edge contributes `reward + discount * V(child)`. The discount must be finite and in `[0, 1]`. A zero discount removes the future value from that edge. Only a terminal prediction ends a line. A model has no Markov keys or utility range, so it never merges or proves predictions.

A custom driver calls `resolve(token, &transition)` or `resolve_batch` on a slice of `(token, &transition)` pairs. On rejection, all supplied handles remain with the caller, including those for valid rows of a rejected batch.

After an evaluator error in a standard driver, call `cancel` on affected searches with outstanding requests before retrying. Successful resolutions survive cancellation. The drivers queue handles from rejected and skipped outputs for `take_released`, including outputs of later batches already in flight. In `lockstep` each search collects its own results and the first participating search collects any surplus.

For a slot pool, give each decision or chance prediction a separate slot and make handles cheap to clone. Calling `advance` retains the chosen subtree and queues the discarded handles for `take_released`. When a move lacks a prediction, the parent remains live until the next root request resolves. That request costs no visit and ignores the incoming reward for the new root. At the end, `into_handles` returns all uncollected handles, including a pending parent. Wait for cancelled device work to finish reading a slot before recycling it. The [example](../../examples/learned.rs) uses a small value as the handle and needs no pool.

## Drivers

Rules and model searches share these drivers, available in `arbolearn::driver` and `arbolearn::model` respectively. Each requires a drained search and accepts a stop callback. A normal stop drains outstanding batches.

| Driver | Serves | Loop |
|---|---|---|
| `lockstep` | Self-play, arena, batch analysis, planning | A packet of up to `k` visits per unfinished search per round; one evaluator call per round. `k = 1` is the sequential algorithm, a small `k > 1` the hybrid for few games per device |
| `lockstep_bounded` | Across trees with a device capacity limit | Same packets as `lockstep`, with up to `max_rows` inputs per call. Zero selects one row |
| `lockstep_until` | Per-tree [progress checks](runtime.md#progress-and-pause) | Same row limit as `lockstep_bounded`. Pause trees independently between rounds |
| `lockstep_parallel` | Independent groups on multiple cores | Give each worker up to `group_size` adjacent searches and one evaluator. A free worker takes the next group |
| `single` | Match, analysis, solving, benchmark | Packets of `k` from one search until a step places nothing, then evaluate |
| `single_until` | [Progress and pause](runtime.md#progress-and-pause) | Same batches as `single`, with read-only access to the outcome before each round |
| `threaded` | Match and analysis with several evaluators | Batches as in `single`, one per evaluator thread while the visits in flight stay within the packet limit; the oldest batch resolves first |
| `threaded_ready` | Evaluators with unequal latency | Same limits as `threaded`. Resolve in completion order and let each free worker take another packet |

An arena can group searches by the model of the player to move and call `lockstep` for each group. For example, `lockstep_bounded(&mut trees, &mut network, 4, 128, || false)` routes up to four visits per tree and submits batches of at most 128 inputs. A packet can span calls. A partial batch at the end of the round runs before the next stop check. When computing one row independently of its neighbors, the evaluator sees the same input sequence and the search returns the same result for every limit.

For CPU batch analysis with four evaluators, `lockstep_parallel(&mut trees, &mut workers, 1, 8, || false)` assigns up to eight trees to each free worker. The third argument is the visit packet per tree, the fourth counts trees. With one visit per tree each evaluator receives at most eight states per call. A larger packet can produce more than eight requests. Use the same handle space across all recurrent workers.

Use `threaded` when reproducibility matters for one tree. With `threaded_ready` the order of completed results and the assignment of batches to evaluators can change even for the same seed. All workers for a model search must share the same handle space.

On an error in a later batch, earlier accepted results stand. Cancel searches that still have pending requests before retrying. Surplus handles from a model evaluator belong to the first search in the failing batch.
