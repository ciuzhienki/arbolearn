# Learning with a Planner

Use search to choose an action, to teach a policy, or both. The real environment owns its state and decides which action actually happened. The planner needs a way to predict alternatives. A recorded observation can become the root of a new search even after the simulator has gone away.

See [the shared backup and its limits](equivalence.md) for the exact relation between a temporal-difference target, one-step inference, and a tree. For whole plans, [specify what has to agree](details/planning-operators.md). A different execution order can preserve a chosen move and still change the policy or value learned from it.

## Pick the Smallest Interface

| Available Information | Rust Interface | Example |
|---|---|---|
| Actions and real rewards | `rl::Env` and `rl::Policy` | [Learn from interaction](learning.md) |
| Recorded actions under a different policy | `rl::ActionEvaluator` | [Recompute returns](../../examples/return_targets.rs) |
| Action scores without simulation | `rl::control::ValuePolicy` | [Choose the same root rule for a table or a tree](equivalence.md#choose-one-rule-for-the-root) |
| Exact dynamics with a deadline | `Mdp::countdown` or `RolloutPlan` | [Preserve a known path](continuous.md#preserve-a-known-path) |
| Fixed action scores | `rl::planning::ActionValues` | [Use a table as a terminal model](../../src/rl/planning/_values.rs) |
| A compiled graph with frozen values | `ValuePolicy::new(&model, rule)` | [Read all observed actions from the graph](details/planning-examples.md#score-a-finite-model) |
| One prediction for each legal action | `rl::planning::OneStep` | [Control with hidden velocities](../../examples/cart_pole_model/hidden.rs) |
| A deterministic step and a scalar estimate | `rl::planning::Deterministic` | [Compare a complete first step with a tree](../../examples/delivery.rs) or [use a Q table](details/planning-examples.md#use-a-table-for-the-continuation) |
| Exact rules and a copy of the position | `game::Game` and `driver::Evaluator` | [Self-play](../../examples/self_play.rs) |
| Recorded continuous observations and discrete actions | `linear::Linear` and `Deterministic` | [CartPole with fitted dynamics](../../examples/cart_pole_model.rs) |
| An action scorer or another planner inside a rules search | [`GameLeaves`](../../src/rl/planning/_game_leaves.rs) | [Score each live decision](#use-a-learned-score-at-each-decision) |
| A teacher that already returns search targets | `Nested` | [Evaluate a leaf with another planner](#use-another-search-at-the-leaves) |
| A searched tree with a fixed set of visits | `ModelOutcome::revalue` | [Change the decisions in a tree](#evaluate-the-same-tree-again) |
| A prediction at the root and a model for each next step | `rl::planning::Model` and `Planner::recurrent` | [Learn dynamics from transitions](../../examples/model_based.rs) |
| A Rust `Model` with indexed actions and fresh observations | `arbolearn_device::ModelPlanner` | [Use the same model for fixed-width search](device.md#use-an-existing-rust-model) |
| Learned linear dynamics for each discrete action | `arbolearn_device::Recurrent::from_affine` | [Fit a model for CPU and CUDA](device.md#fit-affine-dynamics) |
| A finite transition table and predictions | `FiniteModel` or `arbolearn_device::Table` | [Independent CPU or CUDA trees](device.md) |
| Large or continuous controls and a stochastic simulator | `SampledPlanner` | [Widen actions and outcomes](continuous.md) |
| Legal actions with a categorical actor and known dynamics | `Enumerated` | [Compare sampling and full enumeration](../performance/budget/dispatch.md) |
| Generated controls with deterministic dynamics | `Candidates` and `Planner::proposed` | [Use the existing recurrent search](continuous.md#separate-drawing-visiting-and-teaching) |
| Beliefs, simultaneous moves, or generated actions | `sampled::Game` | [Information sets and proposals](sampled.md) |

The default [core crate](../../Cargo.toml) includes two independent features. Select just `rl` for control or just `search` for planning. Enable both to connect a planner to a runner. All configurations expose `rng` and `utility`. The core has no third-party dependencies.

```toml
[dependencies]
arbolearn = { git = "https://github.com/ciuzhienki/arbolearn.git", default-features = false, features = ["rl"] }
arbolearn-burn = { git = "https://github.com/ciuzhienki/arbolearn.git", default-features = false, features = ["cpu"] }
```

This configuration supports DQN, PPO, and `PolicyValue::indexed` with Burn. Use `cuda` in place of `cpu` for a CUDA learner. Add `search` to the Burn features to train and evaluate encoded games. The default Burn features are `cpu` and `search`. Cargo combines features across dependencies, so check the feature graph of the application when also using the device crate.

## Use Search as a Teacher

```mermaid
flowchart LR
    E[Environment] -->|one real step| R[Replay]
    R -->|observations and seeds| P[Planner]
    P -->|simulated actions| M[Rules or model]
    M -->|predictions| P
    P -->|policy and value targets| L[Learner]
    R -->|recorded actions and rewards| L
    L -->|frozen estimates| M
    L -->|policy for collection| E
```

A [`Planner`](../../src/rl/planning.rs) implements the policy interfaces for game positions. For a [recurrent model](../../src/rl/planning/_model.rs), pass `&mut planner.recurrent()` to the same runner. Both produce a recommendation plus `TrainingTargets`. The improved distribution and its expected value belong together. A recommended action can differ from the most likely action under that distribution. `with_target(Target::Recommended)` teaches exactly that action. `with_rule(rule)` [computes a new distribution](equivalence.md#choose-one-rule-for-the-root) using the evidence from the same tree.

[`Target::Prior(update)`](../../src/root/_tree/target.rs) or `with_rule(update)` adjusts the prior over valued slots at the root. A sampled planner starts from visit frequencies. A fixed menu starts from proposal weights. For interior backups use [`with_tree_policy(TreeReadout::regularized(update))`](../../src/rl/planning/_tree.rs). It updates visited decisions and keeps chance transitions intact. The [same reader](root.md#reuse-one-decision) works for games, recurrent models, and fixed menus. Replay conditions on the physical move while training keeps distinct proposal slots.

Choose how to play separately from what to teach. `Play::Recommended` executes the search recommendation. `Play::Mode` picks the first maximum of the teacher distribution. Both record probability one for the chosen action, even when the teacher gives it less mass. `Play::Improved` samples the distribution and reports the probability of the draw. These probabilities condition on the realized search, including its noise.

For a dense row with distinct actions, call [`play.draw_slot(recommended, weights, rng)`](../../src/rl/planning/_collection.rs) to get the slot and its behavior probability together. `play.slot_probability(played, weights, slot)` queries the same rule after play. Retain the original row when collecting data for off-policy learning. For a menu with repeated proposals, use `play.probability` with the mapping to physical actions. A sampled action collects the mass of every matching proposal.

A direct call to `act` or `act_batch` can fail after a simulation has already used randomness. The game, recurrent, fixed-menu, and sampled planners [stage the draws](../../src/rl/planning/_streams.rs) until every decision succeeds. If one row fails, all caller streams keep their original positions. You can retry with the same seeds. Restore any state changed by your model or simulator first. The [retry tests](../../src/rl/planning/_tests/_streams.rs) check the resulting decisions and the next state of every stream.

To inspect a batch before choosing a label, call `planner.recurrent().inspect(roots, |observation, outcome| ...)` with the same `(seed, &observation)` inputs as `reanalyze`. Read visited edges, their `backup()`, and child values in the [callback](../../src/rl/planning/_model/_tests/_readout.rs). Return an owned summary or a reference to the observation. The tree handles retire when the batch finishes. The raw `training_targets()` can include excluded slots with zero mass. The policy adapter filters actions against the observation. See the [budget audit](../../crates/burn/examples/dispatch/budget.rs) for a complete traversal.

Use `reanalyze` for a batch of stored observations. The example learns a two-action model from two real samples. The first sample records action zero. A [single backup](equivalence.md#one-expansion-across-backends) finds a value of one. A later search on the same graph recommends action one.

```rust
use arbolearn::rl::{Discrete, Step, Transition, control::ValuePolicy, mdp::Empirical,
    planning::{FiniteModel, Planner}, reanalyze};
use arbolearn::root::Rule;
use arbolearn::search::Noise;

let start = Discrete::new(0, [0, 1]);
let mut counts = Empirical::new(2, 2)?;
for action in [0, 1] {
    counts.observe(&Transition {
        observation: start.clone(),
        action,
        info: (),
        next: Step::terminal(Discrete::new(1, []), action as f64),
    })?;
}
let snapshot = counts.snapshot(0)?;
let model = FiniteModel::new(&snapshot, 0.99, None)?;
let mut direct = ValuePolicy::new(&model, Rule::Argmax);
let baseline = direct.targets(&[&start])?;
assert_eq!(baseline[0].value, Some(1.));
let mut teacher = Planner::new(model, 32);
teacher.spec.noise = Noise::Zero;
let labels = reanalyze(&mut teacher.recurrent(), [(17, &start)])?;
assert_eq!(labels[0].action, 1);
assert!(labels[0].info.value.is_some());
```

To share one [read-only graph](../../src/rl/planning/finite.rs) across planners, use `Planner::new(&model, 32)`. Each planner can run `one_step()` and `recurrent()` with its own settings while a `ValuePolicy` reads the same graph. Finish using those borrows before updating the model. The example above moves the model into `teacher`, so updates go through `teacher.evaluator`. The [comparison](../../src/rl/planning/finite/_tests/_scores.rs) covers deterministic and chance transitions, including masked decisions.

Use `Table::from_finite(&teacher.evaluator)` in [`arbolearn-device`](device.md) to search the same snapshot with fixed-width trees. Its `Outcome::improved` uses dense action slots and `policy_value` uses fixed player order. The host uses action and probability pairs. Compare probabilities by action ID. The [agreement test](../../crates/device/tests/planning.rs) covers reordered masks and forced decisions.

### Update the Critic

Use [`FiniteModel::update_values`](../../src/rl/planning/finite.rs) between searches when the transitions, discount, and priors stay fixed. Supply one finite number per MDP state, including a placeholder for every terminal. The method sets terminal values to zero and evaluates every afterstate once using its reward, discount, and outcome probabilities. A malformed estimate or an overflowing expectation leaves the original model intact.

The returned vector includes both the MDP states and the appended afterstates. Use `let values = teacher.evaluator.update_values(&estimates)?`, then pass that vector to `table.with_values(&values)?` on a matching CPU or CUDA table. The [paired measurements](../performance/tables.md#update-only-the-critic) include this path. If the priors or reward transformations should also depend on the new critic, compute those separately before searching.

### Refresh Both Heads

Call [`graph.update_targets(rows, exploration)`](../../src/rl/planning/finite/_targets.rs) with exactly one `(state, &TrainingTargets<usize>)` per live MDP state, in any order. Each live row needs a finite value. Omit terminal rows or give each an empty policy and either `None` or a finite placeholder. The graph computes chance values itself. A failed update leaves all predictions unchanged.

Repeated proposals of one action contribute their combined mass. `EpsilonGreedy::GREEDY` copies that policy. An epsilon of 0.1 mixes in 10% uniform probability over legal actions. Exploration changes the prior while the critic keeps the value supplied by the teacher.

Then `table.with_finite_predictions(&graph)?` creates another CPU or CUDA snapshot with the same transitions. Keep the state and action numbering, masks, player order, and dynamics fixed. For dense neural outputs use [`with_predictions` or `with_logits`](../performance/tables.md#update-the-actor-and-critic). The [iteration example](../../crates/device/examples/iteration.rs) compares updating both heads with updating the critic only. Replaying an inaccurate prior can still hurt at small budgets.

### Compare a Tree with a Reference

For a finite MDP, build a reference with the same indices and the values of an actor or an exact solver. Check convergence when using value iteration. In the following example `teacher` is the finite planner above. A state with one action needs `search_single_action` to force a visit.

```rust
let solution = snapshot.value_iteration(0.99, 1e-10, 4096)?;
assert!(solution.residual <= 1e-10);
let reference = FiniteModel::new(&snapshot, 0.99, Some(&solution.values))?;
teacher.config.search_single_action = true;
let reports = teacher.recurrent().inspect([(17, &start)], |obs, tree| {
    reference.explain(obs.state, &tree)
})?;
for report in reports {
    for edge in report? {
        assert!(edge.max_residual <= 1e-10);
        println!("{} {} {}", edge.predictions, edge.choices, edge.chance);
    }
}
```

The reference only enters the [diagnostic traversal](estimation.md#explain-a-finished-model-tree). The model being searched can use a different estimate. With known probabilities, `model.center_chance()?` gives each outcome the same expected initial backup. This preserves expectations under fixed continuations. The [stochastic example](../performance/budget/chance.md) checks when the resulting changes in visits can still make control worse.

### Check an Action Before Execution

Use [`ModelPlanner::with_review`](../../src/rl/planning/_review.rs) for a task with an extra check on the real action. It also works after `with_tree_policy`. The callback sees each observation, the completed tree and the decision that normal collection would return. All model handles are still valid. Keep the proposal by returning `Ok(decision.action)`, or return any action for which `tree.outcome().allows(action)` holds. A masked slot can remain visible in the graph even with zero visits. A rejected action fails the whole batch before committing its random streams.

The real step uses the reviewed action. The policy label, value and any KL charge still describe the original teacher. This lets a controller collect trajectories while preserving the search objective for distillation. A learner that needs likelihood ratios must also know the probability of the **executed** action under the complete behavior rule. The teacher might assign that action no mass.

#### Check for Forced Termination

[`SurvivalGuard`](../../src/rl/planning/_survival.rs) is one such readout. Use it for a deterministic single-agent model where every termination is a failure. Fix an action at the root. For one remaining step, a continuing edge proves survival. For a longer horizon a single continuation that survives suffices. Proving failure requires all continuations to fail. The longest time to failure is one plus the maximum in the child, counting a terminating step as one. This is a finite-horizon Bellman calculation on the search tree.

1. Keep the proposed action if any path remains open at the requested horizon.
2. If every path fails within `k` steps, test whether the alternative has a path still open **after** step `k`. Change the action only with such a witness.
3. Keep the proposal on a tie or an inconclusive check. The simulator allowance covers both actions. A timeout leaves its own branch unresolved. Another path can still prove survival. After the last simulator call the guard can keep reading stored paths.

Use `compare` with a specific fallback, `compare_with_witness` for the corresponding action sequence, or `compare_all` to consider every allowed fallback in [stored root order](../../src/search/_outcome.rs). The last form shares the original proof and the work limit across the whole menu. It returns the first longer path. When every alternative also fails, it reports their longest lifetime. A zero prior leaves an action eligible. A root exclusion removes it. A model that prunes legal continuations inside the tree can produce false proofs.

Only cached continuing decisions can certify survival. The same stored terminal can result from actual failure, a search horizon, or zero discount. Call the underlying simulator again there and at unexplored edges. Use the same dynamics and complete legal actions, including those with zero prior. An early witness can save most of the work, but proving failure can take exponential time. The returned counts separate extra simulator calls from transitions read from the tree.

In [CartPole](../../examples/cart_pole_model/feedback.rs) the readout compares a search with a linear controller, or tests the opposite push unconditionally. Both use the learned model. A model proof need not hold in the environment. See the [matched recovery experiment](../performance/budget.md#check-for-forced-failure).

## Use Rules as a Recurrent Model

Use `planner.map_evaluator(GameModel::new)` to carry the budget, packet size, inference limit, root mask, configuration, and target and play rules into a model search. [`GameModel::new(evaluator)`](../../src/rl/planning/_game_model.rs) lets an existing `Game` supply exact recurrent dynamics. Give it the same evaluator used for direct search. Its handles own the successor games with their histories. The adapter uses the same reward, discount and terminal rules as `GameEnv`. It expands chance outcomes as separate transitions and needs a value at every live afterstate. `GameEnv` samples those draws during real interaction.

```rust
use arbolearn::driver::Uniform;
use arbolearn::rl::{planning::{GameModel, Planner}, reanalyze};
use arbolearn::search::Noise;
use std::num::NonZeroU32;

// position is a Position<G> with the actions available to the real policy.
let mut planner = Planner::new(Uniform, 128)
    .with_batch_limit(32)
    .map_evaluator(GameModel::new);
let sweep = planner.one_step().values(&[&position])?;
planner.spec.noise = Noise::Zero;
let mut limited = planner.recurrent().with_horizon(NonZeroU32::new(3).unwrap());
let decision = reanalyze(&mut limited, [(19, &position)])?;
```

A one-step sweep prices each eligible action against its first child prediction. Both `planner.one_step()` and `planner.recurrent()` apply `planner.spec.exclude` at the root. The model receives the original observation for initial inference. Use `OneStep::new(&mut planner.evaluator)` for a separate sweep over the entire observation. A recurrent tree can stop on the same predictions or improve them at greater depth. Keep the direct game driver when using transpositions, proofs, or exact bounds. The recurrent form stores separate branches and uses estimates for all live leaves. It filters path exclusions before allocation. The direct driver can discover an illegal move later. Where both schedules agree, [a packet comparison](../performance/host.md#use-the-same-rust-evaluator) checks every root statistic.

`with_horizon` counts every transition. Use `with_decision_horizon` to count only decisions and resolve their chance outcomes before bootstrapping. Combine both for models that can emit unbounded chance chains. [Return plans](adaptive-returns.md#apply-a-plan-to-fresh-model-searches) use the decision count for backup weights.

Use `Planner::with_batch_limit(n)` to cap the number of rows in each evaluator call. It covers the roots and the recurrent calls in `one_step()` and `recurrent()`, including proposed menus, and every evaluator call with game rules. The default groups a whole round. Zero means one row. Trees still send their full packets. A model must keep the handles it issued in previous batches until release. Predictions that depend on other rows in a batch can change decisions when you change this limit.

Both `planner.inspect` and `planner.recurrent().inspect` accept seeded observation rows and a callback receiving the observation and finished outcome. Use `planner.search_batch` to own the game trees, or `planner.start_batch` followed by `driver::lockstep_until` to examine each halving cut before its next batch. `Outcome::survivor_scores` exposes the scores in the allocator. For a known game, `Outcome::value_breakdown` separates [prediction and decision errors](../performance/residual.md#trace-individual-reversals) against a reference for the chosen player. Read `residual()` as a check and pass a value in the same fixed coordinates even on an opponent turn. These tree traversals reject shared or cyclic continuations that cannot be counted as ordinary tree paths.

## Plan from a Simulator

For deterministic single-agent control, [`Deterministic`](../../src/rl/planning/_deterministic.rs) takes a function that predicts the next `rl::Step` and a function that estimates the remaining return. The planner uses uniform priors and respects the observation's legal actions. The state can be any Rust value that implements `Clone`. It needs no integer ID, hash, or implementation of `Game`.

Use `Deterministic::batched` if the simulator can process several requests at once. It receives borrowed parent states and actions. Return one `Step` per request in the same order. The planner checks the count before estimating any successor. A simulator error is available through `last_error` until the next initial evaluation. Both constructors use the same terminal, truncation, and discount rules. The [option example](options.md#fit-a-model-and-use-accelerators) combines decisions of different lengths in a single call.

When comparing budgets, keep the simulator and the Q table fixed. Vary the number of visits and record the search probabilities and value estimate for the same starting state.

The [Rust simulator example](details/planning-examples.md#use-a-table-for-the-continuation) backs up a Q table at live successors and pays a fixed reward on reaching the goal. A 32-visit search selects the move toward the goal.

The return across each edge is the reward plus the estimate times the task discount and the learner's discount. A terminal pays its reward once. A truncation stops and uses the final observation's estimate once if its effective discount is positive. The [key grid's](../../examples/common/key_grid.rs) 40-step evaluation cap belongs to the runner. If time remaining changes the optimal action, put it in the model state. To model several possible results of a move, supply a chance node. A single sampled successor would freeze one random outcome for that edge.

When the simulator returns an error, the planner rejects the whole batch with `PlanError::Model`. Read `planner.evaluator.last_error()` before the next initial inference for the original cause. Custom models can override `Model::incomplete_batch` to distinguish a rejected input from the default prediction count error.

### Value Targets at Forced Moves

By default a single legal root action stops the search immediately. This saves work when the caller needs only the move. It leaves the value target at the root estimate. To train a value function on these positions, set `planner.config.search_single_action = true` with a finite budget. Leave `stop_when_decided` off. The same option works on [device tables](device.md#configure-each-search) and in the Python extension. A mask can create a forced move. An empty mask still has no recommendation.

## Refresh Replay Labels

[`ReplayTrainer::update_reanalyzed`](../../src/rl/training/_reanalysis.rs) samples one pending batch, gets new labels from a teacher, and passes both slices to a training function. The replay retains the behavior action, its probability, and the observed successor. Assigning an imagined action the reward earned by a different action would corrupt the data.

- Pass a stable seed for each stored observation. Include history in the observation for a model that needs context. Each row begins a fresh inference lane.
- Freeze model weights during each search. Refresh the snapshot between updates when the teacher should follow the learner.
- A failed search or rejected update preserves the replay sampling stream and pending count. The teacher and learner own any internal changes. For a repeatable retry, keep the same replay contents, seeds, and snapshots.
- For game observations, `PolicyValue::update_decisions` consumes positions and matching decisions directly. For numeric slots, `PolicyValue::update_indexed` takes borrowed distributions and values. Keep on-policy data for PPO separate from this replay.

Run the [offline comparison](../../crates/burn/examples/board/offline.rs) to compare frozen and current teachers. Both use the same recorded positions, search budget, and sampled batches. Evaluation uses the network alone on earlier positions.

```sh
cargo run --manifest-path crates/burn/Cargo.toml --example board -- --offline
```

For separate value supervision, `update_decisions_with_values` takes one additional live position and its fixed-coordinate utility per policy decision. The [grid example](learning.md#train-on-grids) keeps policy labels at the root and uses a different distribution for value targets.

### Evaluate Recorded Actions

Use [`reanalyze_returns`](../../src/rl/returns/_reanalyze.rs) on a chronological trajectory to refresh the value of the action that actually occurred. The [example](../../examples/return_targets.rs) passes the same data to a table policy, a greedy one-step model, and a planner with a horizon of one. It checks the mean of each set of targets against exact evaluation of the corresponding policy.

```sh
cargo run --example return_targets
```

In the example the first action at the second decision pays either 1 or 7 with equal probability and the other pays 2. The behavior policy chooses each action half the time. First give the uniform actor estimates of 0 and 2. At lambda one, Tree Backup retains half the error on the sampled branch. Its expected start target is 2. Retrace uses a unit ratio and reaches the policy return of 2.5. The [correction trees](equivalence.md#evaluate-corrections-as-chance-nodes) reproduce both means.

Now give the target exact Q estimates of 4 and 2. The greedy table and one-step model both give the first action probability one and a start value of 3. With two visits the improved policy gives it probability 0.669762. Both corrections then average to 2.669762. The individual trajectory targets differ.

Pass a target that implements `rl::ActionEvaluator`. Choices include `table.policy(rule)`, `ValuePolicy::new(&graph, rule)` for a compiled finite model, `OneStep::new(&mut model)`, a rules planner, `planner.recurrent()`, or the [device planner](device.md) for a scalar or a vector of rewards. A callback can also evaluate a slice of borrowed `ActionQuery` values. Each query names a seed, an observation, and an optional recorded action. At a time limit or the last continuing step use `ActionEstimate::bootstrap(value)`.

For state targets use [`reanalyze_vtrace`](../../src/rl/returns/_vtrace.rs) with the current action's collection probability. It only needs `rl::PolicyEvaluator<O, A, E>`. An actor can supply `E = PolicyEstimate<U>` with a state value and a probability. An `ActionEvaluator` already implements the interface with `E = ActionEstimate<U>`, so it can reuse its result buffer. A categorical actor or a [latent prior](latent.md) can supply the same two quantities directly. On a terminal transition the current action still matters. At a live cutoff the evaluator can read only the critic. The [V-trace example](equivalence.md#correct-the-current-decision) shows how clipping changes the expected label.

For a batch of independent steps, pass `&steps` or `batch.iter().map(|r| &r.next)` to `bootstrap_returns`. Each open edge requests just the expected value of its own successor. This is also what `reanalyze_returns` does at lambda zero, so that case accepts shuffled rows without consulting behavior probabilities. Positive lambda connects consecutive actions and requires the transitions in order.

For an ordered trajectory, `reanalyze_advantages` also returns the teacher's [advantage targets](equivalence.md#change-the-baseline). The method shares the evaluation of each following decision with the previous edge. It adds one query at the start, at resets, and after zero discounts. The final observation at a time limit and the reset observation are different queries. A length `n` stream with `k` live cutoffs needs `n + k` evaluations. A live cutoff has positive effective discount at a truncation or the end of the slice. Each additional baseline at row `i` uses the wrapping seed `seed + n + i`. The other queries keep their original seeds.

```rust
use arbolearn::rl::returns::{bootstrap_returns, reanalyze_advantages};

let independent = bootstrap_returns(batch.iter().map(|r| &r.next), &mut target, 0.95, 8, None)?;
let paired = reanalyze_advantages(&trajectory, &mut target, cfg, |info| Some(info.probability))?;
let scores: Vec<_> = paired.iter().map(|x| x.advantage).collect();
```

Use relative scores to select actions. A later value backup needs the absolute target or the baseline to restore it. Compare [the five teachers](../performance/learning.md#offline-return-targets) in a fitted control task.

### Value a Partial Root

A search with one visit cannot estimate all three action returns. A logged move may be legal but unvisited. Attach a [separate critic](../../src/rl/control/_critic.rs) after search to keep the chosen action and distribution. The critic predicts every legal Q in fixed player coordinates. Matching observation order avoids an extra lookup by action. A query returns the critic's expectation under that distribution, the recorded Q, and the recorded action's target probability. That probability can be zero.

The [Rust example](details/planning-examples.md#evaluate-an-unvisited-move) spends one visit on a three-action root, then reads a table to recover a Q of −2 for the recorded move.

Use `planner.with_critic(critic)` directly for games. [`PolicyWithCritic::new`](../../src/rl/control/_critic.rs) also accepts other discrete actors that emit `TrainingTargets`. The actor reruns on the saved seeds. Each nonempty batch then calls the critic once. [`Collector`](equivalence.md#record-the-behavior-probability) retains the execution probability, even with `Play::Mode`. For a scorer that changes the search itself use [`GameLeaves`](#share-predictions-between-tree-types) instead.

The actor determines the [current KL charge](learning.md#keep-the-cost-of-a-decision). The new state value is the expectation of the critic's Q under the same policy, less that charge. The critic supplies any future costs through Q. Chaining critics still applies the current charge once.

### Reuse Fixed Search Results

When many replay entries use the same decisions, [capture the roots once](../../examples/return_targets.rs). Associate each distinct prediction with a row of `Discrete<usize, usize>`. Its `state` is the row index and actions are column indices. Include the player, remaining time, history, and search seed in the choice of row when they affect the answer. A frozen row ignores later query seeds.

- [`FrozenPolicy::from_targets`](../../src/rl/control/_frozen.rs) combines the mass of repeated proposals for the same physical action. `from_columns` borrows a dense probability matrix. Both support sampling, independent bootstraps, and V-trace. A legal action with zero target probability still has a state baseline. Every action with positive mass must remain legal.
- [`FrozenActions::from_estimates`](../../src/rl/control/_frozen/_actions.rs) retains Q for Tree Backup and Retrace. `outcome.action_estimates()` computes the full improved distribution and the completion for unknown Q once. Excluded actions have no entry. For repeated proposals, pool the evidence before assigning one Q to each physical action.
- `FrozenActions::from_visited` applies a rule to borrowed count and payoff matrices. A visited action with probability zero has a Q. An unvisited action gives `MissingValue`. Call `as_policy()` to borrow just the state estimates and probabilities for V-trace. Use `into_policy()` to discard Q.

Use [`FrozenPolicy::from_batch`](../../src/rl/control/_frozen/_states.rs) with `ValuePolicy::targets_with_costs` to keep KL charges. `with_selection(Selection::Mode)` changes the probabilities but retains the original baselines and charges. Use `FrozenActions::into_mode` for deterministic values without a penalty. `FrozenPolicy::from_states` accepts `None` for terminal or unused row IDs. [`Mdp::freeze_mixture`](../../src/rl/mdp/_policy/_targets.rs) preserves state indices and checks legal support.

For the example above, two saved decisions reproduce all six V-trace targets and advantages. The Tree Backup and Retrace means both equal 2.669762. The V-trace mean equals 2.613700 after clipping. A change of teacher, search budget, or observation can require a new snapshot.

- Set `TraceConfig::batch_limit` to cap simultaneous roots. A seed is the base plus the transition index even across closed edges. Keep model weights fixed while processing a trajectory.
- For [Tree Backup](equivalence.md#correct-a-sampled-branch) pass `|_| None`. For Retrace pass `|info| Some(info.probability)` when the recorded info stores the behavior probability. If collection chose the search recommendation, the improved policy alone does not supply its sampling probability.
- Search evaluates the improved policy and the requested action even when the recommendation differs. One-step evaluation and `Rule::Argmax` choose the first maximum. `Rule::GREEDY` splits ties. A target with several equally good actions can therefore give different probabilities and returns.
- Use `off_policy_returns` for existing predictions or [`TraceBatch`](device.md#return-targets-for-a-batch) to reuse many predictions at different discounts.

### Replay Multiple Players

A turn-based search can change the acting player on every row. The policy is the one chosen by the player to move. Apply that single likelihood to all reward coordinates in fixed player order, including the other players. For simultaneous actions this interpretation requires a joint action and its joint probabilities. The batch also assumes that players share the discount and episode boundaries.

[`Forest::decisions`](../../crates/device/src/forest.rs) takes the interior rule and the root rule. Use `decisions_parallel` to specify the maximum number of CPU workers. If [`VectorTargets`](../../crates/device/src/returns/decisions/joint.rs) already exists, use `labels.decisions()?` to borrow the two matrices or `DecisionBatch::try_from(labels)?` to transfer ownership. Both check the labels once. An owned snapshot can outlive the model and the trees. On CUDA [`CudaForest::decisions`](../../crates/device/src/cuda/targets/joint.rs) leaves both matrices on the GPU. Call `read` only if you need them on the host.

For example, the first player in the following [Python](device.md#call-rust-from-python) model prefers the first move. The second player prefers the other move. The recorded two-step trajectory has different rewards from those predicted by the model. Mixing the second prediction `[-1, 6]` equally with the observed payoff `[4, -2]` gives `[1.5, 2]`. Applying the first step gives `[0.75, 2]`.

```python
from arbolearn_native import Table

model = Table.from_columns(
    player=[0, 1],
    value=[[0.0, 0.0]] * 2,
    legal=[[True, True]] * 2,
    priors=[[1.0, 1.0]] * 2,
    child=[[0, 0], [1, 1]],
    reward=[[[3.0, 2.0], [-1.0, 6.0]]] * 2,
    discount=[[0.0, 0.0]] * 2,
)
trees = model.search([0, 1], budget=8, candidates=2, max_depth=1, retain_tree=True)
saved = trees.decisions()
uniform = trees.decisions(root={"epsilon": 1.0})
del trees, model
assert saved.shape == (2, 2, 2)
assert saved.targets().policy == [[1.0, 0.0], [0.0, 1.0]]
path = dict(
    rewards=[[[0.0, 1.0]], [[4.0, -2.0]]],
    discounts=[[0.5], [0.0]],
    actions=[[0], [1]],
    behavior=[[0.5], [0.5]],
)
states = saved.vtrace(**path)
edges = saved.advantages(**path, gamma=1.0)
assert states.run(gamma=1.0, trace_decay=0.5) == [[[0.75, 2.0]], [[4.0, -2.0]]]
assert edges.run(trace_decay=0.5) == [[[-2.25, 0.0]], [[5.0, -8.0]]]
recording = saved.record(**path)
assert recording.returns(saved, trace_decay=0.5) == states.run(trace_decay=0.5)
assert recording.returns(uniform, trace_decay=0.5) == [[[1.25, 1.5]], [[4.0, -2.0]]]
```

Each step and lane names one saved decision. With `roots` omitted, the rows are consecutive in time-major order. To reuse rows, pass a matrix of indices. Supply legal actions and their actual probabilities under the collecting policy. The snapshot cannot distinguish a masked move from a legal move with zero target mass. Both give the baseline as the state target and zero advantage. Use [a score snapshot](device.md#reuse-a-searched-tree) when the recorded slot must have been visited.

At a terminal set the discount to zero. At a time limit use a live discount and set `cuts`. For every live cut and for a live last step in a lane, supply the final prediction before reset in `bootstrap` or the row of that observation in `bootstrap_roots`. Choose one method per recording. Both `bootstrap` and `rewards` have shape `[steps, lanes, players]`, including the last axis for a single player. The other columns have shape `[steps, lanes]`. Python preserves the payoff shape in the result. Rust combines the last two axes into lane `i * players + p`.

For a Rust collector use [`DecisionSteps::from_transitions`](../../crates/device/src/returns/decisions/recorded.rs). Pass `rl::Transition` rows in time order, keeping each environment in its own lane. Map each row to a search row, action slot, and behavior probability. A second callback receives the actual final observation of a truncated episode or a live lane at the end of the sample. Return a value there, or use `DecisionSteps::from_indexed_transitions` and return the index of the final observation instead. Borrow the packed columns with `path.as_steps()`. When constructing `VTraceSteps` directly, set `bootstrap_roots: None` to keep supplied values fixed.

Run `cargo run --manifest-path crates/device/Cargo.toml --example replay` to compare the [same trajectory](../../crates/device/examples/replay.rs) under two rules with `rl::returns::reanalyze_vtrace`. Add `--features cuda` to check a resident recording as well.

Rust takes the same [`VTraceSteps`](../../crates/device/src/returns/decisions.rs) columns. For state targets call `saved.vtrace(steps, workers)?.run(gamma, lambda)?`. For advantages call `saved.advantages(steps, gamma, workers)?.run(1., lambda)?`. Omit the worker limit on CUDA. Reuse the prepared batch to [change lambda](../performance/vtrace.md#multiple-players) without another lookup. Use the centered edges when subtracting two large values could hide a small advantage.

Choose what to keep according to what changes between runs.

| Changes | Python | Rust |
|---|---|---|
| Every input, one pass | `saved.returns(**path, gamma=g, trace_decay=l)` | `saved.returns(steps, g, l, workers)` on CPU or `saved.read_returns(steps, g, l)` on CUDA |
| New trajectory | Keep `saved` | Keep `DecisionBatch` or `CudaDecisionBatch` |
| New policy or baseline | `recording.returns(other)` | Borrow the same `VTraceSteps` on CPU or call `saved.record(steps)?.read_returns(&other, g, l)` on CUDA |
| New trace decay | `edges.run(trace_decay=l)` | `edges.run(1., l)` |
| New gamma and decay | `states.run(gamma=g, trace_decay=l)` | `states.run(g, l)` |

Set `advantages=True` in Python for one centered pass. The Rust methods are `advantage_returns` and `read_advantages` respectively. A [CUDA recording](../../crates/device/src/cuda/targets/traces/recording.rs) checks the shape on upload and the individual decisions during lookup. Use the same device and preserve the meaning and order of rows, slots, and players. The recording owns the transitions independently of the labels. It can also be created with `CudaRootBatch::record` to compare scalar score rules using `vtrace_from_scores` or `advantages_from_scores`.

### Refresh the Value at a Time Limit

A fixed `bootstrap` is useful for an independent evaluator. When the search supplies the final prediction, save its row with `bootstrap_roots`. Each lookup uses the baseline from the selected snapshot, including at the end of the window. The return stops there even when the next row starts a new episode. Continuing steps, terminals and branches with a zero importance ratio ignore their boundary indices.

For example, truncate the first trajectory above after one decision. The final state is the other player's row. A greedy search values it at `[-1, 6]`, giving `[0, 1] + 0.5 * [-1, 6]`. With uniform play the final prediction changes to `[1, 4]`. Both lookups use the original reward and collection probability.

```python
short = saved.record(
    rewards=[[[0.0, 1.0]]],
    discounts=[[0.5]],
    actions=[[0]],
    behavior=[[0.5]],
    roots=[[0]],
    bootstrap_roots=[[1]],
)
assert short.returns(saved) == [[[-0.5, 4.0]]]
assert short.returns(uniform) == [[[0.5, 3.0]]]
```

A prepared trace has already read the policy and all live boundary values. Repeat the lookup when either changes. For repeated changes of lambda alone, keep the prepared trace.

## Learn a Finite Model

[`Empirical`](../../src/rl/mdp/_empirical.rs) counts successors for each state and action. Feed it one real step at a time, before computing multi-step returns. It stores the mean reward and task discount conditional on the successor. For any fixed value function these means preserve the sample average of the one-step return. They discard reward variance within a successor.

Each state ID must identify a Markov state with a fixed legal set. Give terminals separate IDs. A time limit retains the successor's legal actions and continuation value. `missing()` lists known legal pairs without samples. `snapshot(start)` rejects incomplete coverage and creates an immutable [MDP](../../src/rl/mdp.rs). Unseen IDs have no edges. A single observation per pair can still give a poor estimate of rare outcomes.

As with [visit frequencies](details/scheduling.md#sample-stored-transitions), the snapshot rounds each successor count divided by the integer total once. The reported probabilities can sum to slightly less or more than one. For example, counts of 1, 4, and 1 give `[1/6, 4/6, 1/6]` in successor order. Their left-to-right sum in `f64` is the representable number just below one.

[`FiniteModel`](../../src/rl/planning/finite.rs) compiles the transition graph and its initial predictions. `with_policy` also accepts priors. A stochastic decision leads to a chance node with zero incoming reward and unit discount. The outcome edge pays the real reward and applies the task and learner discounts once. The extra node counts toward a depth limit. After a complete round, [replace the critic](#update-the-critic) or [refresh both heads](#refresh-both-heads) together so that every decision reads a consistent snapshot.

Use `ValuePolicy::new(&model, rule)` to borrow the graph for decisions, teaching, or recorded-action queries. Pass `model` by value to let the policy own it. The [scorer](../../src/rl/planning/finite/_scores.rs) reads a complete legal row in order, or looks up a restricted or reordered set by action ID. Search priors have no effect on these scores. A zero-prior action still has a Q. The [tests](../../src/rl/planning/finite/_tests/_scores.rs) compare replay costs after critic updates and reject empty or duplicate masks, unavailable moves, terminal roots, chance roots, and overflow in a requested backup.

```sh
cargo run --release --example model_based
```

For each decision, [`FiniteModel::with_lookahead`](../../src/rl/planning/finite.rs) computes the one-step return of every legal action against the original estimates. The [Boltzmann rule](../../src/rl/control.rs) turns these returns into priors. Use `OneStepValues::probabilities` to apply the rule to a single decision. Smaller temperatures give a stronger preference. Keep the scale in reward units. With a complete table, this takes one pass over the model and retains chance probabilities and terminal payoffs. See the [prior tests on wide decisions](../performance/planners.md#where-the-wide-search-loses-quality).

```rust
let rule = arbolearn::rl::control::Boltzmann::new(0.125)?;
let guided = arbolearn::rl::planning::FiniteModel::with_lookahead(&mdp, 0.97, &values, rule)?;
let table = arbolearn_device::Table::from_finite(&guided)?;
```

The [measurements](../performance/planning.md) include a failed schedule, a comparison at equal visit counts, and the cost of selecting a checkpoint. For a small complete table, compare against value iteration. For large state spaces the dense snapshot can become impractical.

Use [finite policy evaluation](equivalence.md#evaluate-a-policy-without-sampling) to check a fixed decision in every state. A deterministic recommendation and sampling from an improved target can give different returns. For the [slippery lake](../performance/standard.md#distillation) a single unobserved successor explains the loss from 8 to 32 visits.

## Learn Continuous Dynamics

The [CartPole example](../../examples/cart_pole_model.rs) fits two small predictors to random interactions. The [linear model](../../src/learning/linear.rs) reads feature and target arrays in one pass, using Givens rotations for regularized least squares. The caller chooses the feature map and a positive penalty. The objective sums the squared errors before adding the penalty, so changing the sample count changes the relative strength of regularization.

1. Learn the four changes in position, velocity, angle, and angular velocity from the observed coordinates and the push direction. Even an unfinished trajectory provides valid one-step samples.
2. Fit a scalar return from quadratic features of the same observations and actions. A complete trajectory supplies Monte Carlo targets. Drop an unfinished tail from this fit. The greedy policy chooses the higher predicted return.
3. Predict a step by adding the estimated changes to the current observation. The task supplies the reward and failure thresholds. Use the best predicted action value at a leaf or use zero to measure planning without a learned estimate.
4. Compare the greedy controller and three visit budgets inside [`Simulator`](../../src/rl/_simulator.rs). Reset to the same recorded starts for each candidate. [`select_by_return`](../../src/rl/_evaluation/_selection.rs) checks the seed, time limit, and episode count, then retains the first highest mean. Put cheaper candidates first. The caller must keep reset distributions and tasks consistent.
5. Commit the controller before measuring it in the real task on independent starts. Compare returns with `Report::paired_rewards`. Report the extra work of selecting a controller separately.

```sh
cargo run --release --example cart_pole_model
cargo run --release --example cart_pole_model -- --confirm
```

The [results](../performance/planning.md#continuous-state-control) show why a low one-step prediction error alone cannot determine a search budget. A direct policy remains a useful option. For persistence, save the feature definitions and `Linear::weights()` together. `Linear::from_weights` checks the restored coefficients.

[`LambdaModel`](equivalence.md#use-lambda-returns-in-a-tree) controls how much a simulated return depends on later decisions. It preserves the first estimate on each branch. To vary this weight by decision depth, pass a [frozen return plan](adaptive-returns.md#apply-a-plan-to-fresh-model-searches) to `planner.recurrent().with_return_plan(&plan)` on the original model. [Fixed menus and widening](adaptive-returns.md#plan-with-sampled-actions) also accept this plan. Compare weights on held-out episodes before using search to replace replay labels.

## Inspect the Simulated Decisions

Wrap a recurrent model in [`Measured`](../../src/rl/planning/_measured.rs) and read `planner.evaluator.counts()`. A visit that ends at a cached leaf adds no recurrent inference. The counter separates the number of requests in a batch from the number of calls. Use `take_counts` to start the next measurement. Count the work of fitting, validating, and selecting a policy separately.

To turn action scores into priors, wrap the model in [`Guided`](../../src/rl/planning/_guided.rs). The callback sees the state handle, the player, and a proposed action. It must return a finite score from that player's perspective. Set `scope` to `PriorScope::Root`, `Interior`, or `All`. Holding the root fixed isolates how the simulated policy changes the returns backed up to it. The wrapper keeps the predicted state values, rewards, discounts, and chance probabilities. See the [budget interventions](../performance/budget.md).

A live prediction at the horizon contributes one residual to the standardized transform. The graph reports a terminal for traversal, with `NodeView::bootstrapped()` true. A real terminal has a fixed payoff and supplies no prediction error. After resetting statistics the first visit to a cached prediction supplies the sample again.

### Evaluate the Same Tree Again

In `planner.inspect` or `planner.recurrent().inspect` call [`tree.revalue(interior)?`](../../src/search/_outcome/_revalue.rs) to obtain one `Branch` per visited, available root action. Apply `root_rule.targets(player, branches)?` to keep the original root counts. This traversal needs no further predictions and leaves the tree unchanged. Use it to compare rules on exactly the same evidence. For several rules, [`tree.revalue_many([a, b])?`](../../src/search/_outcome/_revalue/_many.rs) returns the two estimates alongside the original visits, prior, and value of each action. Use `tree.tree_targets_many(&policies)?` to share interior backups across [different root choices](../performance/ranking.md#read-several-rules-in-one-pass).

The traversal starts with the frontier predictions and terminal payoffs. By default, each expanded decision replaces its first prediction with the expectation under `interior` for its own player. Chance nodes use the model probabilities, normalized over visited outcomes. Each edge applies the original reward and discount to the result. Even `Rule::Visits` can change the scores because it omits predictions at expanded nodes. For a full finite tree see [the comparison with Bellman sweeps](equivalence.md#iterate-the-same-tree).

To preserve predictions on partially explored branches, pass a [`TreeRule`](../../src/root/_tree/interior.rs). The completion options default to off. The chance correction requires the afterstate value to equal the expected one-step backup. The decision option allows the acting player to keep a higher original prediction when a legal move is unvisited. This choice applies to all players together. [Compare the two options](../performance/budget/chance.md#preserve-predictions-in-a-partial-tree) before relying on them with a learned critic.

```rust
use arbolearn::root::{Rule, TreePolicy};

let interior = TreePolicy::PREDICTED.interior;
let branches = tree.revalue(interior)?;
let target = Rule::GREEDY.targets(player, branches)?;
```

Use `interior.with_trace_decay(0.5)` to mix each expanded decision's prediction and deeper return equally. The chance calculation uses the same probabilities. Each proven node keeps its exact value. The [lambda identity](equivalence.md#use-lambda-returns-in-a-tree) also applies if the search itself used a shorter trace.

For a partial decision, `interior.with_prior_coverage()` multiplies the trace weight by the share of the original prior on visited actions. With 30% visited mass and a trace weight of 0.5, the deeper return contributes 15% and the prediction contributes 85%. If `keep_prediction` retains a higher estimate, it still wins outright. Each chance node keeps its previous rule. This needs a useful prior. A rare refutation could receive very little weight. In Python set `prior_coverage=True` in the interior rule.

To use a single rule pair for decisions and replay, set `planner.play = Play::Mode` and call `planner.with_tree_policy(TreePolicy::PREDICTED)` on a rules planner or `planner.recurrent().with_tree_policy(policy)` on a model. [`TreePolicy::PREDICTED`](../../src/root/_tree.rs) uses the interior above with a first-maximum root. Use `TreePolicy::new(interior, root)` for any other pair. The planner still defaults to `Play::Recommended`, which executes the original recommendation. For stochastic play use `Play::Improved`.

On a retained search, call `tree.tree_targets(policy)?` or `tree.tree_estimate(policy, Some(action))?`. Both use the actual root counts on visited slots. A bootstrap query takes `None`. An unvisited recorded action returns an error. See [the backend contracts and partial coverage](equivalence.md#share-a-tree-policy-across-backends).

To extract a complete action scorer from fresh searches, use [`planner.recurrent().revalued(interior, seed)`](../../src/rl/planning/_model.rs) as the scorer in `ValuePolicy::new(scores, root_rule)`. Every action still allowed at the root needs a visit. Scores follow observation order after exclusions and each counts once at the root. A recorded action outside this menu gives `ValueError::MissingAction`. A legal action with zero target mass still has a Q. An independent [critic for the entire observation](#value-a-partial-root) must cover excluded actions too. The root rule can choose a distribution independently of the interior rule. Check the result against the original recommendation. In the [braking study](../performance/budget/braking.md) a promising move inside the subtree repeatedly went unplayed when the controller planned again.

The [fixed-width planner](device.md#reuse-a-searched-tree) offers `planner.revalued(interior, seed)` with the same coverage requirement. Its batched scorer restores all players and the observation's original action order. Use `planner.search_forest` for repeated comparisons after releasing model handles. A [mixed batch](../../crates/device/tests/forest/joint.rs) can use `forest.targets(interior, root)` when the learner needs a single policy and the full value vector. Projecting separately before a greedy decision could give different actions to different players. The [differential test](../../crates/device/tests/model.rs) compares both scorers with two complete Bellman sweeps through chance nodes, a compiled table, and CUDA.

## Use a Learned Score at Each Decision

For a rules search, pass [`GameLeaves::new(policy, ScoreUse::Both)`](../../src/rl/planning/_game_leaves.rs) to `Planner::new`. A `ValuePolicy`, `DoublePolicy`, `Nested` planner, or custom `LeafEvaluator` sees one compact batch of live decisions. `ScoreUse::Prior` keeps a zero initial value and `ScoreUse::Value` keeps uniform priors. With `config.afterstates`, use `with_afterstates` to estimate chance states. The rules still supply their probabilities. On an evaluation count error, inspect `last_error()` for the scorer's cause.

State evaluators see the full legal list before root exclusions. Use `HistoryTree` to resolve path legality first. Shared positions need predictions valid on every path. The [equivalence test](../../src/rl/planning/_game_leaves/_tests.rs) runs the same scorer through rules and recurrent search at several packet sizes. It also checks an inner tree, chance states, and failed batches.

For separate state evaluators use [`ActorCritic::new(actor, critic)`](../../src/driver/_actor_critic.rs). Both see the same positions. The actor supplies order and priors. Only the critic can certify its value. The [student comparison](../performance/distill.md#exchange-the-policy-and-value-heads) uses this to distinguish changes in priors from changes in values.

Pass a [`ValuePolicy`](../../src/rl/control/_values.rs) to [`Scored`](../../src/rl/planning/_scored.rs) to evaluate the live decisions together. For example, suppose `q` stores returns indexed by the model's state handles.

```rust
let policy = ValuePolicy::new(&q, Rule::GREEDY);
let mut model = Scored::new(dynamics, policy, ScoreUse::Both);
model.scope = PriorScope::Interior;
let first = OneStep::new(&mut model).values(&[&observation])?;
let mut planner = Planner::new(model, 64);
let decision = planner.recurrent().act(&observation, &mut rng)?;
```

The first line can instead use a frozen neural scorer. Both planners get the same leaf estimates. The second can revisit a leaf and replace its estimate with evidence below it. Choose `ScoreUse::Prior` for arbitrary logits, `Value` for continuation values with the model's original priors, or `Both` for action returns that guide allocation too. `Interior` leaves the initial prediction unchanged.

Both `Guided` and `Scored` restrict the root to the observed actions before normalizing. If the model has extra actions, the scorer sees the visible subset in model order. Further exclusions in a search specification only affect allocation. The batched scorer must preserve that order and the acting player. On failure read `last_error()` before trying another batch. The planner can release every returned handle even when a prediction fails.

### Share Predictions Between Tree Types

A [`LeafEvaluator`](../../src/rl/planning/_scored.rs) sees a batch of decisions. Each `Leaf` gives the observation with its legal actions, the player, space for one prior per action, and a place to put the value. Supply nonnegative weights with a positive maximum for `Prior` and finite returns in fixed player coordinates for `Value`. A closure can fill just the fields requested. Use `Both` with a frozen policy and critic. The [categorical example](../../crates/burn/src/ppo/_categorical_tests/leaves.rs) uses the same actor inside three trees.

For a discrete single-agent simulator, [`LeafProposal::new(evaluator)`](../../src/rl/planning/proposals/_leaf.rs) needs both fields. Use `Enumerated` to keep each action once, `Candidates` to draw a fixed menu with replacement, or `SampledPlanner` to add slots as the budget grows. This also works with a `ValuePolicy` over a borrowed table. Keep the legal actions at a live time limit so the evaluator can predict the final value.

A `Deterministic` model resolves a time limit inside the step adapter. An outer `Scored` sees the finished backup and cannot change it. Use the same bootstrap function there or let `Enumerated` call the evaluator on the final observation. Terminal rows with zero continuation need no prediction.

To compare these planners against a policy with no visits, [play the root prior](equivalence.md#play-the-root-prior) with the same `LeafProposal`. The actor can choose the mode while retaining the full distribution for teaching.

### Use Another Search at the Leaves

[`Nested::new(teacher, seed)`](../../src/rl/planning/_nested.rs) turns a batch policy that returns training targets into a leaf evaluator. Each batch of new decisions starts one batched call to the teacher. Every decision starts with the supplied seed so that splitting a batch preserves the random draws for a stateless teacher. The outer tree receives the distribution and the value under the teacher's target rule. It ignores the sampled move. Repeated slots contribute their total probability to the same action. Any unavailable move must have zero weight.

For example, the [braking experiment](../../crates/burn/examples/braking/offline.rs) evaluates every legal action once and searches the live successors. It uses `PriorScope::Interior` to skip the extra root evaluation. Each score is `r + gamma * discount * V_teacher(next)`. The [comparison](../../crates/burn/examples/braking/offline/planning.rs) checks the individual scores against independent bootstrap labels. The inner and outer budgets multiply. For ordinary deeper planning a single tree can reuse statistics across visits.

A [fixed-width teacher](../../crates/device/tests/model.rs) can also supply a sparse tree. The conversion checks the dimensions, probability mass, and all utility coordinates. A two-player general-sum result cannot enter a zero-sum tree unless the coordinates agree with that representation. Keep the player to move and the units of the returns consistent across the two models.

## Supply a Different Model

Implement [`model::Evaluator`](interface.md#learned-models) to advance parent handles and actions in batches. Add `rl::planning::Model::initial` to turn real observations into one root prediction each. Keep player coordinates fixed across the tree. An initial decision can list a superset of the observed actions. The mask applies at the root only. A terminal or chance prediction cannot choose a live action.

`Planner::recurrent` starts fresh trees with a finite visit budget. A prediction with a handle transfers ownership of one slot. A pool can reclaim it through `Model::release` on completion, validation failure, or unwinding. Keep the hook free of panics. Reference-counted handles can use the default implementation. For reuse across moves and explicit cancellation, use [`ModelSearch`](interface.md#learned-models) directly.

## Related Libraries

- [`border-core`](https://docs.rs/border-core/latest/border_core/) defines Rust interfaces for environments, policies, trainable agents, and replay. Here a teacher can be independent of the learner that uses its labels.
- [OpenSpiel](https://openspiel.readthedocs.io/en/latest/concepts.html) separates game rules and positions. Here the real environment may also be a process with private state.
- [`mctx`](https://github.com/google-deepmind/mctx) exposes root predictions and a recurrent function for batched planning. Here the host can carry opaque model handles, while the device implementation specializes fixed-width trees.
- [LightZero](https://github.com/opendilab/LightZero/blob/main/lzero/mcts/buffer/game_buffer_muzero.py) recomputes targets from replay. Here the sampling schedule, teacher, and learning step can change independently.

The [recurrent learner](latent.md) trains an observation encoder, dynamics model, and prediction head together on recorded sequences. Its simulated decisions currently use a fixed action set. Use exact rules or an explicit model for changing legal actions inside the tree.
