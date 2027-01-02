# Usage Guide

Detailed instructions for each part of Arbolearn. Start with the [README](../README.md) for an overview.

## Set Up

Use Rust 1.91 or newer for the core. Its workspace crates need only the standard library. Burn and CUDA need Rust 1.95 or newer. Add Arbolearn to your project's `Cargo.toml` to install it from GitHub.

```toml
[dependencies]
arbolearn = { git = "https://github.com/ciuzhienki/arbolearn.git" }
```

If you used the earlier `mcts` checkout, change the Cargo dependency and Rust imports to `arbolearn`. Companion packages follow the same pattern, for example `mcts-burn` becomes `arbolearn-burn` in Cargo and `arbolearn_burn` in Rust. For Python, reinstall the packages you use and change imports from `mcts_jax` and `mcts_native` to `arbolearn_jax` and `arbolearn_native`. The environment wire protocol and Burn checkpoint format keep their identifiers, `mcts-env/1` and `mcts-burn/1`.

For the device take-away example, rename the `MCTS_DEVICE_` prefix to `ARBOLEARN_DEVICE_` on `WEIGHTS`, `BATCHED`, `JSON`, and `TIMINGS`. The example still accepts each old name when its new name is unset. The Python tests, direct Burn tests and `scripts/check/learning` read `ARBOLEARN_TEST_CUDA` first and fall back to `MCTS_TEST_CUDA` only when it is unset. The Python tests use the same precedence for `ARBOLEARN_TEST_DLPACK`. Set `ARBOLEARN_TEST_CUDA=1` to enable the optional GPU checks.

The defaults enable `rl` and `search`. With `default-features = false`, set `features = ["learning"]` for data, fitting, and evaluation. Use `rl` to add interaction and replay, or choose `search` alone for the search engines. Enable both for [planning and replay](design/planning.md). A [shared Bellman backup](design/equivalence.md) connects fixed action scores, one-step inference, and multi-step search. Use the same estimates for [Tree Backup or Retrace](performance/returns.md) on recorded trajectories.

## Workspace Crates

Choose the smallest library that provides the operations you need. These dependencies use the same Git repository. For a reproducible build, give all entries the same `rev` or keep your application's `Cargo.lock`.

```toml
[dependencies]
arbolearn-sampling = { git = "https://github.com/ciuzhienki/arbolearn.git" }
arbolearn-mdp = { git = "https://github.com/ciuzhienki/arbolearn.git" }
```

| Crate | When to Use It |
|---|---|
| [`arbolearn-sampling`](../crates/sampling/src/lib.rs) | Supply uniform random words, draw from integer counts, or plan a batch of bounded posterior queries. |
| [`arbolearn-mdp`](../crates/mdp/src/lib.rs) | Build a finite transition table and run synchronous value iteration. No environment, search tree, or learner is required. |
| [`arbolearn-envs`](../crates/envs/src/lib.rs) | Run standard tasks through the reinforcement learning interfaces. |
| [`arbolearn-validation`](../crates/validation/src/lib.rs) | Compare two fixed controllers on independent paired trials with a fixed or sequential decision rule. |
| [`arbolearn-burn`](../crates/burn/src/lib.rs) and [`arbolearn-device`](../crates/device/src/lib.rs) | Train with Burn or execute the device planner. These crates use their own lockfiles and have additional dependencies. |

Use `arbolearn::rl::mdp::Mdp` for an interactive environment, a policy, a custom backup, or planning with a fixed horizon. Its `table()` method borrows the immutable solver input. Use `Mdp::from(table)` to start interacting with a table built in `arbolearn-mdp`. Existing search and sampling imports in the main crate still work.

## Quick Start

Run the nine CPU examples with one command from the repository root. They generate their own data. Cargo downloads the optional Burn dependencies on first use.

```sh
scripts/check/learning --low-memory examples
```

For one example, use `cargo run --locked --example NAME` in the root workspace or `cargo run --locked --manifest-path crates/burn/Cargo.toml --example NAME` for Burn. For `distill`, append `-- --local` to keep all eight environments in one process. The default launches eight workers. The [standalone guide](alpha/start.md) includes commands for the source package and individual features.

| Workspace | Name | What to Check |
|---|---|---|
| Root | [regression](../examples/regression.rs) | Predict trip times and score three unseen trips |
| Root | [classification](../examples/classification.rs) | Compare stocking by most likely demand and by expected cost |
| Root | [clustering](../examples/clustering.rs) | Fit two clusters without labels and update them online |
| Root | [bandit](../examples/bandit.rs) | Learn from the rewards of a custom environment |
| Root | [delivery](../examples/delivery.rs) | Run one-step evaluation and MCTS on the same simulator |
| Root | [`take_away`](../examples/take_away.rs) | Search a [custom game](../examples/common/mod.rs) and take two stones from eight |
| Burn | [fit](../crates/burn/examples/fit.rs) | Train an MLP, save it, restore Adam, and compare the next 32 updates |
| Burn | [braking](../crates/burn/examples/braking.rs) | Train Double DQN and evaluate on fresh starts |
| Burn | [distill](../crates/burn/examples/distill.rs) | Teach a policy and value network and evaluate its success probability |

## Learn from Labeled Data

Fit a classifier to pairs of feature vectors and zero-based class IDs. The constant feature supplies an intercept.

```rust
use arbolearn::learning::{FitError, linear::Linear};

fn main() -> Result<(), FitError> {
    let rows = [([1., -1.], 0), ([1., 0.], 1), ([1., 1.], 2)];
    let model = Linear::<2, 3>::fit_classifier(rows, 0.1)?;
    println!("{:?}", model.probabilities([1., 0.8])?);
    Ok(())
}
```

Run [classification](../examples/classification.rs) to split independent rows, estimate demand, and select an order quantity. A shortage costs three times as much as a surplus. See how that changes the decision for the same forecast.

```sh
cargo run --no-default-features --features learning --example classification
```

For related rows, use [`grouped_folds`](../src/learning/_folds.rs) to keep observations from one experiment together. Fit a [`Standardizer`](../src/learning/_standardizer.rs) on the training features. Add the intercept after scaling to keep it from becoming zero. The [public data example](../crates/bench/compare/representation/tabular/README.md) compares linear models and [`KMeans`](../src/learning/_kmeans.rs) on unseen rows. For planning, a small distance to a cluster center can still hide [different returns](../crates/bench/compare/representation/aggregation/README.md).

Use `Linear::fit` for regression or `fit_softmax` for class counts and teacher policies. The linear models use `f64` features. [Burn's supervised learner](../crates/burn/src/supervised.rs) takes pairs of `f32` feature and target vectors. For binary cross entropy, give two logits and a target such as `[1. - p, p]`. See the [design and verification guide](design/details/learning-systems.md) for loss definitions, batching, and recovery.

## Learn from Interaction

Implement `Env::reset` and `Env::step`. A `Runner` separates the random draws for initial states, dynamics, and decisions. The [bandit](../examples/bandit.rs) uses this loop to learn a different action for each context.

```rust
let mut runner = Runner::new(Bandit(false), 37);
let mut table = QTable::default();
let explore = EpsilonGreedy::new(0.2)?;
for _ in 0..2_000 {
    let row = runner.step(&mut table.policy(explore))?;
    table.q_learning(&row, 0.04, 1.0)?;
}
```

The [delivery example](../examples/delivery.rs) implements `Env` and reuses its transition function in `Deterministic`. With zero estimates for unfinished work, `planner.one_step()` takes the local job for a return of 1. `planner.recurrent()` can see the later payoff and earns 3 after loading costs.

If your task has a [finite model](../src/rl/planning/finite.rs), compile the `Mdp` once with `let model = FiniteModel::new(&task, gamma, None)?;`. Try `ValuePolicy::new(&model, Rule::Argmax)` for a single decision layer. For up to 32 simulated visits per real decision, create `let mut planner = Planner::new(&model, 32);` and call `runner.step(&mut planner.recurrent())?`. Both policies borrow the same graph.

For a complete table solve, use `task.value_iteration(gamma, tolerance, limit)?` and check the returned residual. After ten updates the solver can prove that some actions will keep winning. It still recomputes each winning score. Choose `dense_value_iteration` for fixed full scans without extra screening storage. Try `screened_value_iteration` on long solves with stable gaps, especially at discount one. See the [costs, counterexamples, and CPU measurements](../crates/bench/compare/compute/width/screening/permanent/README.md).

A learned table can also [guide a tree](design/planning.md#use-a-learned-score-at-each-decision). Use the same policy for a one-step backup and for the value at a new leaf, then compare with a larger search budget.

Return the final observation when an episode ends. Mark a natural ending with `Step::terminal`. Use `Runner::with_time_limit` for a cutoff so the learner can still estimate future reward. For [sequence replay](../src/rl/_replay.rs), keep each environment's steps together. Interleaved lanes work for independent one-step updates.

| Run with `cargo run --example` | What to Try |
|---|---|
| [`key_grid`](../examples/key_grid.rs) | Compare Q-learning, expected SARSA, and three-step replay with changing legal actions |
| [`delayed_cue`](../examples/delayed_cue.rs) | Compare policies with different lengths of observation history |
| [`cart_pole`](../examples/cart_pole.rs) | Fit a linear controller from total rewards alone |
| [`cart_pole_model`](../examples/cart_pole_model.rs) | Learn dynamics and compare direct control with three MCTS budgets |
| [`offline`](../examples/offline.rs) | [Protect a reference policy](performance/validation.md#guard-a-change-at-the-root) as the search budget grows, using bounds on the return of each action |
| [`stochastic --diagnose`](../examples/stochastic/_diagnose.rs) | [Locate a budget loss](performance/budget/chance.md#trace-a-loss-back-to-a-decision) and keep the moves from both searches |
| [`return_targets`](../examples/return_targets.rs) | Compare replay, [complete chance trees](design/equivalence.md#evaluate-corrections-as-chance-nodes), and MCTS for Tree Backup, Retrace, and V-trace |
| [`repeated`](../examples/repeated.rs) | Explain why more noisy proposals can lower the fresh reward |
| [`stochastic --complete-validation`](../examples/stochastic/_completion.rs) | [Compare partial backups](performance/budget/chance.md#preserve-predictions-in-a-partial-tree) under exact and noisy predictions |
| [`model_based`](../examples/model_based.rs) | Fit stochastic dynamics from real transitions and search stored observations |
| [`self_play`](../examples/self_play.rs) | Train both sides of a game from search and play without a tree |

Use `step_batch` for one decision per environment and `collect_batch` for chronological trajectories. Compare frozen policies on the same episode seeds with `evaluate` or `evaluate_batch`. Use `trained.paired_rewards(&baseline)?` for the mean improvement and its standard error. See [sampling, returns, and evaluation](design/learning.md).

Use [`Collector::new(policy)`](design/equivalence.md#record-the-behavior-probability) to keep the action probability alongside each search label. For a discrete mask, optional uniform exploration covers actions the teacher might skip. Reuse the same rows for off-policy corrections or supervised Burn updates.

For a table or a network, `ValuePolicy::new(source, rule)` treats each legal score as one branch. Add [`.with_critic(other)`](design/equivalence.md#separate-selection-and-evaluation) to choose actions with the first model and estimate their returns with the second. Both policies support the same runner and collector. Use `.with_selection(Selection::Mode)` for deterministic play with the full teaching distribution.

If a network already predicts a policy and a value, [play its root prior](design/equivalence.md#play-the-root-prior) with `LeafProposal::new(evaluator)`. This gives a baseline without running transitions. Use the same evaluator inside search to measure what the extra visits add.

## Run Standard Environments

The [native suite](../crates/envs/examples/standard.rs) trains on eight grid and control tasks with three seeds. The [collector](../crates/envs/examples/collect.rs) learns one table from four independent processes. Both commands use only Rust.

```sh
cargo run --release -p arbolearn-envs --example standard
cargo run --release -p arbolearn-envs --example collect
```

Use [`Task::runner`](design/environments.md#train-on-a-native-task) to apply standard time limits. For more tasks, use the optional [Gymnasium worker](design/environments.md#gymnasium). The [benchmark report](performance/standard.md) gives evaluation starts, scores, and checks against reference dynamics.

## Train a Neural Network in Rust

The separate [`arbolearn-burn` crate](../crates/burn/Cargo.toml) accepts a small built-in network or a custom `Network`. It defaults to the CPU. The [network guide](design/learning.md#neural-networks) shows the dependencies for custom modules and explains how to restore a checkpoint. Run these from the repository root.

```sh
cargo run --manifest-path crates/burn/Cargo.toml --example braking
cargo run --manifest-path crates/burn/Cargo.toml --example dispatch
cargo run --manifest-path crates/burn/Cargo.toml --example reach
cargo run --manifest-path crates/burn/Cargo.toml --example board
cargo run --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example othello
cargo run --manifest-path crates/burn/Cargo.toml --example latent
cargo run --manifest-path crates/burn/Cargo.toml --example latent_cart
```

Use `cargo run --manifest-path crates/burn/Cargo.toml --example reach -- --compare 10 29` to [compare PPO, a one-level search, and a widening tree](performance/budget/continuous.md#train-without-search-at-evaluation). Each trained actor is evaluated without search.

For changing legal actions run `cargo run --manifest-path crates/burn/Cargo.toml --example dispatch -- --compare 20 47`. The [scheduler study](performance/budget/dispatch.md) compares the same actor with one-step evaluation, sampled menus, and full action sets. Pass `--budget 20 47` to trace a worse move back to the predictions and visits that caused it.

The [cart](../crates/burn/examples/braking.rs) uses Double DQN with replay. Pass `-- --offline` to [compare five teachers](performance/learning.md#offline-return-targets) on the same recorded actions. Use `-- --offline-double` to [separate the effects of delayed updates and double estimation](performance/learning.md#separate-the-selector-and-critic). Use `-- --offline-plan` to [trace a worse decision through the tree](performance/budget/braking.md). The same [selector and critic](design/equivalence.md#separate-selection-and-evaluation) can evaluate the decisions in a search. For a small exact example run `cargo run --example return_targets`. Run `cargo run --release --example stochastic` to [explain a reversal with exact predictions](performance/budget/chance.md). The [job scheduler](../crates/burn/examples/dispatch.rs) uses categorical PPO with a shrinking set of actions. The [point controller](../crates/burn/examples/reach.rs) learns two continuous accelerations with PPO. The [board experiment](../crates/burn/examples/board.rs) feeds a policy and value network back into batched tree search. See [CUDA and checkpoints](design/learning.md#neural-networks) for device selection and recovery.

Run `cargo run --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example othello -- --distill 128` to [fit students from the same teacher trees](../crates/burn/examples/othello/decisions/distill.rs) with two root transforms and five matched initializations. Both search and training run in Rust. Use `--distill-grid` to [vary teacher and student budgets independently](performance/distill.md). Use [`--benchmark-training` and `--replay-training`](performance/training.md) to fit a solved corpus and compare another set of weights on identical Rust searches.

For DQN, [`targets_with_rule` and `update_with_rule`](design/learning.md#neural-networks) apply the same root weighting rules on the training device. See the [Burn profile](performance/burn.md) for a pure Rust replay, the CUDA submission bottleneck, and the optional JAX comparison. The [grid example](design/learning.md#train-on-grids) fits a convolutional policy and a value for the player to move. See [the Othello experiments](performance/residual.md) for why the value targets matter, how to use the optional CPU and CUDA inference paths, and comparisons with JAX.

The [recurrent examples](design/latent.md) learn a memory from observations, actions, and rewards. The first remembers a cue across a delay. The second learns from a search teacher on CartPole with hidden velocities. The [experiments](performance/latent.md) compare direct decisions, one-step backups, and tree search from the same frozen weights.

The [distributed example](../crates/burn/examples/distributed.rs) runs CartPole in eight processes and trains one PPO learner. The [distillation example](../crates/burn/examples/distill.rs) teaches a network using search in a stochastic environment. Add `-- --audit` to compare policies by [exact success probability](performance/standard.md#distillation) and trace the effect of missing training data.

```sh
cargo run --manifest-path crates/burn/Cargo.toml --example distributed -- 1 40
cargo run --manifest-path crates/burn/Cargo.toml --example distill -- --local
```

For [remote environments and multiple GPUs](design/distributed.md), the learner owns inference, synchronizes updates, and keeps the checkpoint. The worker protocol is plaintext. Use local pipes or a private authenticated tunnel.

## Search with Rules

Implement `game::Game` for a position. With the default features, run a first search from a starting position `initial` with equal prior weights and zero leaf values. The game supplies the terminal payoffs.

```rust
use arbolearn::rl::{Runner, planning::{GameEnv, Planner, Uniform}};

let mut runner = Runner::new(GameEnv::new(|_| initial.clone()), 37);
let mut planner = Planner::new(Uniform, 128);
let row = runner.step(&mut planner)?;
```

For direct control of the tree with the `search` feature alone, use [`driver::Uniform`](../src/driver.rs) or implement `driver::Evaluator` to supply predictions and proofs. [Take away](../examples/take_away.rs) proves that taking two of eight stones wins.

1. Build a `search::Search` and call `begin` with `search::Spec::halving(128)` for 128 visits.
2. Call `driver::single` for one tree or `driver::lockstep` for several. A [custom driver](../examples/requests.rs) can submit batches out of order.
3. Read `outcome().played_action()` and `outcome().training_targets()`. Replay can [reuse one root evaluation](design/root.md#reuse-one-decision) for many action queries. Use `advance` to follow the real action.

`Spec::halving` starts with at most 16 candidates. It draws seeded noise for the shortlist and final choice. Set `spec.noise = search::Noise::Zero` for evaluation without that noise. Keep the evaluator and the rest of the simulation deterministic when comparing moves. `played_action()` reads the move to play. `training_targets()` returns an improved distribution and value. The chosen move can differ from the most probable training label.

The [search guide](design/search-guide.md) covers UCT, PUCT, regularized allocation, memory limits, analysis, and proofs. For a learning loop see [self-play](../examples/self_play.rs).

## Search Information Sets, Joint Moves, and Continuous Actions

For a fully observed simulator, [`SampledPlanner`](design/continuous.md) can draw a fresh control on every visit or use double progressive widening. Use `Candidates` to plan over sampled actions with the recurrent engine. Run `cargo run --release --example continuous -- --show 37 3791 32` to compare these budgets on a pendulum. The [paired study](performance/budget/continuous.md) traces why some wider searches score worse and compares Rust with MCTS.jl.

To train a controller, run `cargo run --release --example continuous -- --population 2000 128`. The [comparison](performance/budget/continuous.md#allocate-episodes-to-controller-proposals) uses the same sampled tree for equal coverage and UCT. It measures how [shared initial states](design/continuous.md#compare-candidates-on-the-same-scenarios) affect candidate ranking and final performance.

Implement [`sampled::Game`](../src/sampled.rs) with a player information key and an `action` method. Supply `action_count` for indexed moves. For [continuous proposals](design/sampled.md#continuous-proposals), return `true` from `generated(player)` and map each random seed to a legal move. The width grows automatically with the square root of visits.

Call `sampled::rollouts(player, config, sample_world)` for random playouts or `sampled::search` with a leaf evaluator. Draw each world from the player's belief. All players choose before a joint move takes effect. Use `outcome.sample(&mut rng)` to play a mixed strategy.

Use a [`sampled::Session`](design/sampled.md#pause-and-resume) to work in chunks, read the current policy, or raise the visit budget while preserving the statistics of each information set. [Rock, paper, scissors](../examples/strategies.rs) tracks the two empirical strategies and measures the best-response gap as the budget grows. It uses [`Session::new_portable`](design/sampled.md#replaying-a-seed-on-different-targets) to replay the same choices across targets. This Rust engine only stores moves it selects. `sampled::Width::Progressive` widens even at the root. See the [Kuhn poker, matrix game, and Nim comparisons](design/sampled.md#short-comparisons).

## Plan with a Learned Model

The [CartPole example](../examples/cart_pole_model.rs) learns motion from continuous observations, then uses a simulator to choose between direct control and MCTS. The [model-based example](../examples/model_based.rs) learns dynamics from observations, actions, and rewards. It compares a single search with several rounds of reanalysis on the same recorded states. The [experiment report](performance/planning.md) also checks whether refreshing a neural teacher helps on a fixed replay.

```sh
cargo run --release --example model_based
cargo run --release --example cart_pole_model
cargo run --manifest-path crates/burn/Cargo.toml --example board -- --offline
```

Use `cargo run --release --example cart_pole_model -- --budget-gate` to [compare fixed budgets and two validation rules](performance/validation.md). The optional `arbolearn-validation` crate checks evidence for adopting a more expensive controller on fresh paired episodes.

Pass `-- --confirm` to the CartPole command to repeat the comparison with 32 fresh training seeds and 64 test starts per seed. The controller is selected in the learned simulator before testing in the real environment.

If more visits lower the score, [compare the same decisions at two budgets](performance/budget.md#diagnose-a-reversal). The examples isolate changes in root scores, simulated actions, missing labels, and model error.

For the [budget study](performance/budget.md), use `-- --budget` to separate the effect of fitted dynamics from the effect of leaf values. Use `-- --budget-lambda` to vary the weight on deeper returns and `-- --hidden` to learn a state from position, angle, and past actions alone. Compare the same predictor under `OneStep` and MCTS. A planner can limit simulated depth separately with `planner.recurrent().with_horizon(depth)`.

When a discrete action has a deterministic result, pass a one-step function and a return estimate to [`rl::planning::Deterministic`](design/planning.md#plan-from-a-simulator). The [simulator example](design/details/planning-examples.md#use-a-table-for-the-continuation) uses a Q table to evaluate simulated positions.

For a custom model, implement [`rl::planning::Model`](../src/rl/planning/_model.rs) and pass `&mut planner.recurrent()` to a runner or to `rl::reanalyze`. With indexed actions, [`arbolearn_device::ModelPlanner`](design/device.md#use-an-existing-rust-model) can run that same Rust model in a fixed-width CPU batch. For direct control of the tree, start `model::ModelSearch` with a root `Prediction`. Implement `model::Evaluator` to turn batches of parent handles and actions into rewards, discounts, and child predictions. [Demand forecasting](../examples/learned.rs) fits a distribution to past demand. When a second item sells once in four observations, the planner orders one. When it sells three times in four observations, the planner orders two.

For wide action lists with `A: Ord`, `ModelSearch::new_ordered` speeds up duplicate checks and accepts predictions in any order. Each decision or chance prediction carries a handle to evaluator state. Collect retired handles with `take_released` and finish with `into_handles` if the evaluator manages a slot pool. The [interface guide](design/interface.md#learned-models) covers cancellation, reuse, and the lifetime of a handle.

With known rules, [`GameModel`](design/planning.md#use-rules-as-a-recurrent-model) lets a one-step sweep, a depth-limited model, and a full search share the same game and evaluator. Compare both drivers on a trained network with [`--benchmark-recurrent`](performance/host.md#use-the-same-rust-evaluator). The [endgame audit](performance/residual.md#trace-individual-reversals) separates prediction errors from later moves by each player and shows which winners were eliminated early.

The [Rust and JAX benchmark](design/accelerator.md#rust-trees-with-a-device-evaluator) keeps the search trees on the CPU and the Othello states on the device. It shows how to send batches of parent handles and actions to a neural evaluator.

## Search on a Device

Run [a complete control loop in Rust](design/cuda.md#run-a-control-loop-on-the-device) on CPU or CUDA. The [feedback example](../crates/device/examples/feedback.rs) shows how to pass actions straight to the environment and start the next search without intermediate host reads.

For [live recurrent policies](design/latent.md#reuse-one-network-across-decisions), `LatentNetwork::planner` accepts new observations at each step and keeps the frozen dynamics packed across calls. Use [`LatentBatch.advance`](design/latent.md#advance-one-observation-per-lane) in Python to update just the latest frame of each environment.

Use [`arbolearn-device`](design/device.md) for independent trees with a finite model or a Rust transition function. The first command runs a CPU search from partial estimates. The second runs selection, expansion, evaluation, and backup on CUDA.

```sh
cargo run --manifest-path crates/device/Cargo.toml --example lake
cargo run --manifest-path crates/device/Cargo.toml --features cuda --example take_away
```

For a known finite model, pass a `FiniteModel` to `Table::from_finite`. For dense arrays use [`Table::from_columns`](../crates/device/src/table/columns.rs) in Rust or `Table.from_columns` in Python. When only the critic changes, [`with_values`](performance/tables.md#update-only-the-critic) reuses the transitions on CPU and CUDA. When a teacher supplies both heads, [`FiniteModel::update_targets` and `table.with_finite_predictions`](design/planning.md#refresh-both-heads) reuse the model. Run `cargo run --manifest-path crates/device/Cargo.toml --example iteration` to reproduce a loss at higher budgets and separate the prior, prediction, and depth effects. The [changing model benchmark](performance/tables.md#rebuild-a-model-on-each-call) measures preparation, search, and the cost of returning results to the host.

If the model and trees should use single precision, pack directly with `F32Table::from_columns` in Rust or `F32Table.from_columns` in Python. This [reduces peak memory](performance/tables.md#build-a-single-precision-table) while normalizing the prior of each state in double precision. For [training from CUDA search](design/cuda.md#train-from-a-cuda-search), Burn's `resident` feature keeps the policy and value labels on the GPU.

For [Othello with uniform playouts](performance/othello.md#run-independent-trees), a Rust transition function runs on the CPU or CUDA. For [training and search in one process](performance/training.md#fit-once-and-search-in-memory), use the Burn example with `--fit-search`. Both accept an optional standard library Python driver.

For action indices alone, call `search_actions` in Rust or pass `actions_only=True` in Python. The GPU returns one word per root. To compare decisions inside the same trees, use [`search_forest`](design/device.md#reuse-a-searched-tree) in Rust or `search(..., retain_tree=True)` in Python. Reuse the visited branches after releasing the model and choose a separate policy at the root. See the [memory and timing comparison](performance/recurrent.md#reuse-the-visited-branches). Use [`TreeRule`](performance/budget/chance.md#preserve-predictions-in-a-partial-tree) to test how unseen outcomes and unexplored actions affect your decision.

For large CUDA batches, [estimate the workspace](design/cuda.md#limit-the-number-of-trees-on-cuda) with `workspace_bytes` before reserving trees. Use `search_actions_bounded` or `search_roots_bounded` in Rust and `cuda_batch_limit` in Python to limit the number of trees in each launch while preserving the shared random stream and original row numbers.

To [replay recorded actions under several search policies](design/planning.md#replay-multiple-players), run `cargo run --manifest-path crates/device/Cargo.toml --example replay`. The example compares two-player search targets and advantages with the core Rust evaluator. Add `--features cuda` to reuse the recording on the GPU. See the [JAX comparison](performance/vtrace.md#multiple-players).

[Double Q](design/equivalence.md#separate-selection-and-evaluation) works with tables, networks, and search results. Use `.with_critic(&other)` on a table learner, [a planner with unvisited actions](design/planning.md#value-a-partial-root), or a [dense root readout](performance/targets.md#select-and-evaluate-with-different-scores). Python accepts `RootBatch(scores, critic=other)` on CPU and CUDA. To [change critics after search](performance/targets.md#change-the-critic-after-search), call `forest.improved_decisions().with_critic(other)` with another `RootBatch`.

[Root targets](design/device.md#use-the-same-root-rule) also work on external Q matrices or a device search with no intermediate Q transfer. Use [`RootBatch.prepare`](performance/vtrace.md#keep-the-root-policy-fixed) to evaluate new trajectories under a fixed search policy. See [Rust and JAX timings](performance/targets.md) for when it pays to keep data on a device.

Install [`arbolearn-native`](../crates/device/python/pyproject.toml) and import [`arbolearn_native`](design/device.md#call-rust-from-python) in Python 3.12 or newer to run the Rust kernels without JAX or NumPy. It supports finite tables, [affine dynamics](design/device.md#run-an-affine-model), [batched Python callbacks](design/device.md#expand-python-states-on-demand), and [recurrent snapshots](design/latent.md#call-from-python).

```sh
python3 -m pip install "arbolearn-native @ git+https://github.com/ciuzhienki/arbolearn.git#subdirectory=crates/device/python"
python3 examples/accelerator/take_away.py --backend native --device cpu --workers 4
python3 examples/accelerator/take_away.py --backend callback --row-budgets 0 1 8 64
```

To [train and replay the same batches](performance/training.md), use `othello --benchmark-packed` with `cpu-fast` or `cuda-fast`. The record supplies the weights, the solved positions, and both mini-batch schedules. [`--refit-training`](performance/training.md#refit-in-rust) checks the first update, every loss, and the final parameters without Python. Use `--sweep-training` to vary batch size, search depth, and visits separately. Use `--distill-training` to teach students from the same trees. The [host driver](performance/host.md#serve-a-training-record-with-numpy) can also serve that record from NumPy.

For [benchmarking without JAX](design/accelerator.md#run-without-jax), the paired benchmarks accept `--native-only`. The [Burn export checks](performance/residual.md#check-exports-with-numpy) support `--backend numpy`.

Use the [JAX research reference](../research/jax/README.md) for independent checks and experiments with compiled JAX rules or learned dynamics. Install the optional [`arbolearn-jax` package](../research/jax/pyproject.toml) in a Python 3.12 or newer environment with [JAX for the target device](https://docs.jax.dev/en/latest/installation.html). Its import name remains [`arbolearn_jax`](../research/jax/arbolearn_jax/).

```sh
python -m pip install "arbolearn-jax @ git+https://github.com/ciuzhienki/arbolearn.git#subdirectory=research/jax"
python examples/accelerator/take_away.py --backend jax --device cpu
```

Use `--device gpu` to require a GPU. The [JAX reference](design/accelerator.md) runs selection, expansion, and backup on the device. It supports multiplayer returns, masked actions, rewards, discounts, and enumerable chance afterstates. Use `row_budgets` to [vary visits per position](design/accelerator.md#vary-visits-per-position) and `exclude` to [skip selected root actions](design/accelerator.md#exclude-root-actions) within a single compiled batch. For transpositions, proofs, or reuse, keep the graph in Rust and send evaluation batches to a device with `driver::lockstep`.

The take-away example defaults to double precision and requires the Rust extension unless a different backend is selected. Pass `--backend auto` to allow a fallback to JAX. See the [execution comparison](performance/rust-jax.md) for startup and memory costs. Use `--precision f32` for single-precision trees. Add `--compensated` on Rust tables to reduce false tie breaks in running means. To reproduce the original JAX single-precision calculation, pass `--backend jax --precision f32`. The [three-way comparison](performance/planners.md) includes Mctx, speed, regret, and precision-sensitive decisions. See the [paired CPU and CUDA measurements](performance/tables.md) for the cost of returning the full batch to Python, and [measured throughput and move quality](performance.md) for multi-core self-play and batched neural search on [HW6](../crates/bench/measurements/hardware.md).
