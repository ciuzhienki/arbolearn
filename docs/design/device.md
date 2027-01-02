# Batched Tree Search in Rust

For parallelism within one decision, compare the [experimental schedules](details/parallel-alternatives.md). [Recursive search](details/recursive-search.md) can assign work before computing its final policy. [Particle methods](details/particle-planning.md) and [Twice Sequential Monte Carlo](details/twice-search.md) can draw new parents at different stages. These experiments use separate workers.

Use [`arbolearn-device`](../../crates/device/src/lib.rs) when many independent trees have the same action and player widths. Each tree uses a transition table or a Rust prediction function. Start with the CPU build. The `cuda` feature compiles the same selection, expansion, backup, and reporting code into a [CubeCL kernel](https://docs.rs/cubecl/0.11.4/cubecl/).

```sh
cargo run --manifest-path crates/device/Cargo.toml --example lake
cargo run --manifest-path crates/device/Cargo.toml --example take_away -- 256 128 7
cargo run --manifest-path crates/device/Cargo.toml --features cuda --example take_away -- 256 128 7
```

The [lake example](../../crates/device/examples/lake.rs) starts from three Bellman sweeps, too few to reach the start from the goal. Search looks ahead another four transitions. The [take-away example](../../crates/device/examples/take_away.rs) checks that a table and a recurrent implementation agree. Its positional arguments are batch size, visit budget, and repetitions.

Add `arbolearn-device = { git = "https://github.com/ciuzhienki/arbolearn.git" }` to an application. The default library depends only on `arbolearn`. CUDA requires a compatible GPU, driver, toolkit, and the toolchain for the [CubeCL CUDA backend](https://github.com/tracel-ai/cubecl). See the [debug build note](learning.md#neural-networks) for downstream profiles.

## Search a Table

```rust
use arbolearn_device::{Config, Root, Table};
use arbolearn_envs::FrozenLake;

let mdp = FrozenLake::default().model()?;
let table = Table::from_mdp(&mdp, 0.97, None)?;
let mut short = Root::new(1);
short.budget = Some(12);
short.exclude.push(3);
let roots = [Root::new(mdp.start()), short];
let config = Config { budget: 128, ..Default::default() };
let results = table.search(&roots, config)?;
```

On CPU, `search_parallel(&roots, config, 4)` divides independent trees among up to four threads including the caller. The worker limit must be positive and is capped by available parallelism. `planner_parallel(config, 4)` provides the same option for policy calls. Random draws, original row indices, output order, and the first reported error are stable across worker counts. The default `search` and `planner` use one thread. Small batches can cost more to distribute than to search.

For a general model, construct [`State` and `Edge`](../../crates/device/src/table.rs) rows or pass borrowed [`TableColumns`](../../crates/device/src/table/columns.rs) to `Table::from_columns`. Both constructors validate and normalize the same slots. The table owns its data. State indices can form cycles. A tree allocates separate nodes for separate paths. Each prediction has a player, a chance flag, fixed player values, and one optional edge per action. A missing edge masks that slot. A zero prior keeps it legal. No edges means a terminal. Each return is the incoming reward plus the discount times the child return, in the same player order throughout.

Use `Table::from_finite` to share the exact same decisions and chance nodes with a [recurrent host planner](planning.md#use-search-as-a-teacher). Host priors are stored at single precision. Device tables store them at double precision. Compare training targets by action slot and fixed player coordinate.

When only the critic changes, [`table.with_values(&values)?`](../../crates/device/src/table/values.rs) shares the static buffers and the cached candidate order. The new values form a flat row-major matrix with one row per state and one column per player. Include afterstates and terminals. On a CUDA table this uploads only the new values. A prepared search or saved forest still uses its original predictions. The [lake example](../../crates/device/examples/lake.rs) uses [`FiniteModel::update_values`](planning.md#update-the-critic) to derive the matrix from MDP estimates.

The [MDP adapter](../../crates/device/src/mdp.rs) uses a direct edge for a deterministic action and a chance afterstate for several possible outcomes. Only the outcome edge carries the real reward and discount. The chance node starts at the one-step expectation of the estimates. Its incoming decision edge counts toward `max_depth`. Account for the extra transition when comparing depth limits. The table can be wider than the decision space when an action has many outcomes.

`table.with_lookahead(Boltzmann::new(temperature)?)?` replaces decision priors with a softmax of one-step returns in the acting player's coordinate. Python accepts `lookahead=temperature` when building a `Table`. With frozen network weights, this option uses the network values and replaces its priors. For an explicit chance afterstate, supply its expected value. This [prior experiment](../performance/planners.md#use-the-same-prior-at-every-decision) separates the gain from preparing the policy from the gain due to search.

For a risk-neutral task with known probabilities, use `table.center_chance()?` or `center_chance=True` in either Python table constructor. At each chance node, center rewards on the one-step expectation by player. This leaves the supplied estimate of the afterstate intact. Python applies it after the network. Lookahead and potential shaping follow. Keep the real rewards for replay. See the [budget comparison](../performance/budget/chance.md) for an improvement at low coverage and a loss at higher budgets.

Use `table.with_potential(&phi)?` to [change the baseline](equivalence.md#change-the-baseline) once before searching. Give each state one finite number per player, including chance nodes. Use all zeros at terminals. In Python pass `potential=phi` to `Table` or `Table.from_columns`. The wrapper applies this change after the network and lookahead. The table stores the shifted predictions and edge rewards. CPU and CUDA searches need no extra storage per visit. For a fixed path add the starting potential back to recover the original return. Leave masked scores at zero.

### Configure Each Search

- `Config::budget` caps visits **per root**. Each row gets the smaller of that cap and its optional `Root::budget`. A larger request cannot raise the cap. `Root::exclude` masks slots at that root only. A forced decision takes no visits by default. Set `Config::search_single_action` to spend visits on its [value target](planning.md#value-targets-at-forced-moves). Terminal, fully excluded, and chance roots report no chosen action.
- `max_depth` counts transitions and must be positive when present. Horizon leaves keep their predicted values. The one-transition halving path can skip repeated visits that have identical known returns. Both the full traversal and this shortcut use the [same ranking and elimination rules](../../crates/device/src/kernel/halving.rs). Each cut packs the surviving actions into the start of the list. At the end of a complete round only one survivor trails by a visit, so that selection needs no score calculation. The final recommendation still considers all initial candidates tied at the highest visit count.
- `Rule` selects tracking, UCT, or PUCT. `root` selects a fixed halving width, the interior rule, or adaptive halving with `None`. Choose the standardized or Gumbel value transform independently of randomization.
- `Config::reconsider` leaves ties open until one complete round at the new width, matching the visit-count schedule of Mctx. The default fixes survivors at the start of the round. Use `reconsider=True` in Python. This option requires halving. See the [controlled comparison](../performance/residual.md#account-for-mctx).
- `gumbel_scale` defaults to zero. A positive setting samples noise once per root slot. Assign `Root::seed` for a position that must keep the same draw across batch sizes.
- Each [`Outcome`](../../crates/device/src/lib.rs) contains an optional action, visits, the backed-up value, improved policy, policy value, and completed action values. Action arrays keep the original slot order. Player coordinates never rotate.

Both table and recurrent searches accept `Config::trace_decay` in the closed interval from zero through one. It applies [lambda returns](equivalence.md#use-lambda-returns-in-a-tree) to frozen predictions. In Python the argument goes to `search`, so one loaded model can compare several weights.

A one-visit root uses the full child prediction even in a block with deeper trees. A horizon of one transition has the same property. On a longer search the [backup](../../crates/device/src/kernel/backup.rs) folds the frozen value `V` of each new decision into its incoming reward as `r + d × ((1 − λ) × V)` and carries `d × λ` forward. This order can preserve a contribution that rounding `d × (1 − λ)` first would erase. Chance nodes and terminal payoffs skip this transformation. The [mixed-budget test](../../crates/device/tests/trace.rs) checks the same root alone and beside a larger request in both tree precisions.

Use `search_actions(&roots, config, workers)` for the action column alone. The [CUDA version](../../crates/device/src/cuda/targets/search/actions.rs) takes no worker count. Call `run_actions()` on a prepared batch. All output checks still run and only one word per row crosses to the host. Use `search_columns(&roots, config, workers)` for contiguous [row-major arrays](../../crates/device/src/results.rs). Each call returns actions, visits, root values, improved probabilities, policy values, and completed Q in root order. With `B` roots the Q array has shape `[B, A, P]`. A missing decision uses `-1`. CUDA uses `search_columns(&roots, config)` or `run_columns()` on a prepared batch.

## Run on CUDA

Upload the model once with `table.cuda(0)`. Use `search` for a single call or `prepare` for repeated searches with the same inputs. See [CUDA storage and reuse](cuda.md) for the layout of a tree.

### Limit the Number of Trees on CUDA

Call `workspace_bytes(&roots, config, limit)` before `search_bounded` or `search_actions_bounded`. These methods preserve the original row indices and noise draws. A smaller limit reduces tree storage and adds kernel launches. See [examples and measurements](cuda.md#limit-the-number-of-trees-on-cuda). A finite horizon can [reduce state and edge storage](../performance/recurrent.md#store-only-states-that-can-expand) even when all visits are used.

## Supply Recurrent Dynamics

[`Recurrent<M>`](../../crates/device/src/recurrent.rs) holds initial predictions and a shared parameter vector. Each root selects one initial prediction. Implement `Dynamics::step` for a model type and use `#[cfg_attr(feature = "cuda", cube)]` on the implementation to compile it for both targets. The [take-away implementation](../../crates/device/examples/take_away/model.rs) illustrates the kernel subset of Rust. For exact integer states or native `f32` features use [`TypedDynamics`](accelerator.md#keep-the-model-state-in-its-native-type).

An expansion receives the row, visit, legal action, parameters, and parent state. Write the child vector, rewards, values, and priors to the supplied slices. The first three start at zero. Prior slots start at −1 for unavailable actions. Return the next player and the edge discount. Use the player count as a sentinel for chance and call `with_chance` if chance can arise below decision roots. Every nonempty chance distribution needs positive total weight. For a simulated leaf estimate, pass `request.rollout_seed`, `request.row`, and `request.visit` to [`rollout::stream`](../../crates/device/src/rollout.rs). Each `word`, `unit`, or `index` draw returns a sample and the next state. See [the Othello playout](../../crates/device/examples/othello/model.rs). The tree caches a new edge once. Use a chance node when the task itself has several possible outcomes.

Use [`rebind`](accelerator.md#change-the-starting-states) to keep the same parameters for the next set of predictions. Validate your own parameter layout and state width before launching. A malformed prediction produces `Error::Transition` with the offending row. A non-finite return produces `Error::Numerical`. A rejected batch yields no partial root reports.

### Predict a Batch on the Host

For fixed-width states implement [`HostDynamics<S>`](../../crates/device/src/recurrent/host.rs) alongside `TypedDynamics<S>`. Select `model.with_host_batch(true)` to use it on the CPU. Each worker advances its trees to the next missing edge using the [same rounds](../../crates/device/src/kernel/model/round.rs) that feed external CUDA inference. Within a block, each live row requests one transition. Revisiting known edges can take several visits before a row needs the model again. No call is made when every row is finished.

- Iterate local rows from `0` to `batch.rows()`. Skip `None` from `batch.request(i)`. Use the request's global row and visit for randomness and its original action index for the model.
- Read the state at row `i` of `parents`. Fill the same row in `children`, `rewards`, `values` and `priors`. The widths are `width()`, `players()`, `players()` and `actions()`. Set both `next_players[i]` and `discounts[i]` even on terminal edges. A missing field reports `Error::Transition` at the global input row.
- To fall back to the scalar implementation for a row, call `batch.predict_row::<Self>(weights, i)`. This clears any partial reply and restores the initial output values before invoking the scalar model. The batch schedule survives `rebind` and `into_f32`. It does not affect CUDA.
- See [`Affine`](../../crates/device/src/nn/affine/batch.rs) for a working example. It groups states choosing the same action and reads one matrix for several transitions. Use `with_host_batch(false)` to measure the inline path on the same inputs.

Use [`BatchedModel<S>`](../../crates/device/src/recurrent/batch.rs) when a simulator has arbitrary state, inference can fail, or a network expects a batch. Supply initial `Prediction<S>` values. `search` and `search_columns` borrow one parent state per missing edge. Append each `Transition<S>` to the empty [`TransitionBatch<S>`](../../crates/device/src/recurrent/replies.rs) in order. Use `push_slices` to copy numeric outputs from a batch and move just the state handle. An expansion includes the legal action slot, original batch row and zero-based visit. Each reply owns the new state, even when `S` cannot be cloned. The driver can complete several visits through known edges before a row needs another prediction. The host callback sees no padding or empty batches. For fixed numeric states and a GPU predictor, [batch the predictions on CUDA](accelerator.md#batch-the-predictions-on-cuda).

Set `with_workers` to share the tree work across CPU threads. Only numeric data crosses the thread boundary. States, cache keys, and inference stay on the caller. Batch order, seeds, and budget cuts are independent of the worker count. The driver uses one worker by default and can limit the requested number for small batches.

For final CPU results, [the planner](../../crates/device/src/plan/repeated.rs) can solve each distinct initial state once when the batch has at least twice as many roots as initial states. This applies to tables, explicitly cached callbacks, and the built-in affine and latent models. Custom Rust dynamics can opt in with `Recurrent::with_shared_roots(true)` when predictions are independent of the row, order, stream, and grouping. The first occurrence supplies the request index on both host schedules. The planner checks the original input first and requires zero root noise, no exclusions, and no row budgets. It preserves first-occurrence order for requests, maps failures to the original row, and copies results back in input order. A retained forest still stores an independent tree for every row. Uncached callbacks can depend on the row or simulation seed, so they always expand individually.

Use `search_cached` or `search_columns_cached` to supply a state key for deterministic predictions. The driver asks for each distinct parent key and action pair only once per call. It keeps one complete prediction per pair. A repeated state on a cycle still creates a new tree node. Sharing the prediction leaves visits, allocation, and rewards along each path independent. Give random outcomes separate chance slots and include any relevant history in the key. Leave caching off when the prediction depends on the row or visit.

For limited inference memory, set `with_batch_limit(NonZeroUsize::new(32).unwrap())`. The driver collects requests across workers, removes cache hits and duplicate keys when caching is enabled, then splits the remaining requests in order. Each call receives an empty reply batch. Return exactly one transition per request in that call. A failed call discards the search. Any side effects in the predictor remain. The default sends all outstanding requests together.

`model.planner(config, predict)` and `model.planner_cached(config, key, predict)` use the same [Rust policies](#learn-from-search) as a table. The initial index is the observed state. The model can use any handle below that state. Apply `with_rule` for the teacher and `for_player` for trajectory reanalysis. Callbacks for this shared adapter take immutable references. For a mutable predictor use a direct search. Both APIs preserve model errors in `CallbackError::Model`.

### Use an Existing Rust Model

A [`ModelPlanner`](../../crates/device/src/planner/model.rs) accepts the same [`rl::planning::Model`](planning.md#supply-a-different-model) as `Planner::recurrent`. Use this when each new decision has a fresh observation, including learned states and models with mutable inference buffers. Give the planner a nonzero action width covering both decisions and chance outcomes. The planner maps sparse `usize` actions into fixed slots and masks unavailable root actions. Slot order breaks ties. Host predictions use single-precision decision priors. Set [tree precision](accelerator.md#choose-recurrent-tree-precision) independently on both live planners. The default is double precision.

```rust
use arbolearn::rl::{Discrete, Policy, planning::ActionValues};
use arbolearn::rng::Rng;
use arbolearn::root::Rule;
use arbolearn_device::{Config, ModelPlanner};
use std::num::NonZeroUsize;

let scores = ActionValues::new(|x: &u8, slot: usize| f64::from(*x) - slot as f64);
let width = NonZeroUsize::new(8).unwrap();
let config = Config { budget: 2, ..Config::default() };
let mut planner = ModelPlanner::new(scores, width, config).with_rule(Rule::GREEDY);
let decision = planner.act(&Discrete::new(4, [6, 3]), &mut Rng::new(42))?;
assert_eq!(decision.action, 3);
assert_eq!(decision.info.policy_value, [1.0]);
```

Use this planner directly as a `BatchPolicy` in a runner pool or as an `ActionEvaluator` in [reanalysis](planning.md#evaluate-recorded-actions). It reconstructs the original utility type, including all player coordinates. The [comparison](../../crates/device/tests/model.rs) checks noisy planning on a slippery lake against the precomputed table. The [lifetime tests](../../crates/device/tests/model/lifetime.rs) require one release per returned handle even when a model supplies a partial batch or unwinds. A failed inference leaves the action streams unchanged.

### Fit Affine Dynamics

[`Recurrent::from_affine`](../../crates/device/src/nn/affine.rs) accepts fixed linear maps with intercepts. Use this for a single agent with numerical states and a fixed set of legal actions. For `D` features and `A` actions, supply one square matrix of width `D+1` per action and one head with `D+1` rows and `A+1` columns. Multiply `[state..., 1]` from the left. A transition predicts `[next_state..., reward]` and the head predicts `[logits..., value]`. Each action has an effective discount. Zero ends the path after paying its reward. The kernel skips successor arithmetic on that branch.

In Rust, fit each predictor with [`Linear::fit`](../../src/learning/linear.rs), appending a constant one to each training input. Concatenate the transition weights in action order. Use `weights().as_flattened()` on the head. The [tests](../../crates/device/tests/affine.rs) check the parameter order, fitted and hand-calculated results, and overflow on live edges. The same coefficients can run in a CPU or CUDA tree.

### Run a Trained Model at Expansion

The [export example](../../crates/burn/examples/train_take_away.rs) fits a small policy and value network. Pipe it directly to the search program. The following commands work on CPU. For CUDA, add `--no-default-features --features cuda` before each `--example`.

```sh
cargo run --quiet --manifest-path crates/burn/Cargo.toml --example train_take_away |
  ARBOLEARN_DEVICE_WEIGHTS=- cargo run --quiet --manifest-path crates/device/Cargo.toml --example take_away
```

`Mlp::export` copies the input matrix, hidden bias, output matrix, and output bias to a flat vector in row-major order. [`nn::mlp`](../../crates/device/src/nn.rs) evaluates the two layers inside the expansion function and splits the scores between logits and values. Validate the model dimensions and mask illegal slots before returning priors. Parameters stay on the device throughout a batch. A [paired run](../performance/standard.md#synchronized-latency) compares this path with the same weights in JAX.

## Learn from Search

`table.planner(config)` implements both `Policy` and `BatchPolicy` for `Discrete<usize, usize>`. The same method is available for recurrent models and their resident CUDA versions. The observation supplies the state index and may further restrict the model's actions. Each successful decision records its `Outcome` in `info`. A noisy planner consumes one random word per lane for the search seed on success. Sampling a teaching policy consumes a [separate draw](equivalence.md#execute-an-existing-distribution). Each lane commits its actual random stream only after all rows succeed. The [lane tests](../../crates/device/tests/planning.rs) check that changing the batch width leaves each trajectory intact.

The same planner accepts [single-precision tables](accelerator.md#choose-table-precision). Before sampling an improved policy, it validates the row at `1e-6` tolerance, normalizes the probabilities in `f64` and [evaluates every player](../../src/root/_dense.rs) under the normalized distribution. An explicit root rule uses the visited scores as usual. A CUDA student can also [consume the labels directly](cuda.md#train-from-a-cuda-search).

The [distillation example](../../crates/burn/examples/distill.rs) connects [eight environment processes](distributed.md), a search policy, and a Burn learner. Append `-- --local` to use the same seeds and planner in a single process. Run it with either backend.

```sh
cargo run --manifest-path crates/burn/Cargo.toml --example distill
cargo run --manifest-path crates/burn/Cargo.toml --no-default-features --features cuda --example distill
```

1. Solve the slippery lake model and search one step over its expected outcomes. Search all 11 live states once. Collect 1,024 decisions using the recommended actions and record which states occurred. The first audit fit sees only the visited states. The final fit uses each live state once, including successors the student may encounter in search.
2. Create `PolicyValue::indexed` with one output per action followed by one value per player. Each [`Target`](../../crates/burn/src/planning/_indexed.rs) borrows features, legal slots, `info.improved`, and `info.policy_value`. Remove any extra chance-only columns before passing a wider table's policy to a narrower network.
3. Fit the masked policy and value losses. A snapshot's `predict_indexed` returns dense probabilities and raw values. Evaluate the network alone, then give its priors and estimates to `Table::from_mdp_with_policy`. Exact transition probabilities still come from the MDP.

The [single batch](../../crates/bench/compare/compute/parallel/runs/README.md) relies on a fixed deterministic teacher, a known list of states, and a full legal action list. With root noise, action sampling, changing predictions, or restricted choices use `teacher.planner(config)` in the collector and keep each decision's `info`. A state key alone cannot identify the label in those settings.

Pass `-- --audit` to compare the observed data with the completed training set. The [exact evaluation](../performance/standard.md#distillation) distinguishes a change in the recommendation from a change in the distribution used as a learning target.

This experiment uses known dynamics for supervision. For training from experience alone see [DQN or PPO](learning.md#neural-networks).

## Call Rust from Python

The optional [`arbolearn_native` extension](../../crates/device/python/python/arbolearn_native/__init__.py) accepts finite tables. A CPU build needs Rust and Python 3.12 or newer. The installed package needs no Python dependencies. Use a virtual environment and run these commands from the repository root.

```sh
python3 -m pip install "arbolearn-native @ git+https://github.com/ciuzhienki/arbolearn.git#subdirectory=crates/device/python"
scripts/check/learning bindings
python3 examples/accelerator/take_away.py --precision f64 --device cpu --workers 4
```

To build a wheel for local CUDA use, install [`maturin`](https://www.maturin.rs/) and use the same CUDA toolchain as `arbolearn-device`. The following build leaves system libraries on the host.

```sh
python3 -m pip install 'maturin>=1.9,<2'
maturin build --release --manifest-path crates/device/python/Cargo.toml --features cuda \
  --auditwheel skip -i python3 --out target/native-cuda
python3 -m pip install --force-reinstall target/native-cuda/*.whl
ARBOLEARN_TEST_CUDA=1 scripts/check/learning bindings
```

Supply one mapping per state. The [table example](details/device-bindings.md#search-a-table) gives each outgoing edge a terminal payoff. Excluding one action at the second root forces the other and leaves its visit count at zero.

`Table.from_columns` accepts the same fields with a leading state dimension. Supply plain NumPy arrays with integer indices, Boolean masks, and real numbers to [pack whole columns](../performance/tables.md#rebuild-a-model-on-each-call). Mixed arrays and lists use the row constructor. Use `updated = table.with_values(value)` to [replace only the predictions](../performance/tables.md#update-only-the-critic) from a matrix of shape `[states, players]`. Supply final values in the same units and state order. Earlier reward and prior transformations stay fixed. To replace the actor too, use [`table.with_predictions(value, priors)` or `table.with_predictions(value, logits=logits)`](../performance/tables.md#update-the-actor-and-critic). A `chance` flag makes priors outcome weights. `Table(..., workers=4)` selects parallel CPU search. `Table(..., cuda=0)` keeps the uploaded model on the first GPU. `cuda_count()` reports the available device count. Each search releases the Python interpreter lock while Rust computes the trees. Use `search_single_action=True` when training on forced moves. Passing `row_seeds` keeps noise attached to the original observations during replay.

The result exposes `action`, `visits`, `value`, `improved`, `policy_value`, and `qvalues` as lists in root order. The action is `-1` when no move can be selected. A positive `candidates` sets the halving width, `None` adapts it, and zero selects the interior rule. For masks, budgets, and numerical checks see the [wheel tests](../../crates/device/python/tests/test_native.py) and [paired timings](../performance/tables.md).

Pass `actions_only=True` to `search` to get just the list of action indices, with `-1` for missing decisions. Combine it with `arrays=True` to get a read-only integer array. Pass `arrays=True` alone for an `ArrayResult` with read-only NumPy views of the six Rust buffers. Only array output needs NumPy. Each array owns its column independently. Repeated reads of a retained CPU forest instead share one immutable report. Make a copy with `result.visits.copy()` to edit the visits or to keep them without retaining the other columns.

With a CUDA table, affine model, or latent model, `search(states, budget=64, actions_only=True, cuda_batch_limit=256)` returns the same actions in [blocks of up to 256 trees](cuda.md#return-actions-to-python). The limit also works for full lists, arrays and `targets_for`. A resident snapshot keeps the scores and counts across the batch. Omit the limit with `retain_tree=True`.

For small finite models, `Table::with_mlp` evaluates a fixed network on each decision state when constructing the table. Masked actions stay unavailable. Chance weights and terminal values keep their original meaning. The Python constructor and `from_columns` accept `features=` and `weights=` together. The take-away example supplies the features for all states.

```sh
mkdir -p target
cargo run --quiet --manifest-path crates/burn/Cargo.toml --example train_take_away > target/take-away.json
python3 examples/accelerator/take_away.py --weights target/take-away.json --backend native
```

For a live callback, load the same weights with [`nn::Mlp::new`](../../crates/device/src/nn/head.rs) in Rust or `arbolearn_native.Mlp(weights, actions=A, players=P)` in Python. The Python method `predict(rows)` takes `(state, player, features, legal)` for each live decision and returns predictions in order. Handle chance and terminal rows in the caller. Try the command above with `--backend callback` or `--backend materialized`. Recreate the predictor after a weight update. Reuse fixed transitions by [refreshing the heads](../performance/tables.md#update-the-actor-and-critic).

To search in single precision, use [`table.to_f32()`](accelerator.md#choose-table-precision). Add `compensated=True` to reduce rounding errors during backup.

### Expand Python States on Demand

`arbolearn_native.Recurrent` runs the [batched host driver](#predict-a-batch-on-the-host). It needs only the installed wheel. The [callback example](details/device-bindings.md#expand-states-on-demand) evaluates each distinct edge once for two roots with separate budgets. It then enumerates the model and checks that table search gives the same answer.

Keep states immutable. With `key=`, supply a collision-free unsigned 64-bit ID for each live state. Terminal states need no key. Omitting the key allows opaque objects without IDs. Use `chance=True` on a chance prediction and on the model when chance first appears below the roots. A missing action has prior `None`. A zero prior is a legal action. Every transition uses the same player order. Python exceptions propagate to the caller.

The CPU tree holds the Python states and calls Python only for new predictions. Rust runs selection and backup outside the interpreter. Use `workers=4` to allow up to four CPU workers. `arrays=True` and `targets_for=player` work as for `Table`.

Pass `batch_limit=32` to `Recurrent` or `Recurrent.from_columns` to [limit each model call](#predict-a-batch-on-the-host). This includes the final partial batch. When enumerating a finite model, the smaller of this limit and the `materialize` argument applies.

For a NumPy simulation use `Recurrent.from_columns(initial, expand)`. Supply an `ArrayPrediction` with numeric states `[B, ...]`, player indices `[B]`, values `[B, P]`, a Boolean legal mask and weights `[B, A]`, and optional Boolean chance flags `[B]`. The callback receives the requested states, action indices, rows and visits as [read-only arrays](../../crates/device/python/python/arbolearn_native/_arrays.py). Return an `ArrayTransition` with child predictions, rewards `[N, P]` and discounts `[N]` for the `N` requested edges. Preserve the state data type and shape after the first axis. Set `cache=True` only when identical state bytes and action imply identical predictions. Leave caching off for padded extended-precision floats. See the [callback timings](../performance/recurrent.md) and [NumPy example](../../crates/device/bench/recurrent.py).

Use `structured=True` for a nested state. For example, keep an integer stone count and the current player in separate arrays as in the [take-away comparison](../../crates/device/bench/recurrent.py). The [record layout](../../crates/device/python/python/arbolearn_native/_states.py) accepts dictionaries, tuples, named tuples, lists, and optional `None` fields. Each array needs the same leading dimension. Keep the tree of fields and each data type fixed. The callback receives read-only views. Copy them before mutation or before passing them to a library that needs aligned contiguous inputs. Cache keys include all leaf bytes, with fields in the order of the initial state.

`ArrayPrediction.from_logits(state, player, value, legal, logits)` ignores masked padding before scaling. The Rust counterpart is [`Prediction::from_logits`](../../crates/device/src/recurrent.rs). Finite logits receive weights relative to the largest legal one. A legal slot with negative infinity receives zero weight. All zero weights at a decision give the uniform fallback. A chance node with legal outcomes needs positive total weight. For custom Rust dynamics use `nn::logit_weights` and restore the unavailable slot marker after computing the weights.

### Enumerate a Finite Callback

Use [`BatchedModel::materialize`](../../crates/device/src/recurrent/materialize.rs) in Rust or `Recurrent.materialize(max_states, batch_limit=1024)` in Python. The callback must define a finite model with deterministic transitions for each state and action. A chance node can still represent a random outcome. Use `key=` for Python objects or `cache=True` for array callbacks. Include any history or time remaining that changes the dynamics. Equal live keys must have the same player, chance flag, values, and normalized priors.

Enumeration visits each legal edge once in discovery order, including actions with zero prior. A request's row is its parent table index and its visit is zero. The state limit includes each initial position and every distinct new state. Initial indices stay fixed, even when two positions share a key. Terminals with identical predictions share a row without calling the key function. A conflict, an invalid prediction, or a state beyond the limit discards the partial table.

With an existing [`ModelPlanner`](../../crates/device/src/planner/model.rs), call `planner.materialize(&observations, max_states, batch_limit, key)?`. The key function sees the underlying model handle. Use the identity of the simulated state. A pool index can change on every visit. The table includes all actions from each prediction, so reapply any additional root exclusions when searching. The planner keeps handles until the traversal ends. A plain `BatchedModel` can drop each generated child after expanding all its slots, retaining its key.

For [lower peak memory](../performance/tables.md#enumerate-a-callback-in-single-precision), use `materialize_f32` on `BatchedModel`, `ModelPlanner`, or Python `Recurrent`. Each edge goes directly into single precision. The builder retains full predictions for identity checks, then narrows the values and normalized priors. Python accepts `compensated=True` and uploads only the final compact table for `cuda=0`. Try `python3 examples/accelerator/take_away.py --backend materialized --precision f32 --device cpu --workers 4`. Replace `--device cpu --workers 4` with `--device gpu` for CUDA. The same simulator also works with `--backend callback` for live expansion.

Use `workers=4` for a CPU table or `cuda=0` to upload it once. The [measurements](../performance/recurrent.md#repeated-discrete-states) include the cost of enumeration. Rebuild the table if the model changes. For a large or infinite state space, use the original callback for only the requested edges.

### Run an Affine Model

The AArch64 default groups models with one through 16 actions and at least 64 state features. Each CPU worker needs at least 16 roots in its current block, or eight for widths of 192 and above. Other CPU builds default to inline prediction.

On CPU pass `schedule="inline"` for one tree at a time or `schedule="batch"` for grouped predictions. Both support `workers` and all three tree precisions. The [width comparison](../performance/recurrent.md#ordered-host-projections) includes the cost of gathering and scattering model inputs.

In Python pass nested lists or arrays in the same [matrix layout](#fit-affine-dynamics). Omit the head for uniform priors and zero bootstrap. The [pricing example](details/device-bindings.md#run-an-affine-model) checks the returns from selling now or waiting one step.

Use `cuda=0` on the constructor to keep the parameters on a GPU, or `workers=4` for CPU batches. The [benchmark](../performance/recurrent.md#distinct-continuous-states) checks both against a JAX implementation and a NumPy predictor without repeated states.

### Run a Recurrent Snapshot

For changing observations, [pack the network once](latent.md#reuse-one-network-across-decisions). For a fixed batch use [`Recurrent::from_latent`](../../crates/device/src/nn/_latent.rs) with encoded histories, or `arbolearn_native.Latent` from [Python](latent.md#call-from-python). A GPU model can borrow the host roots with `cuda` or take ownership with `into_cuda`. The latter drops host copies of model weights and hidden states after upload. The search reads only the parent state, action, and frozen parameters. See the [recurrent comparison](../performance/latent.md#device-search) for how model width affects throughput.

### Group CPU Projections

Use `Recurrent::with_grouped_projections(true)` to share matrix loads across independent trees on each worker. Use `false` to complete one tree at a time. In Python use `schedule="grouped"` or `schedule="tree"`. [Automatic grouping](../../crates/device/src/nn/_latent.rs) starts at hidden width 96 on AArch64 and x86-64 and 192 elsewhere. Grouping requires projection storage, at least two trees on the same worker and at least 16 coordinates. A [short final tile](../../crates/device/src/nn/_latent/rows.rs) handles any remaining coordinates. Both schedules preserve the order of every dot product. The [CPU measurements](../performance/latent.md#group-independent-trees) compare them on the same inputs. For the activation function and how to select scalar math, see [CPU precision](../performance/latent.md#cpu-precision).

### Select a CUDA Kernel

Static table traversal and deep projections of a retained forest assign one thread to each independent tree. A block has 32 threads. With few trees the [row mapping](../../crates/device/src/kernel/rows.rs) uses fewer active lanes per block to spread work across the multiprocessors. With many rows it fills the blocks. This is internal to the backend. It does not parallelize the branches of one search. The [timings](../../crates/bench/compare/compute/parallel/spread/README.md) distinguish a prepared table, an existing forest, and the full call from upload to labels. A short step on a large batch may take longer.

For a validated recurrent snapshot, `CudaModel::with_schedule` accepts `cuda::LatentSchedule::Auto`, `Thread`, or `Warp`. In Python pass `schedule="thread"` or `schedule="warp"` to `Latent` on CUDA. The default selects by tree precision, total batch size, and hidden width. A bounded search uses the original batch size on every block, including a short final block. A thread per tree keeps many trees in flight. A warp per tree divides dense layer outputs among 32 threads and leaves tree updates to lane zero. Neither schedule splits a search over devices. Use `--compare-kernels` in [the benchmark](../performance/latent.md#device-search) to check both on your hardware. User-supplied `Dynamics` implementations run one thread per tree by default.

### Parallelize a Custom Transition

For a wide transition, implement [`WarpDynamics<S>`](../../crates/device/src/cuda/warp.rs) alongside `TypedDynamics<S>` or `Dynamics`. Opt in with `model.cuda(0).with_warp_dynamics()`. The [affine model](../../crates/device/src/nn/affine.rs) provides both versions. It assigns complete output coordinates to lanes, so each dot product still accumulates inputs in the original order. The [test model](../../crates/device/src/cuda/tests/cooperative.rs) also handles chance nodes and sparse legal actions.

To evaluate a frozen one-hidden-layer ReLU head, call `nn::mlp` in the scalar transition and `nn::warp_mlp` in the warp transition. Both consume the same packed weights. Synchronize any features produced across lanes before calling `warp_mlp`. All lanes participate, receive the same validity flag and see the complete output on return. Lane zero can then apply the legal mask and `nn::logit_weights`. See the [paired implementation](../../crates/device/src/cuda/tests/cooperative/head.rs) and [timings](../performance/recurrent.md#share-a-relu-head-across-a-warp).

Each new edge gets one warp. Lane `k` can write outputs `k, k + 32, …`. Call `sync_plane()` before reading another lane's results. Every lane in the warp must participate in the same collectives. Different warps can stop at different depths. A block-wide barrier inside the transition can deadlock. The caller reads the return tuple from lane zero. The child, reward, value and prior buffers are shared. An invalid state coordinate on any lane fails the transition, including at the horizon.

The same [traversal](../../crates/device/src/kernel/model/warp.rs) handles the validated latent model and custom predictions. Custom transitions receive original action IDs and global row numbers even with a compact action list or a short final block. Rebinding roots and switching the tree to `f32` preserve the selected kernel and state type. Compare the ordinary and cooperative versions on fixed roots before enabling the latter in a training loop.

A frozen recurrent model can reuse the hidden matrix product for sibling actions. Use `with_projection_limit(n)` before uploading a model or pass `projection_limit=n` to the Python constructor. This stores up to `n` products per tree, each with one double per hidden coordinate. Zero disables the cache. In [mixed batches](cuda.md), each tree retains its own limit even when another root has zero visits. Entries expire at the end of each search. Reusing a prepared buffer never reuses a prediction from another call.

For a single-player model with positive discount, the [CPU default](../../crates/device/src/recurrent.rs) allows up to 128 cached parents and 256 KiB per tree. A one-step horizon needs at most the root. At deeper horizons the cache starts at hidden width 16 on AArch64 and 32 elsewhere. For example, at width 512 the byte limit allows 64 entries. [Grouping](#group-cpu-projections) has its own width threshold.

On CUDA widths below 32 skip the cache. Wider models use just the root with the thread kernel and up to 32 nodes with the warp kernel, reduced to eight above 2,048 roots. The default skips reuse at zero discount. One-step search needs at most one entry. `CudaRollout::tree_bytes` includes these entries. See the [measurements](../performance/latent.md#share-a-matrix-product-across-actions) before raising the limit.

## Use the Same Root Rule

[`root::Rule`](equivalence.md#choose-one-rule-for-the-root) is independent of `arbolearn_device::Config::rule`. The first weights evidence after search. The second controls which branch gets the next visit. The default `improved` policy can include completed values with no visits. An explicit rule on search output uses visited slots only. Enable `search_single_action` for forced moves and give every decision a positive budget. Use the original report for chance nodes, terminals, and zero-budget decisions.

- `outcome.targets_with(player, rule)` returns a sparse target on the chosen coordinate. `columns.targets_with(player, rule)` keeps the full width, with zeros outside the visited support. `columns.into_root_scores(player)` retains the input to several rules. On CUDA, `prepared.run_roots(player)` performs a fresh search and takes the snapshot on the device. Drop the search workspace or run another search without disturbing it. Only one status word per row needs to return before the snapshot is ready.
- For a runner use `table.planner(config).with_rule(rule)`. The acting coordinate chooses the distribution. All players' values use that distribution. `planner.play = Play::Improved` samples it. `Play::Mode` chooses the first maximum of the target. The original recommendation stays in `info.action`. To use it as a label too, choose `with_target(Target::Recommended)`. A planner also implements `ActionEvaluator` directly for a utility that represents all coordinates. Use `planner.for_player(p)` to project a replay query onto just one player. An explicit rule requires a visit to the recorded action.
- For external Q matrices, `TargetColumns::from_scores` accepts a width and flat row-major slices. Add `_parallel` to specify the worker limit or use `write_policy` with existing storage. `values` needs one scratch row per worker. `CudaRootBatch::from_scores` uploads once. `read` and `read_values` return immutable host buffers. `run` and `values` give ordinary vectors.

The Rust `pool` feature keeps a private worker pool per calling thread. It is on by default in the Python wheel and off by default for the Rust library. `workers` counts the caller. Each pool can grow to the largest request so far, capped by available parallelism on its first parallel call. Calls with fewer workers limit active jobs even if idle threads remain. Call `arbolearn_device::release_workers()` or `arbolearn_native.release_workers()` on that thread between jobs or after changing its CPU affinity. Without a pool, parallel calls use scoped threads.

The Python binding takes an owned snapshot of scores, masks, and counts. Use `argmax=True` to select the first eligible maximum in slot order. Omitting the rule splits ties evenly. Forests accept the option independently for `interior` and `root`. Use aligned contiguous NumPy arrays of type `float64`, `bool`, and `uint32` to reduce copies. The CUDA constructor `CudaRootBatch::from_owned_scores` accepts owned vectors and can mask padding in place. Returned arrays are read-only and retain the storage even after another search. For one-shot values use `root_values`. On CUDA the binding reuses [up to 64 MiB of idle transfer buffers](../performance/targets.md#fresh-inputs-on-hw5). Call `release_root_staging()` to drop them.

The [Python examples](details/device-bindings.md#compare-root-rules) compare rules on the same table or `Latent` snapshot and on external scores. Use the player who should determine the target. Split the batch if that index varies.

With external arrays, supply a nonempty rectangle of scalar Q values. Counts must fit in unsigned 32-bit integers. Masks are boolean and exclude arbitrary padding. An eligible score must be finite even when it has no visits. The default is greedy with uniform ties. Choose one of `visits`, `epsilon`, `temperature`, or `elite` per call.

Use `arrays=True` on the target call for read-only NumPy results. With lists the module needs only the standard library. Set `workers` on a CPU call to share independent rows. Set `cuda=0` at construction to keep inputs on GPU. Returned arrays retain their own storage across calls. A copy can release pinned storage when saving many results. See the [measured costs](../performance/targets.md) for cold inputs, retained batches, and end-to-end search.

## Reuse a Searched Tree

Use [`Forest`](../../crates/device/src/forest.rs) when the decisions **inside** each tree should change too. Call `search_forest` on a [single- or double-precision table](accelerator.md#choose-table-precision), a recurrent model, a batched callback, or a [`ModelPlanner`](../../crates/device/src/planner/model.rs). For the planner, pass a sequence of `(seed, observation)` pairs. The model can release all state handles before the first [revaluation](planning.md#evaluate-the-same-tree-again). The original recommendations and six result fields stay available through `columns()`. For a widened single-precision report without a forest, `columns.normalized_improved_decisions(1e-6)` returns training labels under the normalized policy.

A pass backs up visited edges in reverse allocation order. Each interior decision uses its own player's scores. The selected `player` is the coordinate returned at the root. Chance probabilities are conditional on visited outcomes by default. Use [`TreeRule`](planning.md#evaluate-the-same-tree-again) on CPU or CUDA to preserve predictions on incomplete branches. The [Python example](../../crates/device/python/tests/test_completion.py) uses `trees.revalue(complete_chance=True, keep_prediction=True)` and the same options in the `interior` dictionary for `targets` or `decisions`. Visits, masks, and the original trace decay stay fixed.

In the [retained tree example](details/device-bindings.md#reuse-a-searched-tree) the only action earns one and leaves the state unchanged. Four steps followed by a prediction of ten give `1 + 1/2 + 1/4 + 1/8 + 10/16 = 2.5`. With several visited choices, `trees.revalue` accepts `use_visits=True`, `epsilon`, `temperature`, or `elite`. The default is greedy. Each expanded decision must cover the requested elite count. Choose an independent outer rule on the returned `RootBatch`. Call `trees.result(arrays=True)` for NumPy views of the original search. Rust callers can keep `forest.shared_columns()` after dropping the trees.

For [prior-weighted updates](equivalence.md#use-the-same-prior-on-a-batch), use `Forest::prior_targets` with an optional KL limit. `PriorUpdate::reverse_kl(beta)` selects reciprocal weights for the root, interior, or both. The [CUDA solver](../../crates/device/src/kernel/revalue/prior/reverse.rs) uses the existing per-lane scratch row and keeps the calculation on the device. For a mixed batch call `Forest::targets(interior, root)` or `targets_parallel(interior, root, workers)`. [`VectorTargets`](../../crates/device/src/forest.rs) fits one root policy per acting player and applies it to **all** coordinates in a single tree pass. Each row retains player order even across a change of turn. The policy has shape `[batch, actions]` and the value has shape `[batch, players]`. The [Python test](../../crates/device/python/tests/test_forest.py) shows how this changes a two-player decision. Both rules default to greedy in Python. Pass `arrays=True` for read-only NumPy views. CUDA transfers just the two label arrays and status. A single-player model keeps its trailing axis of length one. Call [`trees.decisions()`](planning.md#replay-multiple-players) to reuse those labels for several trajectories without transferring them from CUDA.

With the original Q values, use `columns.vector_targets(&actors, rule, workers)` for one actor index per root. Use `columns.freeze_visited::<GeneralSum<2>>(&actors, rule)` for [recorded action queries](planning.md#reuse-fixed-search-results). It borrows Q and counts. If only the policy and baseline are needed, use `labels.freeze::<GeneralSum<2>>()` on the vector labels or `labels.freeze()` on scalar `TargetColumns`. Both borrow the policy matrix.

Use [`improved_decisions()`](../performance/targets.md#change-the-critic-after-search) to keep the original probabilities, even with a zero budget. Attach an independent critic to cover unvisited moves. Each root must be a decision with a completed visit to revalue it. Use `targets_for` alone if only the outer rule changes. With `retain_tree=True`, [`tree_bytes`](../performance/recurrent.md#reuse-the-visited-branches) counts the retained tree planes for every row, excluding results and metadata. For [depth one](../performance/recurrent.md#mixed-players-at-depth-one) or at most one visit per root, the report suffices once the actor is known. The CPU retains four extra bytes per row and CUDA keeps the actor in the report. Deeper CUDA trees and each independent scalar score batch stay on the device. Reading the report transfers all six fields. Calling `revalue` transfers one status word per row. Either operation can report an error from the original device search.

## Return Targets for a Batch

Use [`TraceBatch::new`](../../crates/device/src/returns.rs) with the rows from consecutive calls to `step_batch`. Keep the same number and order of lanes. At each step append the transition from every lane, including the actual last transition before a reset. The estimate callback sees the *following* decision within the same episode. The bootstrap callback gets the final observation at a time limit or at the edge of a window.

An [option](options.md) contributes one row even when it runs several primitive steps. Use the reward and task discount returned by `Options::run_batch` directly. The option includes the internal powers of gamma. Pass the same per-primitive gamma to the outer scan once. At a time limit use the last observation before reset. A natural termination on the same step takes precedence and closes the edge.

For a numerical data set use [`TraceColumns`](../../crates/device/src/returns/columns.rs). A single CPU call to `columns.run(gamma, lambda)?` can read the original slices. Use `run_with` or `prepare_with` and a decoder for another scalar type. Keep borrowed inputs unchanged throughout the call. For repeated calls or an upload, `columns.prepare()?` and `TraceBatch::from_columns` both create a frozen batch. Supply flat slices in time order. Rewards, task discounts, and next state values have shape `[steps, lanes]`. The Q and probability arrays describe the next recorded action, with shape `[steps - 1, lanes]`. Set the discount to zero for a terminal. At an internal time limit supply the value of the final observation, target probability zero, and behavior probability one. The last step has no next action. Omit behavior probabilities for Tree Backup or supply them for Retrace.

Call `batch.run(gamma, lambda)?` for CPU results or reuse an output slice of exactly `steps × lanes` elements with `batch.write_into(gamma, lambda, &mut output)?`. Discard the output after an arithmetic error. Use `let mut gpu = batch.into_cuda(0)` to transfer the inputs once, or `batch.cuda(0)` to keep a CPU copy. Each `gpu.run(gamma, lambda)?` returns a fresh vector in the original time order. To upload new batches repeatedly, [prepare them with `RootStaging::traces`](../performance/returns.md#reuse-the-upload-storage). The CUDA implementation can [split long trajectories at zero weights](../performance/returns.md#split-at-real-boundaries). For uninterrupted trajectories it can [predict and verify every boundary](../performance/returns.md#verify-continuous-trajectories), repeating the ordinary scan for each lane with a failed prediction on the device before downloading the result. Leave the true discounts and action probabilities intact. An artificial cut would change the earlier returns. See the [comparison with RLax](../performance/returns.md) for the cost of transferring inputs and reusing them.

In Python use [`off_policy_returns`](../../crates/device/python/python/arbolearn_native/_returns.py) for a single pass. The `TraceBatch` class accepts matrices in the same order. Pass `cuda=0` to its constructor to use the first GPU. With NumPy installed, `run(arrays=True)` returns a read-only matrix. Compare [one call with two scans](details/device-bindings.md#supply-the-next-action).

### Build Traces from the Same Search

For several recordings of the same scalar policy, [prepare the rule once](../performance/vtrace.md#keep-the-root-policy-fixed) with `RootScores::into_decisions`, `CudaRootBatch::prepare` or `RootBatch.prepare`. The [`TraceSteps` adapter](../../crates/device/src/returns/steps.rs) attaches real rewards and recorded actions to frozen root evidence. It reads the policy expectation, Q, and probability for an action from one snapshot. On CPU use `steps.from_search(&scores, rule, workers)` or `steps.from_scores(...)` for a numerical table. On CUDA use `snapshot.traces(steps, rule)`. The lookup stays on the GPU. Every resulting trace batch owns its data and can run again after switching the rule or dropping the snapshot.

The root for transition t is the observation **after** the step. In `[time, lane]` order, supply one root per transition or use `successors` to map entries to root indices. The same root can occur repeatedly. `next_actions[t]` is the action taken at that successor. Record action indices in the original slot order. A visited action with zero target probability is valid. A live action absent from the snapshot is an error. Do not silently assign an invented Q.

| Boundary | Discount | Successor | Next Action |
|---|---|---|---|
| Continuing | Task discount | Next observation | Recorded slot |
| Terminal or cut with no continuation | Zero | Ignored | Ignored |
| Time limit with continuation | Task discount | Final observation before reset | `-1` |
| Last step of a window | Task discount | Final observation if live | No entry |

The [two-lane example](details/device-bindings.md#compare-tree-backup-and-retrace) compares Tree Backup and Retrace on the same root with two different successor actions. The [RLax comparison](../performance/targets.md#from-root-scores-to-off-policy-returns) includes both algorithms.

### Compute State Targets

Use [`VTraceColumns`](../../crates/device/src/returns/vtrace.rs) for value estimates or [`VTraceSteps`](../../crates/device/src/returns/decisions.rs) to gather them from frozen roots. Each column describes the **current decision** and normally has shape `[steps, lanes]`. This includes the action and behavior probability. For uninterrupted trajectories, [`VTraceColumns::from_path`](../../crates/device/src/returns/vtrace/path.rs) takes one `[steps + 1, lanes]` baseline array. In Python omit `next_values` from `vtrace`, `gae`, `TraceBatch.vtrace` or `AdvantageBatch`. The last row holds bootstrap values. Supply both prediction columns when the prediction at a time limit differs from the initial value after a reset. Both clipping thresholds are one. In Rust, add `bootstrap_roots: None` to existing `VTraceSteps` literals to keep fixed bootstrap values. The [edge identity](equivalence.md#correct-the-current-decision) explains why terminal actions still need a valid probability.

For typed recordings, [`DecisionSteps::from_indexed_transitions`](../../crates/device/src/returns/decisions/recorded.rs) takes the current root, slot, and behavior probability from each transition. The final observation supplies a separate root index at a live cut or window end. [Compare the Rust results by lane](../performance/vtrace.md#check-variable-duration-decisions) or [use the Python binding](details/device-bindings.md#compute-state-targets).

For `RootBatch.vtrace` supply `roots=` to reuse a row or change the order. By default each decision reads the next row. Set `cuts` at live time limits. Supply either `bootstrap` with final values before reset or `bootstrap_roots` with indices into the same prediction table. A live last step uses the same source. The indexed form also refreshes the final values when [replaying with a new policy](planning.md#replay-multiple-players). In `vtrace` or `TraceBatch.vtrace` with explicit values, put the final value directly in `next_values`. Omitting both probabilities gives an ordinary on-policy lambda return. For advantages use the [centered path](#compute-advantages) to retain precision when the return nearly equals the baseline.

For one CPU scan `vtrace` reads aligned contiguous NumPy columns directly. To divide independent lanes across CPU workers, use `VTraceColumns::run_parallel` or `advantages_parallel`. The Python `workers` option on `vtrace` and `gae` includes an input copy for large parallel scans. Keep the arrays unchanged until the call returns. A frozen batch can be scanned at multiple discounts and decay rates on CPU or CUDA. Inspect `input_bytes` for the numeric payload excluding column and allocator padding. Each row uses two numbers for plain edges, four for shared predictions, or five for independent predictions. A CUDA search with `targets_for` keeps the root statistics on the device. See the [V-trace comparison](../performance/vtrace.md) for transfers and timing.

### Compute Advantages

[`VTraceColumns::advantages`](../../crates/device/src/returns/vtrace.rs) accumulates the [centered rewards](equivalence.md#change-the-baseline) of a trajectory. Omit the probabilities for generalized advantage estimation (GAE). Provide both for clipped V-trace advantages. With cuts, use the same final observations as for state targets. Gamma changes the centered reward, so freeze it when preparing [`advantage_edges(gamma)?`](../../crates/device/src/returns/vtrace.rs). Pass `1.` for the discount in the subsequent `run(1., lambda)?` calls.

In Python use `gae` or `vtrace(..., advantages=True)` for a single evaluation. [`AdvantageBatch`](details/device-bindings.md#compute-advantages) freezes gamma and accepts a new trace decay on each run. The same API accepts lists with no optional packages or NumPy arrays with `arrays=True`. A CUDA wheel also accepts `cuda=0`.

To use the same roots for either calculation, pass [`VTraceSteps`](../../crates/device/src/returns/decisions.rs) to `advantages_from_search` or supply a score table to `advantages_from_scores`. In Python call `RootBatch.advantages` as in the [state target example](details/device-bindings.md#compute-state-targets). These methods gather the recorded action probabilities and baselines once. The CUDA [lookup](../../crates/device/src/cuda/targets/traces.rs) keeps the policy and scores on the device and writes the two edge planes there. The recorded actions must be eligible even at zero discount. Setting gamma to zero removes the need for final predictions.

For an existing path of [`Backup`](../../src/utility.rs) values, use [`TraceBatch::from_edges`](../../crates/device/src/returns/edges.rs). Each lane ends with zero continuation. Fold a nonzero bootstrap into the last edge or include it as a final reward. Keep both factors at one for the original path. This representation stores only two planes. See [measurements and precision limits](../performance/vtrace.md#generalized-advantages).

### Keep Small Rewards on Long Paths

Even an ordinary single step can need the original predictions. For a return `G` close to the action prediction `Q`, the [host](../../crates/device/src/returns/columns.rs) and [CUDA](../../crates/device/src/returns/kernels.rs) use the edge `(r + d V) + (d c)(G - Q)` when `|G - Q| ≤ sqrt(ε) |Q|`, where `ε` is the binary64 machine epsilon. This subtraction is exact in that range. Every nonzero residual still contributes. With `r = 0`, `d = c = V = 1` and `Q = 2^54`, rounding `V - Q` first loses the entire unit. Returns `G = Q` and `G = Q + 4` must give 1 and 5.

With a shared state prediction `V = Q` the same choice matters after an opposing reward. For `r = -Q`, `d = 1`, `c = 0.1` and `G = Q + 4` the answer is 0.4. The [layout test](../../crates/device/tests/vtrace/cancellation.rs) exercises borrowed, prepared, shared, copied, parallel, and device inputs. Far from the prediction, use the affine intercept with the scaled residual `(1 - c) V` when `V = Q`. That form preserves a small realized return when `c = 1`. See the [cost of the numerical check](../performance/returns.md#cancellation-within-one-step).

The default scan stores one number per continuation. Use [`TraceBatch::run_compensated`](../../crates/device/src/returns/compensated.rs) on the host or the [same method on CUDA](../../crates/device/src/returns/kernels/compensated.rs) when cancellation between steps matters. In Python each call to `TraceBatch.run` and `AdvantageBatch.run` can select [this mode](details/device-bindings.md#keep-small-rewards-on-long-paths).

The reverse pass carries one extra number per lane, as in [`Continuation`](../../src/utility/_continuation.rs). It still rounds each output to a double. It cannot correct a reward or a local advantage already rounded before the scan. On long CUDA trajectories the scan can split at cuts, or predict and verify tile boundaries. Both the value and the correction have to agree at every predicted boundary. A [repair pass](../performance/returns.md#verify-continuous-trajectories) replays each marked tile and every tile whose right continuation changes. Each lane skips verified spans independently. Compare the [costs and limits](../performance/vtrace.md#keep-a-rounding-correction) for your shape.

## Choose a Backend

Use the [Rust graph](graph.md) for transpositions, history-dependent proofs, or reuse across moves. Fixed-width Rust kernels suit small recurrent functions, known finite models, and independent trees. The [optional JAX backend](accelerator.md) accepts JAX-native batched functions, structured state, and more device types. The [verification plan](../verification.md#when-to-reconsider-the-jax-backend) separates output agreement on shared workloads from the choice of backend for a new model.
