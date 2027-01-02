# Learning Parameters

The [parameter ledger](../../parameters.md) counts manually selected algorithm scalars. This inventory records fixed choices too. **Required** means required on the selected path. **Off** means opt-in. Task data, random draws, fitted weights, recorded probabilities, and counters are inputs or state. A training script can turn a resource limit into a tuning choice by selecting it for return.

Use the [`learning` feature](../../../src/learning.rs) for borrowed batches, linear estimators, and schedules. The [`rl` feature](../learning.md) includes these and adds interaction and replay. The [search inventory](../search-parameters.md) covers allocation, root rules, sampled proposals, and device search. Choose separately which policy acts, which supplies a target, and which evaluates that target. [Burn](../../../crates/burn/src/lib.rs) and [validation](../../../crates/validation/src/lib.rs) are optional.

## Data and Supervision

The [shared learner](learning-systems.md) takes borrowed rows. The caller sets the task, order, and number of passes. The [reinforcement learning exports](../../../src/rl/training.rs) reuse the learner, order, views, and rate schedules. Count a shared setting once.

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| [`split`](../../../src/learning/_data.rs) `rows`, `held_out`, `rng` | Task, resource | Required | Shuffle independent rows once. Reserve a positive count smaller than the dataset. Split correlated groups before making windows. |
| [`grouped_folds`](../../../src/learning/_folds.rs) `count`, `rows` | Task, resource | Off | Choose at least two folds and supply at least that many independent groups. Every group connected by shared keys stays in one fold. |
| [`EpochOrder::flat`](../../../src/learning/_order.rs) `rows` | Task | Explicit | Shuffle all row indices without replacement using a caller stream. |
| `EpochOrder::branches` `widths` | Task, algorithm | Off | Take one child per active parent per round. Every child appears once per epoch. |
| `EpochOrder::restore_order` `saved` | Resource | Off | Restore a permutation of the existing pool. Keep the caller's stream state and next offset as well. |
| [`EpochOrder::cursor`](../../../src/learning/_order/cursor.rs) `sampling` | Resource | Off | Give a fixed pool a dedicated shuffle stream and draw its first permutation. |
| `BatchCursor::try_step` `size`, `apply` | Resource, algorithm | Explicit | Limit the next batch and supply its update. The final batch stops at the epoch boundary. Use the same size for an exact retry. |
| `BatchCursor::from_state` `state` | Resource | Off | Restore order, sibling counts, shuffle stream, position, and progress without a new draw. Pair with the learner from the same update. |
| [`Standardizer::fit`](../../../src/learning/_standardizer.rs) `rows` | Task | Off | Estimate the center and population deviation from the training partition. Exclude held-out features. |
| `Standardizer::from_moments` `center`, `deviation` | Task | Off | Restore the frozen transform with the model. A zero deviation maps the feature to zero. |
| [`KMeans::fit`](../../../src/learning/_kmeans.rs) `rows`, `clusters`, `rng` | Task, resource, algorithm | Required | The cluster count trades resolution against the number of observations per cluster. Initialization uses the caller's stream. |
| `KMeans::from_clusters` `clusters` | Task, resource | Off | Resume with the saved centers and counts. A zero count lets the next assignment replace that center. |
| [`train_batches`](../../../src/learning/_data.rs) `learner`, `rows`, `size` | Task, resource, algorithm | Required | Consume the iterator for one update per nonempty batch, including the short tail. Tuning the positive batch size adds a scalar. |
| [`evaluate`](../../../src/learning/_data.rs) `model`, `rows`, `score` | Task | Required | Average one score per row under a fixed model. Negate a loss when maximizing. |
| [`evaluate_batches`](../../../src/learning/_data.rs) `model`, `rows`, `size`, `predict`, `score` | Task, resource | Required | The positive batch size bounds rows per prediction call. Give each row one score in input order. |
| [`log_loss`](../../../src/learning/_classification.rs) `logits`, `class` | Task | Required | Score a zero-based class in natural log units. |
| `cross_entropy` `logits`, `target` | Task | Required | Normalize nonnegative target weights of positive total mass. Zero target weights leave the classes in the prediction. |
| [`cyclic_views`](../../../src/learning/_views.rs) `batches`, `views`, `stride` | Task, algorithm | Off | Each sample ID cycles through all views. The stride and positive view count must have greatest common divisor one. |
| `alternating_views` `batches`, `views`, `stride` | Task, algorithm | Off | Alternate the original with transformed views. Use at least two views and a stride sharing no factor above one with `views - 1`. |
| `balanced_views` `batches`, `views` | Task, resource | Off | The view count must be a power of two dividing the positive batch width. Keep the full schedule because later rows can affect earlier assignments. |
| [`Supervised::new`](../../../crates/burn/src/supervised.rs) `network`, `device`, `objective`, `rate` | Task, resource, algorithm | Required | `CrossEntropy` normalizes each row of nonnegative class weights with positive mass. `MeanSquaredError` averages over all elements. One Adam update uses a positive finite rate in `f32`. |
| [`Supervised::with_heads`](../../../crates/burn/src/supervised.rs) `network`, `device`, `heads`, `rate` | Task, resource, algorithm | Optional | Partition output columns into consecutive blocks by width and objective. Sum the means without extra tuning weights. One Adam update trains all heads. |
| `Supervised::set_replicas` `devices` | Resource | Primary only | Supply additional devices. Reuse prepared rows with matching widths, objective, and active device layout. |
| `Supervised::update_with_rate` `rows`, `rate` | Task, algorithm | Off | Override the rate for one update on borrowed rows. Keep the Adam moments and configured rate. |
| `Supervised::fit_prepared` `batches` | Resource | Off | One update per batch at the configured rate. Grouping determines how much work can fail together and how many losses wait for a host read. |
| `Supervised::update_prepared_with_rate` `batch`, `rate` | Task, algorithm | Off | Apply the same override to prepared tensors. Save any schedule position separately from the checkpoint. |
| `Predictor::with_batch_size` `rows` | Resource | One pass per nonempty request | Fix the positive inference batch size for independent rows. Pad the last block with valid rows and discard extra outputs. |

## Interaction and Behavior

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| [`Runner`](../../../src/rl/_runner.rs) `seed`, `limit` | Resource | Seed required, no limit | Separate reset, dynamics, and policy streams. A positive time limit truncates at the actual final observation. Termination closes the return. |
| [`collect_batch`](../../../src/rl/_runner/_batch.rs) `horizon`, lanes, [workers](../../../src/rl/_runner/_batch/_pool.rs) | Resource | Caller | Steps per lane and concurrency. Keep one chronological stream per lane. Collection width, prediction width, and optimizer batch size are independent. |
| [`rl::evaluate`](../../../src/rl/_evaluation.rs) `seed`, `episodes`, `max_steps`, batch `width` | Resource | Required on use | Match starts, horizons, and counts when pairing reports. Episode reward sums use the environment reward, which may differ from the discounted training objective. |
| [Wrappers](../../../src/rl/wrappers.rs) `depth`, `count`, initial memory, maps, potential | Task, algorithm | Off | Stack frames, repeat actions, augment state, or transform feedback. Repeat and shaping use the learner discount. An outer time limit counts outer decisions. |
| [`Options`](../../../src/rl/options.rs) `controller`, `gamma`, `limit`, remaining steps, interrupt | Task, resource | First three required | `Input::with_limit` can lower the primitive count for one decision. `Input::with_remaining` and [`OptionEnv::with_primitive_limit`](../../../src/rl/options/_execute/_environment.rs) cap the episode. Charge actual duration. See [limit precedence](../options.md#execute-or-simulate). |
| [`Skills`](../../../src/rl/options/_skills.rs) paths, `slots`, `baseline`, `bootstrap` | Task, resource | Off | Discover recurring goals on at least two positive paths. Fit from signed gains. Refinement and validation keep positive mean advantages only. These checks provide no confidence level. |
| [`ValuePolicy`](../../../src/rl/control/_values.rs), `FrozenPolicy` `selection`, optional critic | Algorithm | `Sample`, own values | `Mode` breaks ties in slot order. A separate critic evaluates the selected distribution. A fixed selector may need no scores. |
| [`Collector`](../../../src/rl/control/_collector.rs) `exploration` | Algorithm | Off | With uniform exploration probability `e`, record `(1 - e) * p(action) + e / legal_count` even on a replacement draw. Keep the original teacher label separately. |
| [`Guarded`](../../../src/rl/control/_guard.rs) policy, baseline, joint bounds | Task, algorithm | Off | Constrain the play distribution using the baseline continuation at the remaining horizon. Adding exploration afterward can violate the constraint. |
| [`QTable`](../../../src/rl/control/_table.rs) `initial` | Algorithm | 0 | Unseen state-action values in return units. Optimism depends on the task. |
| [`TableLearner`](../../../src/rl/control/_table/_learner.rs) `alpha`, `gamma`, `policy`, optional `critic` | Algorithm, task | First three required | Effective rate including row weight in (0, 1]. Repeated pairs see earlier updates. Q-learning uses greedy targets. Expected SARSA needs a successor rule. A second table stays fixed during the batch. |

## Return Estimates and Reanalysis

[`TraceConfig`](../../../src/rl/returns/_reanalyze.rs) configures recorded paths. The [scalar return functions](../../../src/rl/returns.rs) also accept the discount and decay directly. Compute sequence targets before shuffling.

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| `TraceConfig` `gamma` | Task | 1 | Multiply the environment continuation by this factor in [0, 1]. Match the task in the learner, model, shaping, repeated actions, and multi-step queue. |
| `TraceConfig` `lambda` | Algorithm | 1 | Continuation weight in [0, 1]. Zero bootstraps after one edge. One follows the available path subject to cuts and off-policy corrections. |
| `TraceConfig` `seed` | Resource | 0 | Add the row index with wrapping arithmetic. Skipped rows preserve later seeds. |
| `TraceConfig` `batch_limit` | Resource | `None` | Optional positive limit on simultaneous target queries. Independent of the number of learning rows. |
| `NStep` `horizon` | Algorithm | Required | Positive queue length in decisions. Use one queue per environment. Pass the same gamma to the downstream one-step update. |
| [`ReturnFit`](../../../src/rl/returns/_adaptive/_fit.rs) `limit`, reference | Resource, task | Required | Double the depth from one and always include the exact cap. Fit one convex mixture of depths by mean squared error across players. Start at one step. The best single depth favors the shorter tie. |
| [`Trace`](../../../src/rl/returns/_off_policy.rs) `target`, `behavior` | Task, algorithm | Behavior absent for Tree Backup | Multiply lambda by the target probability for Tree Backup or by `min(1, target / behavior)` for Retrace. Use the successor action. Behavior must be positive when used. |
| [`VTrace`](../../../src/rl/returns/_vtrace.rs) likelihoods, optional `PolicyCost` | Task, algorithm | Unit on-policy ratio, no charge | Correct the current action. Both ratio caps are one. A regularized state value includes its own charge. The action value excludes it. |
| [Device traces](../../../crates/device/src/returns.rs) `gamma`, `lambda`, lanes, cuts, precision | Task, algorithm, resource | Explicit factors | Use the same rule and lane boundaries as on the host. [Prepared advantage edges](../../../crates/device/src/returns/vtrace.rs) already contain gamma. Scan them with `run(1., lambda)`. Compensated scans are optional. |

**One discount per primitive step.** A multi-step transition already includes the intermediate discounts. A closed return label passed to `update_returns` has no further bootstrap. A modeled continuation and gamma together define an edge. Reapplying gamma to that edge changes the objective.

**Decay has three scopes.** [Online search](../search-parameters.md) can transform decision edges. A [retained tree](../../../src/root/_tree/interior.rs) can mix in its predictions again. Decays of 0.5 on both give 0.25 on a shared decision before coverage weighting. A replay trace separately weights the recorded trajectory. Use unit decay on an already transformed component unless compounding is intentional. [Adaptive return plans](../adaptive-returns.md) need separate reference outcomes at matched starts, actions, and cuts. Independent references can still lead to poor choices in small samples.

**Pay the prior cost once.** A [`PriorUpdate`](../../../src/root/_prior/limit.rs) needs an inverse temperature in reciprocal score units. Its optional KL cap is in natural log units per eligible decision. Zero-prior slots stay excluded. [`Soft` and `Transfer`](../../../src/root/_prior/value.rs) divide the selected divergence by the original positive coefficient, even when the cap lowers the effective coefficient. Zero coefficient or zero cap preserves the conditional prior for free. Keep the same objective through the critic, reanalysis, and target learner. [Calibrating](../../../src/root/_prior/fit.rs) an exponential update still needs a ceiling and held-out roots.

## Replay and Update Frequency

[`ReplayConfig`](../../../src/rl/training.rs) requires five positive counts. Supply them directly, use a fixed dataset or [derive the schedule from a budget](../tuning.md#plan-online-replay-from-a-budget).

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| `ReplayConfig` `capacity` | Resource | Required | Number of recent rows in the [FIFO buffer](../../../src/rl/_replay.rs). Changing capacity also changes data age. |
| `ReplayConfig` `warmup` | Algorithm | Required | First trigger in accepted rows, at most capacity. Independent of optimizer warmup. |
| `ReplayConfig` `every`, `updates` | Algorithm, resource | Required | After warmup, each group of `every` accepted rows schedules `updates` learner calls. Delaying pending work changes the buffer seen by the learner. |
| `ReplayConfig` `batch_size` | Algorithm, resource | Required | Draws with replacement per update. May exceed occupancy. Steady draws per new row equal `updates * batch_size / every`. |
| [`ReplayConfig::offline`](../../../src/rl/training/_budget.rs) `rows`, `updates`, `batch_size` | Resource, algorithm | Off | Load the complete dataset, then draw batches with replacement. Capacity, warmup and the next trigger interval equal the dataset length. |
| [`ReplayConfig::from_budget`](../../../src/rl/training/_budget.rs) `rows`, `draws`, `capacity`, `max_batch` | Resource | Off | Stop at the accepted row limit. Each full window spends only its share of draws. The first window must fit in memory. Count actual draws after rounding. |
| [`Reservoir`](../../../src/rl/_replay/_retention.rs) `capacity`, `count` | Resource, algorithm | Required capacity, unit offer | Retain from the whole stream. Optional positive multiplicity affects admission. Slots have no temporal order. Store whole blocks for sequence learning. |
| [`PrioritizedTrainer`](../../../src/rl/training/_priority.rs) priority, correction, `seed` | Algorithm, resource | Positive integer masses | Draw with probability proportional to mass. Use the returned [`uniform_weight`](scheduling.md#sample-stored-transitions) for full correction. The trainer computes it directly from the integer masses. Any partial exponent is caller policy. |
| [Replay windows](../../../src/rl/training/_sequences.rs) `history`, `length` | Algorithm, resource | Required | Context rows and positive learning span. An episode boundary or buffer end can shorten the window. [`reanalyze_starts`](../../../src/rl/returns/_reanalyze/_windows.rs) queries each needed successor once. Correct priorities by sampled start. |
| [Reanalysis](../../../src/rl/training/_reanalysis.rs) teacher, root seed, `reanalysis_limit` | Algorithm, resource | Off, limit `None` | Refresh labels at update time. Preserve behavior. [Overlapping windows](../../../src/rl/training/_reanalysis/_windows.rs) share labels. Reapply the teacher limit after restoring replay. |

[`ReplayConfig::scheduled_updates`](../../../src/rl/training/_budget.rs) counts learner calls due. `ReplayTrainer::completed` counts successful calls. DQN takes one optimizer step per call. The [PPO distiller](../../../crates/burn/src/ppo/_distill.rs) takes `epochs * ceil(samples / batch_size)` steps per call, using the PPO batch size. With 65 replay draws and the PPO defaults, each of four passes processes 64 decisions and then one. The report gives `samples = 65` and `steps = 8`. The learner processes 260 decisions in total. Replay charges 65 draws and one call. The learner rejects a step count above `usize::MAX` before shuffling.

In the [key-grid example](../../../examples/key_grid.rs), eight lanes feed three-step queues. Capacity is 2,048 and the first update follows 128 emitted rows. Each subsequent eight rows trigger one batch of 16. With all 10,000 rows flushed, this gives 1,235 learner calls and 19,760 draws. The example sets exploration to 0.15, the table rate to 0.2, and the [shared discount](../../../examples/common/key_grid.rs) to 0.95. These numbers are a reproducible schedule for that task.

## Finite and Linear Estimators

Each linear fit takes a positive finite penalty. Count a shared penalty once. Include a constant feature for an intercept. [`rl::linear`](../../../src/rl.rs) exports the same estimators as [`learning::linear`](../../../src/learning/linear.rs).

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| [`Mdp`](../../../src/rl/mdp.rs) `start`, branches, legal sets, initial distribution | Task | Branch discount 1 | Each nonempty outcome row sums to one within `1e-10`. Supply starts explicitly for distributional policy comparisons. |
| [`Empirical`](../../../src/rl/mdp/_empirical.rs) states, actions, [`baseline_model`](../../../src/rl/mdp/_policy/_baseline.rs) `minimum` | Task, algorithm | Dimensions required, constraint off | A snapshot needs observations for known legal pairs. A threshold fixes baseline mass below that many real samples. Only protected zero-mass actions may lack samples. Simulated visits add no data. |
| [`lookahead`](../../../src/rl/mdp/_lookahead.rs) `steps`, `rule`, `leaf`, `gamma` | Task, algorithm | Zero leaf when absent | Use a fixed number of decisions. Countdown updates remaining time. Finite policy evaluation also needs the objective horizon. |
| `iterate`, [topological](../../../src/rl/mdp/_lookahead/_components.rs) or [prioritized](../../../src/rl/mdp/_lookahead/_priority.rs) `tolerance`, `limit` | Algorithm, resource | Required | Nonnegative finite residual threshold in return units. Positive work cap counts sweeps, component sweeps, or individual updates according to method. A small residual alone gives no general policy guarantee. |
| [`value_iteration`](../../../src/rl/mdp/_lookahead.rs) | Resource | Automatic | After ten accepted sweeps, [prove strict winners](../../../crates/bench/compare/compute/width/screening/permanent/README.md) on eligible discounted tables. At most three indices and three doubles per state, capped at one eighth of the table payload. Use `dense_value_iteration` for fixed scans without this allocation. |
| [`screened_value_iteration`](../../../src/rl/mdp/_lookahead.rs) | Resource | Explicit option | Same checks, output and stopping rule as `value_iteration`. For long solves with stable winners, spend up to four indices and two doubles per state to skip losing scores one check at a time, including at unit discount. [Timing and limits](../../../crates/bench/compare/compute/width/screening/README.md) include setup. |
| [`Linear::fit`](../../../src/learning/linear.rs) `samples`, `penalty` | Task, algorithm | Required | Use positive feature and output widths. A positive finite penalty applies to all coefficients, including an explicit intercept. Duplicating data changes relative regularization. |
| [`Linear::fit_masked`](../../../src/learning/linear/_mask.rs) `samples`, `penalty`, `allowed` | Task, algorithm | Off | The mask fixes excluded coefficients at zero. Use the same penalty on the free coefficients. |
| [`Linear::fit_classifier`](../../../src/learning/linear/_classification.rs) `samples`, `penalty` | Task, algorithm | Required | Supply zero-based class IDs, at least two output classes, and one positive finite penalty. |
| `Linear::fit_softmax` `samples`, `penalty` | Task, algorithm | Required | Normalize counts or teacher weights per row. Add half the penalty times the sum of squared weights to summed cross entropy. The binary reduction doubles the internal penalty for its single score. |
| [`Linear::fit_policy`](../../../src/learning/linear/_policy.rs) `examples`, `penalty` | Task, algorithm | Required | Normalize priors and targets per decision. Every positive target requires positive prior support. The default readout uses unit inverse temperature. |
| `Linear::fit_uniform_policy` `decisions`, `penalty` | Task, algorithm | Required | Give each available action equal prior weight. |
| [`Linear::fit_preferences`](../../../src/learning/linear/_policy/preferences.rs) `roots`, `penalty` | Task, algorithm | Required | Normalize pairwise outcome gaps per decision. |
| [`Linear::fit_advantages`](../../../src/learning/linear/_advantages.rs) `roots`, `penalty` | Task, algorithm | Required | Center actions within each root. |
| [`Linear::fit_win_loss`](../../../src/learning/linear/_policy/win_loss.rs) `rows`, `penalty` | Task, algorithm | Required | Assign mass `(1 + y) / 2` to the positive outcome for `y` in [−1, 1]. |
| [`Linear::fit_guarded`](../../../src/learning/linear/_guarded.rs) `samples`, `penalty` | Task, algorithm | Off | Protect aggregate baseline error on marked training rows. A held-out improvement still needs independent evidence. |
| [`Linear::fit_rms_limited`](../../../src/learning/linear/_guarded.rs) `samples`, `penalty`, `limit` | Task, algorithm | Off | Cap prediction RMS on marked training rows at a finite nonnegative value in output units. |
| [Tree features](../../../src/learning/linear/tree.rs) rule set, scoring model | Algorithm | Explicit | 7, 9, or 12 features. The base set floors the prior at `1e-12` before taking logs and includes visit backups at decay 0.5 and 0. The first backup supplies value. Retest after allocation changes. |
| [`Regulator::new`](../../../src/learning/linear/regulator.rs) `state`, `control`, `cost`, `effort`, `discount` | Task | Required | Supply linear dynamics, a quadratic state cost, positive effort per control, and discount in [0, 1]. |
| `Regulator::plan` `steps`, `terminal` | Task, resource | Required for finite plan | Back up a positive number of decisions from the terminal cost. |

## Policy Search and Neural Control

The [cross-entropy method](../../../src/rl/evolution.rs) fits a diagonal Gaussian. [DQN](../../../crates/burn/src/dqn.rs) learns action values. [PPO](../../../crates/burn/src/ppo.rs) uses a fresh actor snapshot for each rollout. Their exploration controls have different units and lifetimes.

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| `CrossEntropy` `center`, `deviation`, `seed` | Algorithm, resource | Required | Finite nonempty center, isotropic initial deviation at least the floor. Draw fresh candidates. Compare across generations on separate starts. |
| `CemConfig` `population` | Resource, algorithm | Required | Sample more than one vector per generation. All vectors share the evaluation seed. |
| `CemConfig` `elite` | Algorithm | Required | Positive count below population. Boundary ties share mass. All-equal generation scores preserve both moments. A root rule can replace elite weighting. [Halving](../../../src/rl/evolution/_halving.rs) adds an episode budget. |
| `CemConfig` `floor` | Algorithm | Required | Positive finite minimum per-coordinate deviation, also after distilling stored teacher distributions. |
| `DqnConfig` `rule` | Algorithm | `Rule::Double` | Online selection and target evaluation. `Dqn` selects with the target too. Collection exploration and successor weighting are separate. |
| `DqnConfig` `gamma` | Task | 0.99 | Set to the task discount in [0, 1]. Complete return labels bypass the bootstrap. |
| `DqnConfig` `learning_rate` | Algorithm | 0.001 | Adam step size. A [one-step override](../../../crates/burn/src/dqn/_step.rs) keeps moments. |
| `DqnConfig` `sync_every` | Algorithm | 100 | Positive optimizer steps between target copies. `with_target_sync` overrides only the current step. |
| `PpoConfig` `gamma` | Task | 0.99 | Match the learner discount to the environment and critic. |
| `PpoConfig` `lambda` | Algorithm | 0.95 | GAE decay in [0, 1] across observed steps. Bootstrap at live cuts. |
| `PpoConfig` `clip` | Algorithm | 0.2 | Ratio objective clips at one plus or minus this fraction in (0, 1). |
| `PpoConfig` `deviation` | Algorithm | 0.4 | Fixed positive Gaussian standard deviation before tanh. Both scale and reciprocal must be finite. Categorical policies ignore it. |
| `PpoConfig` `value_weight` | Algorithm | 0.5 | Positive multiplier of the critic mean squared error. |
| `PpoConfig` `learning_rate` | Algorithm | 0.0003 | A rate override spans all updates of one rollout. |
| `PpoConfig` `epochs` | Algorithm, resource | 4 | Positive full passes. Shuffle each pass. |
| `PpoConfig` `batch_size` | Algorithm, resource | 64 | Positive decisions per optimizer step. The last batch can be shorter. |
| `PpoConfig` `normalize` | Algorithm | `true` | [Standardize advantages](../../../crates/burn/src/ppo/_batch.rs) across lanes only when population standard deviation exceeds `1e-8`. |

DQN uses [unit-threshold Huber loss](../../../crates/burn/src/_loss.rs). [Importance weights](../../../crates/burn/src/dqn/_weighted.rs) scale the per-draw losses before averaging over draws. [Prepared batches](../../../crates/burn/src/dqn/_prepared.rs) freeze labels or input rows, masks, and priors. Live successor scores change with training. PPO rollout updates expire old samples. [Supervised distillation](../../../crates/burn/src/ppo/_distill.rs) can replay teacher labels and shares the optimizer, epochs, batch size, and critic weight. Continuous distillation uses the original latent actions and actor weight `1 / (2 * deviation²)`.

## Networks, Loss Weights, and Schedules

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| [`Mlp`](../../../crates/burn/src/_network.rs) inputs, hidden, outputs, seed | Task, algorithm, resource | Required | One ReLU hidden layer. Uniform bounds `±sqrt(6/(fan_in + fan_out))` and zero biases. Custom networks own their architecture. |
| [`ResidualConfig`](../../../crates/burn/src/_residual.rs) `image`, `actions`, `values` | Task | Required | Rows, columns, channels, policy slots, and bounded value outputs. Fit labels in compatible coordinates. |
| `ResidualConfig` `width`, `blocks` | Algorithm, resource | Required | Feature maps and pairs of 3×3 convolutions. Zero blocks keeps the stem and heads. Variances are `2/fan_in` for convolutions and `1/fan_in` for heads. |
| `ResidualNet` `RESIDUAL_SCALE` | Algorithm | 0.5 | Fixed branch multiplier before addition and ReLU. Forward and derivative share the same amplitude. |
| [`PolicyValue`](../../../crates/burn/src/planning.rs) learning rate, encoding, player count, value convention | Task, algorithm | Required on use | Equal weight on masked policy cross entropy and value MSE. Use fixed coordinates or an explicit zero-sum mover head. |
| [Mixed targets](../../../crates/burn/src/planning/_mixed.rs) `root_weight` | Algorithm | Off | For paired targets choose `0 < w < 1`. Add `w * root_mse + (1 - w) * other_mse` to policy loss. Either group alone uses the ordinary joint or separate API. |
| [`Distillation`](../../../crates/burn/src/planning/_distillation.rs) `policy_decay`, rates, `tie_square` | Algorithm | 0, agent rate, off | Subtract `rate * decay * old_weight` on the final policy matrix only. Nonnegative decay with product at most one. Optional tying shares eight square orientations. Each independent fit resets Adam. |
| [`TailAverage`](../../../crates/burn/src/planning/_average.rs) `count` | Algorithm | 1 | Average this many positive-index post-update weights for export. Ends at the last update. |
| `TailAverage` `interval` | Algorithm | 1 | Positive spacing. Need at least `1 + (count - 1) * interval` updates. |
| [`PolicyLocality`](../../../crates/burn/src/_residual/local.rs) `radius`, `near`, `far` | Algorithm | Off | Scale deviations from the cell mean by nonnegative gains. Near requires both coordinate gaps within radius. Extra action slots stay fixed. |
| `ValueSymmetry` `blend`, `gain` | Algorithm | Off | Blend square-orbit means in [0, 1] and apply a nonnegative gain before tanh. This alone cannot enforce network invariance. |
| [Latent model](../../../src/rl/latent/_shape.rs) features, hidden, actions, players, gate, [training](../../../crates/burn/src/latent.rs) rate, seed | Task, algorithm, resource | Explicit shape, gate off | The optional encoder gate adds −1 before the sigmoid. Real support overrides predictions. Simulated multiplayer slots accept nonnegative logits or fall back to the maximum. Use finite depth with model error. |
| `Units` `reward` | Task, algorithm | 1 | Positive reward scale. Dividing targets changes the relative regression loss. |
| `Units` `value` | Task, algorithm | 1 | Positive return scale. The snapshot folds both scales back into its outputs. |
| [`linear_warmup`](../../../src/learning.rs) `steps`, `peak` | Algorithm, resource | Off | Start at peak divided by the positive update count and end at peak. The first rate must remain positive. |
| [`cosine_decay`](../../../src/learning.rs) `steps`, `initial`, `final_rate` | Algorithm, resource | Off | Use both endpoints, or only the initial rate for one update. Require positive counts and rates with final rate at most the initial rate. |
| [Replicas](../../../crates/burn/src/_parallel.rs), [inference batch](../../../crates/burn/src/_inference.rs), reduction switches | Resource | Primary only, no added limit | Supply extra devices. Reduce gradients by sample count before a single optimizer step. Padding and splitting require independent prediction rows. Precision can affect subsequent decisions. |
| [`CudaFitOptions`](../../../crates/burn/src/_residual/cuda/training.rs) `deterministic` | Resource | `true` | Fixed backward reductions in the direct fit plan. Record the selected plan and hardware. |
| `CudaFitOptions` `allow_tf32` | Resource | `false` | Permit reduced convolution precision. Explicit plans can also change rounding and memory use. |

[Latent losses](../../../crates/burn/src/latent/_batch.rs) add policy, reward, value, and continuation terms with unit weights. Multiple players add actor and legality terms. Average within each learning window before applying its weight. Equal nominal coefficients do not imply equal gradients.

[Adam](../../../crates/burn/src/_adam.rs) supplies the shared coefficients below for ordinary and specialized updates, including checkpoint restores. `AMSGrad` is disabled. [Burn rates](../../../crates/burn/src/_network.rs) must stay positive and finite after conversion to `f32`. Changing rates preserves moments during a continuing fit.

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| `Adam` `BETA1` | Algorithm | 0.9 | First moment decay. |
| `Adam` `BETA2` | Algorithm | 0.999 | Second moment decay. |
| `Adam` `EPSILON` | Algorithm | `1e-5` | Denominator offset. The specialized bias correction scales the offset too. |
| [`KMeans`](../../../src/learning/_kmeans.rs) `MAX_PASSES` | Internal | 256 | Stop on unchanged assignments. Fail if they do not stabilize within this many passes. |
| [`Linear`](../../../src/learning/linear/_classification.rs) `TOLERANCE` | Internal | `1e-12` | For more than two classes, stop when the squared gradient norm divided by twice the penalty is at most this fraction of one plus the objective. |
| `Linear` `LIMIT` | Internal | 512 | Maximum inner conjugate gradient steps per Newton direction. |
| `Linear` `NEWTON_STEPS` | Internal | 64 | Maximum outer Newton iterations for more than two classes. |
| [`root`](../../../src/root.rs) `POLICY_TOLERANCE` | Internal | `1e-10` | Unit-mass tolerance for core decisions. Explicit tolerance variants accept a caller limit. |
| `PolicyValue` `POLICY_TOLERANCE` | Internal | `1e-6` | Rounding tolerance shared with PPO distillation and sparse latent labels. [Imported device policies](../../../crates/device/src/planner/decisions/report.rs) use the same tolerance. |
| [`Discrete`](../../../src/rl/control.rs) `SMALL_ACTIONS` | Internal | 16 | Small legal sets avoid hashing and use stack scratch. [Consecutive chance moves](../../../src/rl/planning/_game.rs) have a separate default cap of 1,024. |

Other numerical limits serve specific methods. [Linear policy fitting](../../../src/learning/linear/_policy.rs) allows 64 Newton iterations, halves backtracking steps, and requires a quarter of predicted gain away from rounding error. [Return fitting](../../../src/rl/returns/_adaptive/_fit.rs) limits the number of pairwise transfers to 53 times the candidate count. [DQN prior projection](../../../crates/burn/src/dqn/_prior.rs) falls back to host arithmetic for reverse KL, active positive caps, nonzero effective coefficients outside [0.125, 4096], or positive relative weights below `1e-10`.

[Device trace scans](../../../crates/device/src/returns/columns.rs) subtract a nearby prediction first within relative distance `2^-26` to protect cancellation. The [CUDA tile heuristic](../../../crates/device/src/cuda/returns.rs) can try parallel segments for at least 1,024 steps and at most 128 lanes when a tile attenuates continuation below `1e-19` or `1e-37` with compensation. The kernel still verifies boundaries exactly.

## Training Allocation and Stopping

Use the [validation inventory](../search-parameters.md#validation-and-search-budgets) for the required inputs to each test. Separate the training decision, the case for replacing the incumbent, and final measurement. The [tuning extension](../tuning.md) can run the first two stages entirely in Rust.

| Setting | Kind | Default | Effect and Dependencies |
|---|---|---|---|
| [`Updates::start`](../../../crates/validation/src/tuning/updates.rs) `rate`, `draws`, `max_batch` | Algorithm, resource | Required on use | Plan a block from data already in hand. A draw cap applies to each candidate. |
| `Updates` `rate` | Algorithm | Required | Start with the learner rate, then try half and double. Filter infeasible proposals, including table rates above one. |
| `Updates` `batch_size`, `steps` | Algorithm, resource | Derived | Start at `b = min(isqrt(draws), max_batch)` and `floor(draws / b)` steps. Batch changes preserve the clamped draw count. Step changes vary it. Both vary by factors of two subject to caps and rounding. |
| `Updates` `refresh`, `reanalyze` | Algorithm | `true`, `false` | Vary one switch at a time. Copy after every step or freeze for the block. Regenerating labels costs teacher work. The caller implements each action. |
| [`Tuner`](../../../crates/validation/src/tuning.rs) `gate`, `screening`, `pairs`, `seed` | Algorithm, resource | Required | Train every candidate from the incumbent. Spend the screening episodes on shared starts with one initial round and one finalist. Confirm the winner on up to twice the pair cap in fresh episodes. |
| [`WorkRoot`](../../../src/sampled/_work.rs) actions, budget, quotes, gain | Task, resource | Required | Try unvisited jobs cheapest first, then compare [optimistic gains per quoted unit](../computation.md). The [reservation and refund rules](../search-parameters.md#validation-and-search-budgets) also apply to nested work. |
| [`PairedGate`](../../../crates/validation/src/lib.rs) `bounds`, `risk`, `margin` | Task, algorithm | Required range and risk, margin 0 | Bound all episode scores in advance. Risk lies in (0, 1). Use a nonnegative return margin below the width. Allocate risk over possible comparisons for the chosen protocol. |
| `PairedGate` [`FRACTIONS`](../../../crates/validation/src/evidence.rs) | Algorithm | `[1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 7/8]` | Fixed equal mixture of seven evidence products. Fractions below one keep the log finite after a maximal loss. They affect detection power. |
| [`BoundedMean`](../../../crates/validation/src/mean.rs) fixed or anytime | Algorithm | Explicit | Split risk between tails. Fixed uses up to 54 bisections. Anytime uses 28 fractions, first 0.75 then powers from one half to `2^-27`, allocating share `1/(k(k+1))` per side. Requires a fixed conditional mean. |

A [race](../../../crates/validation/src/race.rs) stops on promotion, decline, an unreachable threshold, or exhaustion. Only promotion replaces the incumbent. For a frozen list of `n` controllers, a race accounts for all `n * (n - 1) / 2` possible pairs. Use paired observations with a stable conditional mean difference. Tuner round `k`, starting at one, spends `risk / (k * (k + 1))` even on a failed callback. Use fresh confirmation data conditional on prior rounds. [Search calibration](../../../crates/validation/src/search.rs) covers a fixed sequence of reads marginally on an exchangeable root. Neither test certifies future retraining. An inconclusive comparison can miss a real gain.

The [tuning example](../../../crates/validation/examples/tuning.rs) starts with 4,096 draws per block, 64 batches of 64 at rate 0.5, screening on 64 episodes, and confirmation on up to 256 pairs. The [computation example](../../../crates/validation/examples/computation.rs) prices up to 65,536 logical operations, uses eight probes per review, and reserves a separate comparison of up to 128 pairs. Both train at discount 0.97 and use gate risk 0.05. [Success within 100 steps](../../../crates/validation/examples/common/mod.rs) scores `1 - steps / 200`. Failure scores zero. Report raw return and time separately. Neither equal draws nor equal operation counts imply equal elapsed time.

## Changes in Manual Settings

Compare one path at a time against an explicitly tuned baseline. A default already accepted unchanged costs zero manual choices. Count a new risk or price even when its numerical value happens to match another setting.

| Replacement | Scalar Delta | What Remains |
|---|---:|---|
| Tune one step count or decay, then use `ReturnFit` | −1 | Fixed resource limit and independent labels. A new confirmation risk brings the net change to zero. |
| Tune a KL coefficient, then fit it on separate roots | −1 or 0 | A newly chosen fit ceiling costs one. A KL cap remains optional. This is the same [search replacement](../search-parameters.md#how-many-settings-disappear). |
| Use `ReplayConfig::offline` on a fixed dataset | −2 at most | The dataset length sets capacity and removes warmup and interval choices. Updates and batch size remain explicit. |
| Tune four replay counts, then use `ReplayConfig::from_budget` | −4 at most | Derive warmup, interval, updates per trigger, and batch size. This assumes all four were independent and the work limits are given. Tuning the draw allowance adds one. |
| Tune batch size and step count, then use `Updates::start` | −2 or −1 | Given draw and hardware caps, remove two independent choices. If the original step count already followed from exact draws, remove one. A new gate risk adds one. The starting rate remains. |
| Tune a protected RMS limit, then use `fit_guarded` | −1 | A supplied baseline and marked rows. The constraint changes to relative training error. Ridge remains. |
| Tune one update interval, then schedule via `WorkRoot` | −1 before pricing | A common budget, bounded comparable gains, and implementable jobs. Each newly tuned price or window length adds one. |
| Turn on warmup and cosine decay at a fixed total step count and peak | +2 | Select warmup length and final rate. The decay duration follows from the total. |

Check [held-out return errors](../adaptive-returns.md#held-out-checks) and [failed promotion experiments](../tuning.md#failures-worth-retaining) before adopting a replacement. These counts describe configuration effort. They predict neither compute savings nor policy quality.
