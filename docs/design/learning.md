# Learning from Interaction

A new task needs an [environment](../../src/rl.rs) and a policy. An agent can learn from an external process with private state. A planner additionally needs rules or a predictive model to simulate actions. Python and a GPU are optional.

## Choose a Starting Point

| Task | Starting Point | Command |
|---|---|---|
| Context and a reward after one choice | [A table with three actions](../../examples/bandit.rs) | `cargo run --example bandit` |
| A discrete state and changing legal actions | [Q-learning, expected SARSA, and replay](../../examples/key_grid.rs) | `cargo run --example key_grid` |
| A hidden cue and a delayed choice | [Stack recent observations](../../examples/delayed_cue.rs) | `cargo run --example delayed_cue` |
| Observation history and delayed feedback | [Train a recurrent state](latent.md) | `cargo run --manifest-path crates/burn/Cargo.toml --example latent` |
| Hidden velocities and repeated choices | [Train with a search teacher](latent.md#learn-from-search) | `cargo run --manifest-path crates/burn/Cargo.toml --example latent_cart` |
| A score for a complete trial | [Cross-entropy policy search](../../examples/cart_pole.rs) | `cargo run --example cart_pole` |
| Observations with continuous coordinates | [Learn CartPole dynamics and select a controller](planning.md#learn-continuous-dynamics) | `cargo run --release --example cart_pole_model` |
| Perfect-information rules | [Distill a search policy](../../examples/self_play.rs) | `cargo run --example self_play` |
| Vector input and discrete controls | [Double DQN](../../crates/burn/examples/braking.rs) | `cargo run --manifest-path crates/burn/Cargo.toml --example braking` |
| Legal actions that change during an episode | [Categorical PPO](../../crates/burn/examples/dispatch.rs) | `cargo run --manifest-path crates/burn/Cargo.toml --example dispatch` |
| Vector input and continuous controls | [PPO](../../crates/burn/examples/reach.rs) | `cargo run --manifest-path crates/burn/Cargo.toml --example reach` |
| A grid and player-relative features | [Othello with a residual network](../performance/residual.md) | `cargo run --release --manifest-path crates/burn/Cargo.toml --example othello` |
| Game rules and features for a neural network | [Self-play with a policy and value network](../../crates/burn/examples/board.rs) | `cargo run --manifest-path crates/burn/Cargo.toml --example board` |
| Public control benchmarks | [Eight native environments](environments.md) | `cargo run --release -p arbolearn-envs --example standard` |
| Parallel environment steps | [Four worker processes](distributed.md) | `cargo run --release -p arbolearn-envs --example collect` |
| Unknown finite dynamics | [Fit transitions and search](planning.md#learn-a-finite-model) | `cargo run --release --example model_based` |
| Fixed recordings | [Refresh replay labels](planning.md#refresh-replay-labels) | `cargo run --manifest-path crates/burn/Cargo.toml --example board -- --offline` |
| Model-based planning | [Search a finite MDP](device.md) | `cargo run --manifest-path crates/device/Cargo.toml --example lake` |
| Many environments and one PPO learner | [CartPole with eight workers](distributed.md#train-on-several-gpus) | `cargo run --manifest-path crates/burn/Cargo.toml --example distributed` |
| Policy targets from a stochastic task | [Slippery lake](device.md#learn-from-search) | `cargo run --manifest-path crates/burn/Cargo.toml --example distill` |

## Define One Real Step

Implement `Env` with your own observation, action, reward, and error types. `reset` returns an actionable observation. `step` applies one action and returns a `Step` with the actual successor observation. Use `f64` for a scalar reward. A game can return a vector in fixed player coordinates. The runner copies an observation when both the transition and the next decision need it. For large immutable observations consider shared storage such as `Arc`.

A policy receives only the observation and an action random stream. Return `Decision::new(action)` or fill `info` with data needed during training. A closure can act as a policy. A recurrent policy should clear its memory in `Policy::reset`. For discrete tasks, store every available action once in `Discrete::actions`. A value table may still contain actions that are currently unavailable.

| Boundary | Final Observation | Next Decision | Multiplier on the Successor Value |
|---|---|---|---|
| `Continuing` | Next state | Same episode | `gamma * discount` |
| `Terminated` | Include the final payoff in the reward | Reset | Zero |
| `Truncated` | State before the time limit or interruption | Reset | `gamma * discount` |

`Runner::with_time_limit` truncates a continuing step. A terminal at the same time wins. A cut between two training batches can leave the runner open. In that case the last estimate uses the actual successor, and the next batch resumes from it. A task with an intrinsic final deadline should model that ending explicitly, including remaining time in its state when relevant.

## Adapt an Existing Environment

For a function of the current observation, an action, and an optional random draw, [`Simulator::new`](../../src/rl/_simulator.rs) supplies the episode state. The reset function produces a starting observation. The step function returns an `rl::Step`. After an error or an episode boundary the simulator requires a reset. Keep incomplete observations in a wrapper if the simulator needs the full state to advance.

Import `arbolearn::rl::EnvExt` to compose [environment wrappers](../../src/rl/wrappers.rs). For example, `task.stack(depth).map_observation(encode)` gives the encoder recent history, oldest first. The window starts with copies of the initial observation on each reset. The [delayed cue](../../examples/delayed_cue.rs) needs three frames to keep a brief flash visible until the decision.

- `map_observation` transforms both initial and final observations. Keep the legal mask for the current step.
- `map_action` changes the physical command. Replay still records the policy action. This lets a controller trained in normalized units operate an actuator in its own units.
- `map_reward` also changes evaluation totals. Keep an unmodified evaluation task to measure the original reward.
- `repeat(count, gamma)` holds a legal action until a boundary or the requested number of steps. Like an `NStep` target, it includes all internal discounts. Pass the same `gamma` to the learner. A stack outside the repeat wrapper samples one frame per decision. A stack inside sees each real step.

## Collect and Train

[`Runner`](../../src/rl/_runner.rs) derives separate streams for resets, dynamics, and actions. Changing how many draws a policy consumes leaves the environment stream alone. A rejected decision retains the observation and random stream. An environment step error requires a reset. A policy with internal state owns its recovery.

- `step_batch` produces one transition per runner in a shared policy call. Keep input order. A failed step leaves the earlier successful transitions in the output.
- `PerLane::new(|slot| make_policy(slot))` reuses a scalar policy implementation with independent memory per lane. It resets each policy at episode boundaries and works when evaluation batches shrink. Implement `BatchPolicy` directly for a single batched forward pass.
- `collect_batch` keeps one chronological vector per runner. Use `BatchInput::lane` as a memory index and `first` to recognize a fresh episode. Errors preserve successful prefixes.
- [`RunnerPool`](distributed.md) runs the environments concurrently with one batched inference call on the parent. It can combine local runners with process or socket workers through a common adapter.
- [`NStep`](../../src/rl/returns.rs) builds [independent targets](#choose-replay-rows) before mixing or shuffling. Keep one queue per environment.
- Use [`off_policy_returns`](equivalence.md#correct-a-sampled-branch) on a chronological stream for Tree Backup or Retrace. Keep the behavior probability with each sampled action for Retrace. A target policy can come from a table or a search. For multiple synchronized environments, use [`TraceBatch`](device.md#return-targets-for-a-batch). For centered returns use [`gae` or `AdvantageBatch`](device.md#compute-advantages).
- [`Replay`](../../src/rl/_replay.rs) retains the newest rows and lends samples. [`ReplayTrainer`](../../src/rl/training.rs) draws with replacement. Warmup triggers the first group of updates. Each subsequent group of `every` new rows triggers `updates` more. Drain pending work with `while trainer.update(&mut learner)?.is_some() {}`. Sampling sees the buffer at update time.
- [`PrioritizedTrainer`](details/scheduling.md) uses the same draw law as a root visit sampler. Supply a positive count for each row. Read the importance weights and return updated counts during learning.
- `Learner::update` also accepts a borrowed offline batch. A rejected update leaves the trainer's draw stream intact. A table stages its changed entries and commits only after validating the whole batch. Repeated entries see earlier changes in sample order.

Use `trainer.set_reanalysis_limit(NonZeroUsize::new(32))` to allow at most 32 simultaneous teacher roots, including when one learning update samples many overlapping windows. This bounds observation copies and active trees. The learner receives all draws and their original weights. The [runner](../../src/rl/_runner/_batch.rs) preserves the global lane number and explicit random seed. Batch-dependent teachers can still vary with group size. The limit is a local resource setting. Reapply it after restoring a replay checkpoint.

For [direct policy search](continuous.md#fit-a-gaussian-proposal), [`CrossEntropy`](../../src/rl/evolution.rs) proposes real parameter vectors. Score the whole population on the same episode seeds for each generation. The next distribution fits the leading candidates, sharing the remaining weight among ties at the cutoff. Keep evaluation starts separate.

### Choose Replay Rows

For **sequence replay**, GAE or multi-step backups, keep the original transitions in order. Each live edge ends at the decision that starts the next edge. Repeated actions and options preserve this property even when their durations vary. An observation can recur at different times, so comparing observations cannot establish adjacency.

For **independent replay**, `NStep` emits a target for each starting decision. Consecutive targets can cover some of the same rewards. Feed each target to a one-step learner, [`bootstrap_returns`](../../src/rl/returns/_reanalyze.rs) or `reanalyze_returns` with lambda zero. These use each row's own successor.

[`off_policy_returns`](../../src/rl/returns/_off_policy.rs) needs adjacent rows even at lambda zero. On a live interior edge it gets the next state value from the following decision's `Trace` and checks its explicit probabilities.

Take [three rewards](../../tests/option_episode_equivalence.rs) `[1, 2, 8]`, with termination on the last step and `gamma = 0.5`. The return from decision 0 is `4`.

| Rows | First Two Spans | Continuation after the First Span |
| --- | --- | --- |
| Holding an action for up to two steps | 0 → 2, 2 → 3 | The next decision pays 8, giving `2 + 0.25 × 8 = 4`. |
| Two-step targets | 0 → 2, 1 → 3 | Bootstrap at 2. Chaining the second target would count reward 2 again and give `2 + 0.25 × 6 = 3.5`. |

To write independent targets straight to replay, call `queue.push_into(row, &mut replay)?` and `queue.finish_into(&mut replay)?` as in [key grid](../../examples/key_grid.rs). For `k` input decisions, the stored discount includes `gamma^(k-1)` and all task continuations. Pass the same `gamma` to the learner. Intermediate actions follow the collecting policy without an importance correction.

Use `finish` for a final cut or `clear` for a failed trajectory. Each call checks every target due before appending the first one. A full continuing window emits just its oldest start. At unit discounts and horizon three, rewards `[-M, M, M]` with `M = f64::MAX` emit `M`. Cutting here would overflow the pending `[M, M]`, while a final reward of `-M` gives the remaining targets `[M, 0, -M]`. A zero task discount after that second positive payoff would prevent any later reward from helping. On error, inspect `pending_rows()` and discard an unusable suffix with `clear()`. [The streaming tests](../../src/rl/returns/_tests.rs) cover both cases.

### Fit a Learner to Search Labels

A replay row can keep its original `TrainingTargets` in `Transition::info`. Sampling the executed move would discard the other probabilities. Use the complete saved distribution when the goal is to imitate the root.

- [`CrossEntropy`](../../src/rl/evolution/_learning.rs) accepts borrowed root targets directly or a replay batch of labelled transitions. Call `trainer.update(&mut proposal)`. Each root has one vote after normalization, regardless of how many proposals it contains. Two deterministic teachers choosing 0 and 4 give mean 2 and population deviation 2 before the floor. Averaging their individual deviations would give zero. The fit ignores the state and root value. Group rows by the proposal they are meant to train.
- [`ActorCritic::distiller`](../../crates/burn/src/ppo/_distill.rs) borrows a Burn actor and a shuffling stream. Call `trainer.update(&mut actor.distiller(&mut rng))`. A discrete teacher keeps the legal mask and uses absolute action slots. A continuous teacher stores `LatentAction` before applying the action transform. The executed action can have a different type. The critic needs a root value in both cases.

Both paths validate the entire batch before fitting. The CEM update leaves its proposal stream unchanged. For PPO, optimizer steps expire old on-policy rollouts, including when the steps were supervised. Collect a fresh rollout before the next clipped update.

### Keep Value Samples When the Policy Is Uninformative

An action ranking and a state value answer different questions. In a solved game, every move can lose. That state can teach the value head even if the policy has no reason to prefer any one move. A benchmark that discards such states can make [deeper search worse](../performance/training.md#keep-forced-losses).

Use [`EpochOrder::flat`](../../src/learning/_order.rs) to shuffle a fixed pool of policy targets, transitions, or independent value labels. For a pool of child values in parent order, `EpochOrder::branches(widths)` draws one child per remaining parent each round. Zero widths skip terminals. An epoch still includes every edge, so parents with more children contribute more rows. Use separate random streams to vary one order without changing another. Finish chronological return estimation before drawing a permutation.

A flat pool shuffles its previous permutation in place. Restoring only the random stream repeats the swaps on different starting rows. Save [the current order and stream](#resume-a-rust-experiment) together. A grouped pool starts each new epoch from the original parent ranges, so at an epoch boundary the widths and stream suffice for the next shuffle.

```rust
use arbolearn::{rl::training::EpochOrder, rng::Rng};

let mut rng = Rng::new(2026);
let mut pool = EpochOrder::branches([2, 0, 3])?;
for epoch in 0..2 {
    for batch in pool.shuffle(&mut rng).chunks(2) {
        println!("{epoch} {batch:?}");
    }
}
# Ok::<(), std::collections::TryReserveError>(())
```

### Constrain the Error of a Value Correction

A value head can improve on average and lose accuracy on rare outcomes. To correct an existing prediction `v`, train [`Linear::fit_guarded`](../../src/learning/linear/_guarded.rs) on features, target residuals `y − v`, and a flag marking the group to protect. At prediction time add the correction to `v`. The flags belong only to the fit.

The constraint compares the total squared error over the marked rows and outputs against leaving the predictions unchanged. [The solver](../../src/learning/linear/_factor.rs) first fits all rows with a ridge penalty. It increases the weight of the protected group when needed. It can also restrict the fit to directions that leave those rows unchanged. The final check uses the original samples. The constraint gives no per-row or held-out guarantee. Evaluate the protected group separately on new data.

The [Othello example](../performance/smoothing.md#change-the-heads-and-read-the-same-search-again) fits corrections at the root and below it, with draws as the protected group. Each correction sees the value for the player to move. The search still backs up rewards in fixed player order.

### Learn with Two Tables

A complete row of scores is a one-level tree with one visit per legal action. [`BranchRule::write_values`](../../src/root/_tree/sweep.rs) takes a player, the selector scores, an optional critic, optional priors, and a probability buffer. It returns the expected value in every player coordinate and the price already charged to the actor. The selector and prior determine that price even when a separate critic supplies the payoffs.

For a tabular Double Q update, hold one table fixed while the other chooses the successor action and learns from its value. Both tables use the same legal actions. To update the second table exchange their roles. The [same calculation](equivalence.md#separate-selection-and-evaluation) works with a pair of neural networks, a tree and a critic, or two dense arrays.

```rust
let mut learner = online.learner(0.1, 0.99, Rule::Argmax)?.with_critic(&frozen);
let residual = learner.td_error(&transition)?;
let update = learner.update_one(&transition)?;
```

The learning rate is 0.1 and the discount is 0.99. `Argmax` picks the first legal maximum. Use `Rule::GREEDY` to share the probability among ties. [`TableLearner::td_error`](../../src/rl/control/_table/_learner.rs) reads the signed residual without writing. It uses the same critic, legal actions, and discount as the update. A time limit still bootstraps. The [priority replay example](../../examples/key_grid/priority.rs) refreshes affected rows after a batch. With `TableLearner::update`, selections see earlier writes in the same batch, and an error discards all those writes.

### Keep the Cost of a Decision

One [branch rule](../../src/root/_tree.rs) can weight table entries, a generation of samples, or branches of a search. For `Rule::Argmax`, a second critic only replaces the payoffs. A [prior update](../../src/root/_prior.rs) can also charge the actor for changing the reference distribution.

```rust
let rule = PriorUpdate::new(2.).with_value(PriorValue::Soft);
let mut actor = ValuePolicy::new(&online, rule);
let (decision, cost) = actor.act_with_cost(&observation, &mut rng)?;
let estimate = critic.evaluate_policy_with_cost(
    &decision.info, Some(&decision.action), cost,
)?;
```

Here `critic` is a [`Scores`](../../src/rl/control/_values.rs) row. Its actions may be in a different order. `estimate.value` includes the root cost. `estimate.q` is the critic prediction for the recorded action before this cost. A state estimator applies the cost to the observed reward. An action estimator retains its action target. For a two-player transfer, [`cost.for_player(2, player)`](../../src/root/_prior/value.rs) projects the charge into scalar coordinates. A negative amount credits the other player.

Use [`act_batch_with_costs`](../../src/rl/_runner/_batch.rs) for collection and [`evaluate_action_costs`](../../src/rl.rs) for replay. Read `batch.into_rows()` to pair each estimate with its charge. `batch.into_estimates()` discards that information. Custom policies that include a charge in their labels should implement both collection methods and the corresponding replay method. Ordinary policies default to zero with no additional allocation for the cost column.

[`PolicyWithCritic`](../../src/rl/control/_critic.rs) performs the replacement and validation for a complete batch. A [collector](../../src/rl/control/_collector.rs) keeps the teacher's charge when exploration changes the executed action. A [guarded policy](../../src/rl/control/_guard.rs) constructs a different behavior distribution and omits its baseline. Compute a new cost and value before using that distribution as a regularized teacher.

## Neural Networks

Add `arbolearn-burn = { git = "https://github.com/ciuzhienki/arbolearn.git" }` next to `arbolearn` in a consuming crate. The [separate workspace](../../crates/burn/Cargo.toml) keeps the default Rust build independent of tensor backends. Use Rust 1.95 or newer for Burn. For the built-in networks, you can omit the direct dependency on `burn`. To implement `Network` with your own `Module` and `Tensor` types, declare a direct dependency on the same Burn version.

```toml
[dependencies]
arbolearn = { git = "https://github.com/ciuzhienki/arbolearn.git" }
arbolearn-burn = { git = "https://github.com/ciuzhienki/arbolearn.git" }
burn = { version = "0.22.1", default-features = false, features = ["std"] }
```

`Mlp::new` takes input width, hidden width, output width, device, and seed. A custom [`Network`](../../crates/burn/src/_network.rs) maps a matrix of `f32` features to a matrix of raw `f32` scores with the same number of rows. Internal layers may use other precisions. Register a shared weight in a single field and read that field on every branch of `forward`. Cloning a parameter into a second field keeps the same Burn ID. The optimizer consumes each gradient once, so learners reject duplicate floating-point parameter IDs on construction and restore.

| Learner | Output Columns | Source of Updates |
|---|---|---|
| [`Supervised`](../../crates/burn/src/supervised.rs) | One or more blocks of real targets or logits | Average squared error per block or cross entropy over two or more classes. Sum block losses for one Adam step. |
| [`Dqn`](../../crates/burn/src/dqn.rs) | One per numeric action slot | Frozen target network, masked maximum or Double DQN, and Huber loss |
| [`CategoricalPpo`](../../crates/burn/src/ppo/_categorical.rs) | One logit per action slot and one value | Legal categorical probabilities and clipped policy updates |
| [`Ppo<M, D>`](../../crates/burn/src/ppo.rs) | `D` normal locations and one value | Fresh trajectories, clipped policy objective, and squared value error |
| [`PolicyValue`](../../crates/burn/src/planning.rs) | Action logits then fixed player values or one value for the mover | Masked cross entropy plus mean squared error |

When a search supplies labels, [`TrainingTargets::write_policy`](../../src/root/_projection.rs) projects proposal probabilities into action order. [Categorical distillation](../../crates/burn/src/ppo/_distill.rs) accepts repeated proposals for the same action. The indexed and game predictors expect unique action slots. A missing or masked destination can carry only zero mass. The core checks the total probability within `1e-10`. Burn accepts `1e-6` for labels rounded to single precision. Each probability must still lie in `[0, 1]`.

Use [`set_replicas`](distributed.md#train-on-several-gpus) to split an optimizer step across devices. The primary keeps the Adam state. For ordinary discrete environments, [`PolicyValue::indexed`](device.md#learn-from-search) fits dense policy targets without a game encoding. Its rate override is `update_indexed_with_rate`.

Each learner with a game or control interface also accepts `update_with_rate` for a caller-defined schedule. The override applies to one batch or, for PPO, all passes over a rollout. It preserves Adam moments and the configured default rate. Save the schedule and its position with the rest of the experiment.

Enable [`adam-bias-f64`](../../crates/bench/compare/training/turing/study/accuracy_results.md) to compute the two bias correction coefficients in double precision on the specialized Adam paths. The feature alone selects no backend. Ordinary Burn updates keep their own arithmetic. The stored moments stay in single precision. Keep the setting fixed when resuming a checkpoint to reproduce a training trajectory.

[`Dqn::targets_with_rule` and `update_with_rule`](../../crates/burn/src/dqn/_root.rs) compute the ordinary Bellman target `r + d * sum(pi * Q_target)` on the learner device. Each live successor supplies one branch per legal action. The same [root rule](equivalence.md#choose-one-rule-for-the-root) can govern behavior, frozen queries, and learning. The two DQN modes use the target or online network respectively to construct `pi`. `Visits` gives uniform mass. `Elite(k)` requires at least k legal actions at every live successor and shares cutoff ties. `GREEDY` averages tied maxima. `targets` and `update` use `Argmax`. A Double DQN tie now follows the [order of legal actions](equivalence.md#separate-selection-and-evaluation) even if a backend used to choose another slot. Changing the target rule between updates leaves the optimizer and target-copy schedule intact.

The Rust [masked maximum](../../src/root/_winner.rs) and the DQN backup ignore illegal slots. Every legal action needs finite scores from each network used for that successor, even if it loses or has zero prior weight. A [frozen Q policy](../../crates/burn/src/dqn.rs) checks the full model output before extracting legal actions. An overflow in an illegal slot can therefore [pass a masked backup and fail a snapshot query](../../crates/burn/src/dqn/_tests/_rules/readout.rs). Keep every output finite when using the model for collection, search, or replay through a snapshot. Terminal steps and zero discounts skip successor inference.

For repeated replay, [`Dqn::prepare_with_rule`](../../crates/burn/src/dqn/_prepared.rs) retains the input tensors, legal order, discounts, and priors. Device-supported priors are uploaded once during preparation. Every update still computes fresh online and target predictions. Use `prepare_returns` for fixed action labels from search or a trajectory backup. They enter the same Huber objective as a terminal reward and need no successor network call. Retained batches own the data. Rebuild them if the priors, feature convention, or slot meanings change. Both DQN and `PolicyValue` check the active device partition before reuse.

Use `update_prepared` for one step, `at_rate(rate).weighted_prepared` for fresh importance weights and signed errors, or `fit_prepared` for a bounded sequence at the configured rate. A group still takes one Adam step per batch. Target syncs inside the group affect the very next bootstrap. On one device the learner reads all losses together. The learner checks the loss and the squares of the reduced gradients used by Adam. A finite Huber loss can hide an overflowing second moment. Learning rates must stay positive and finite when converted to single precision. If any step fails, the group leaves the online weights, target weights, optimizer, and update count unchanged. As with replica training, keep side effects out of the network. See the [Burn profile](../performance/burn.md) for the difference between a grouped fit, a replayed CUDA graph and a host barrier after each update.

A [prior update](equivalence.md#control-the-prior-and-measure-the-work) can use equal weights or an `ActionPrior`. Set `PriorValue::Soft` to subtract the selected relative entropy divided by beta from the successor value. Use `PriorUpdate::new(beta)` for `KL(pi || prior)` or `PriorUpdate::reverse_kl(beta)` for `KL(prior || pi)`. The selector determines this charge even in Double DQN. A scalar DQN rejects `Transfer`. The [tensor implementation](../../crates/burn/src/dqn/_prior.rs) handles fixed priors and uncapped exponential tilts with beta in `[0.125, 4096]` and positive weights at least `1e-10` times the largest in their row. Reciprocal weights and other cases, including a positive cap with positive beta, use the Rust root solver in double precision on the host. A terminal supplies zero continuation on either path.

For deployment, `Dqn::policy` freezes the current online model. To deploy exported weights or their average without a training agent, import the weights with `Mlp::from_weights` and call [`ScorePolicy::from_model`](../../crates/burn/src/_inference/policy.rs). The [example](../../crates/burn/examples/average.rs) exports nine sets of weights into one running sum and scores with one model. The device can synchronize during export and validation. Keep the original training checkpoint and the running sum if training will resume. A deployed policy contains no target, optimizer moments, or training clock. Choose the averaging schedule explicitly. The [paired results](../../crates/bench/compare/compute/stream/README.md) include severe reversals even when mean return improves.

For sensitive logits try [`Mlp::with_reductions`](../../crates/burn/src/_network.rs). It computes both affine layers with explicit float32 products and sums and preserves the biases. In a diagnostic on [HW6](../../crates/bench/measurements/hardware.md) with Burn 0.22.1 a unit input multiplied by weights `1000000.0625` and `1000000` gave `999936` for both through the default matrix multiplication. Multiplying one element at a time retained the two distinct values. At temperature 1.01 this changed an expected value with payoffs 12 and −4 from 4.24745 to 4. Explicit reductions can require additional time and temporary storage. Restore training checkpoints with the same reduction mode. `Mlp::from_weights` accepts a frozen export for inference or a new optimizer and rounds to float32. Use the [learner checkpoint](#resume-a-neural-learner) to resume training.

DQN selects only legal successors. Double DQN selects with the online network and evaluates with the target. The sync interval counts optimizer steps. Refresh the actor after updating to see the new weights.

For [prioritized replay](details/scheduling.md#sample-stored-transitions), use [`Dqn::update_weighted`](../../crates/burn/src/dqn/_weighted.rs). It reports the signed error for each draw in sampling order. Compute new priorities from these errors. Use `update_weighted_with_rule` to change how successors are evaluated. For explicit search labels use `update_weighted_returns`. Divide the weighted loss by the number of draws across all replicas. The [braking study](../performance/learning.md#change-which-rows-the-learner-sees) compares full and partial corrections at a fixed number of draws.

Use `agent.at_rate(rate)` to apply a schedule for just one step. The [handle](../../crates/burn/src/dqn/_step.rs) accepts `bootstrap` and `weighted_bootstrap` with a root rule, or `returns` and `weighted_returns` with complete labels. Taking the handle does not change the configured rate, step count, target, or optimizer. Validate inputs and perform the update in one call on the handle.

To refresh **one scalar target per sampled start**, call [`reanalyze_starts`](../../src/rl/returns/_reanalyze/_windows.rs) inside `update_sequences`. Pass the batch of borrowed windows from one replay. Give it `agent.double_policy(rule)` or a planner implementing `ActionEvaluator`. With `lambda = 0` this takes a single step. For longer paths supply the recorded probability of each action for Retrace, or return `None` for Tree Backup. The continuation after a transition uses the probability of the **next** action. A truncated trajectory bootstraps from its own final observation. A terminal step ends with the reward.

Overlapping draws reuse the same successor at each logical replay index. Each window keeps its own endpoint and the learner can weight repeated starts independently. `TraceConfig::batch_limit` caps the teacher query size for this calculation. For targets at **every** learning step use [`update_reanalyzed_sequences`](latent.md) instead. The [braking example](../../crates/burn/examples/braking/offline/priority/windows.rs) fits each selected action with `weighted_returns` and updates the priority of that start from its own prediction error.

For a tree whose handles are observations understood by your Q network, use [`Scored`](planning.md#use-a-learned-score-at-each-decision) with a frozen scorer. The [DQN checks](../../crates/burn/src/dqn/_tests/_rules.rs) feed online and target predictions to one-step inference and to a batch of fixed-width trees. Keep the choice of network fixed while expanding the batch.

Use `agent.double_policy(rule)` to select with the online network and evaluate each action with the target. The [same calculation](equivalence.md#separate-selection-and-evaluation) accepts two tables or a one-step simulator. A greedy rule agrees with the tensor update at a unique maximum. At ties the rule divides mass equally, while the tensor update gathers one maximizing slot. At a synchronization point the two snapshots coincide. Use `cargo run --manifest-path crates/burn/Cargo.toml --example braking -- --offline-double` to compare different refresh intervals on fixed trajectories. The [paired experiment](../performance/learning.md#separate-the-selector-and-critic) varies the copy interval and swaps the two roles.

For [multi-step control](planning.md#evaluate-recorded-actions), `agent.target_policy(exploration)` gives a frozen [Q policy](../../crates/burn/src/dqn/_returns.rs) that can evaluate recorded actions. It uses the target network for both action probabilities and values. Use `agent.policy(exploration)` for an online snapshot. Both snapshots and `QTable::policy` accept [the same root rules](equivalence.md#choose-one-rule-for-the-root). Choose a target distribution independently of the one in replay. Keep the actual collection probability attached to the recorded action.

```rust
use arbolearn::rl::{control::EpsilonGreedy, returns::{TraceConfig, reanalyze_returns}};
use std::num::NonZeroUsize;

let cfg = TraceConfig {
    gamma: agent.config().gamma,
    lambda: 0.85,
    batch_limit: NonZeroUsize::new(256),
    seed: 42,
};
let mut target = agent.target_policy(EpsilonGreedy::new(0.15)?);
let returns = reanalyze_returns(&trajectory, &mut target, cfg, |info| Some(info.probability))?;
let batch: Vec<_> = trajectory.iter().collect();
let report = agent.update_returns(&batch, &returns)?;
```

`update_returns` fits the Q of the recorded action to the complete target. It skips successor inference and uses the existing Huber loss, Adam moments, and target sync counter. For a long trajectory, shuffle pairs of rows and computed targets together before making training batches. [The offline cart](../../crates/burn/examples/braking/offline.rs) accepts a planner as teacher. The [paired runs](../performance/learning.md#offline-return-targets) separate choosing actions directly, evaluating backup targets, and learning a new policy from them.

Categorical PPO accepts `Discrete<S, usize>` with feature vectors and any nonempty subset of the network slots. It masks unavailable actions before computing probabilities and gradients. Keep the original legal order and chosen action in each training row. A greedy snapshot uses the first legal action among ties.

Continuous PPO uses a fixed diagonal scale. Rescale actions from `[-1,1]` in the environment. Saving the draw before `tanh` lets the likelihood ratio cancel the common change of variables even for saturated actions. [Generalized advantage estimates](https://arxiv.org/abs/1506.02438) use the saved baseline and the actual final observation at each cut. The [clipped objective](https://arxiv.org/abs/1707.06347) reuses the same targets across shuffled passes. Each continuing row must lead to the next row's observation in its own lane. The learner rejects mismatched features and masks before applying any updates. Do not send these rows to replay. Deterministic evaluation, a different learner, or an earlier update produces incompatible samples.

Both policies accept a [frozen mixture of state returns](adaptive-returns.md#state-targets-and-advantages) in place of the default trace decay. Fit the plan on separate paths under the same policy, critic, and discount. Use independent references for those paths. Then call `agent.update_with_plan(&lanes, &mut shuffle, &plan, rate)` on a fresh rollout. Every decision starts with the full set of horizons. For example, equal weights on one and two steps exclude the third reward at the start of the lane. A fixed trace decay of one half still gives that reward some weight. The rate and mixture apply only to this update. All passes use the same labels and the usual clipped loss.

With `search` enabled, a frozen categorical or continuous actor also implements [`Proposal`](continuous.md#train-an-actor-from-the-root). Run `cargo run --manifest-path crates/burn/Cargo.toml --example reach -- --compare 10 29` to train three actors. The [comparison](../performance/budget/continuous.md#train-without-search-at-evaluation) includes extra simulator work, unstable early fits, and evaluation using only the trained policy.

The categorical snapshot also works as a [leaf evaluator](planning.md#share-predictions-between-tree-types). Use `policy()` to give each legal action its learned probability. The `greedy()` snapshot now gives the first legal maximum all the mass, including when proposing an enumerated menu. Previously it used the stochastic weights for that menu. This can [change which moves are searched](equivalence.md#control-the-prior-and-measure-the-work) even with a large budget.

For replay with a categorical actor, retain `CategoricalDraw::probability()`. It is one for an action collected by `greedy()`. The logged probability still describes the stochastic policy. Pass `&mut agent.policy()` and `CategoricalDraw::probability` to [`reanalyze_vtrace`](planning.md#evaluate-recorded-actions) for a refreshed critic target. This works with a newer snapshot. A PPO update still requires data from its own current snapshot. The [tests](../../crates/burn/src/ppo/_categorical_tests.rs) check both contracts.

For a categorical actor, use `cargo run --manifest-path crates/burn/Cargo.toml --example dispatch -- --compare 20 47`. The [job scheduler](../performance/budget/dispatch.md) compares PPO with four teachers using the same number of interactions and optimizer steps. Use `--budget` to inspect prediction errors on the finished trees.

Burn defaults to `cpu` and `search`. Enable just `cpu` or `cuda` to train control policies or fixed action slots independently. The `search` feature adds game encoders, evaluation, and sparse targets. See [feature selection](planning.md#pick-the-smallest-interface) for a minimal application.

For many evaluations of one frozen `Mlp` or `ResidualNet`, enable the `cuda-graph` feature and import [`PrepareCudaGraph`](../../crates/burn/src/_capture.rs). For example, a DQN policy can evaluate batches of up to 32 observations per graph launch.

```rust
use arbolearn_burn::PrepareCudaGraph;
let policy = learner.policy(arbolearn::root::Rule::Argmax).prepare_cuda_graph(0, 32)?;
```

The same method works on a policy-value prediction and both PPO policy types. The graph records the forward pass.

Both inference and update recording take exclusive access to the CubeCL CUDA service during warmup and capture. Logical streams can share the same physical stream, so another thread could otherwise add work to a recording. Burn Fusion has a separate service that also submits CUDA work. A request to record on that backend returns an error before warmup. Ordinary Fusion training and inference remain available.

Encoding, legal-action masks, sampling and tree search continue to use the ordinary Rust interfaces. A short batch repeats real inputs and discards the padding. A long batch runs in order. Clones share buffers on the recording thread. Create a new snapshot to see new weights. The `profile-graph` feature also enables [profiling experiments](../performance/burn.md) in `q_control`. The `graph` engine restarts a whole fixed fit from the same initial weights. The `gradient` engine records a supervised update through gradient validation. It stages fresh inputs, parameters and targets for each batch and leaves Adam and target synchronization to the learner. Use `profile-graph,cube-adam,cube-loss` on eager CUDA. With `--engine gradient`, choose `--boundary step` to wait for each loss or `--boundary fit` to collect the losses together.

### Replay a Supervised Update

For repeated training on search labels, [`CudaDistiller`](../../crates/burn/src/ppo/_distill/replay.rs) borrows the same actor, Adam state, and shuffle stream as `ActorCritic::distiller`. Enable `cuda-graph,cube-loss,cube-adam`. Prepare it once with `CudaDistiller::try_from(actor.distiller(&mut rng))` and pass it to `ReplayTrainer::update`. It records a gradient for `PpoConfig::batch_size` rows. Smaller final batches use the ordinary update. Use the ordinary distiller if every replay draw is smaller. Both paths preserve completed steps if a later step fails. See the [paired measurements](../performance/burn/updates/distill.md).

Enable `cuda-graph,cube-loss,cube-adam` together to record the supervised forward and backward passes on eager CUDA. The [training interface](../../crates/burn/src/_capture/gradient.rs) works with `Dqn` and `PolicyValue` on an `Mlp` or `ResidualNet`. Both learners also work without this extension.

```rust
use arbolearn_burn::{CudaUpdate, Dqn, Error, Mlp, PrepareCudaUpdate, dqn::PreparedBatch};

fn train(learner: &mut Dqn<Mlp>, batches: &[PreparedBatch]) -> Result<(), Error> {
    let example = batches.first().ok_or(Error::EmptyBatch)?;
    let mut step = learner.prepare_cuda_update(example)?;
    for batch in batches {
        let report = step.update(learner, batch, 0.001)?;
        println!("{} {}", report.step, report.loss);
    }
    Ok(())
}
```

Prepare the recording once for each layout. Preparation does not train on the example. Each call copies current parameters, features, and labels into private storage. DQN still computes targets from the current networks. Adam moments and target updates stay with the learner, so an ordinary prepared update can run between replays. The policy learner also refreshes masks and supports separate policy and value inputs. Keep the same pairing and auxiliary weight.

For a sequence of compatible batches, `fit` accepts pairs of a borrowed batch and its learning rate. The contract is the same for both learners. Each step sees the preceding weights and optimizer state. DQN copies the target network at the same clocks as individual calls. A failure leaves the entire learner at the state before the group, including Adam and the target network.

```rust
let mut recorded = learner.prepare_cuda_update(&first)?;
let reports = recorded.fit(&mut learner, &[(&first, 0.001), (&next, 0.0008)])?;
```

The reports follow input order. Keep groups bounded since each step needs separate loss storage. The [HW5 profiles](../performance/burn/updates/gaps.md) distinguish fewer synchronization calls from fewer bytes transferred. Host prior projection and checks for extreme learning rates can still synchronize during a group.

Use one device with fully trainable parameters. Burn's `Reparameterization` transforms are unsupported. Keep the recording on its original thread and CubeCL stream. Release unused recordings to return their buffers. Use an ordinary update for a shorter final batch. A [timing comparison](../performance/burn/dispatch.md) separates replaying a single update from recording an entire fixed schedule.

### Continue Training on Resident Groups

Enable `profile-rolling` on eager CUDA. For a trained `Supervised<Mlp>` or `PolicyValue<Mlp, C>`, [`CudaWindow`](../../crates/burn/src/_capture/groups/sequence/window.rs) reuses one graph for multiple updates, including Adam. Use it for repeated passes over a fixed pool of prepared batches. Use `prepare_cuda_update` to replace input data between replays.

```rust
use arbolearn_burn::{Error, Mlp, supervised::{PreparedBatch, Supervised}};

fn epoch(learner: &mut Supervised<Mlp>, pool: &[PreparedBatch; 5]) -> Result<Vec<f32>, Error> {
    let [start, data @ ..] = pool;
    learner.update_prepared(start)?;
    let mut window = learner.cuda_window(data, 2)?;
    // Train on the last pair first. Specify rates in execution order.
    window.update(&[1, 0], &[0.002, 0.002, 0.001, 0.001])
}
```

One ordinary step establishes the Adam history. Skip that step when resuming a trained checkpoint. All batches must have a compatible layout. The width divides the batch count. Each call takes one to the recorded number of groups and permits repeats. It returns losses in update order. `step()` counts individual Adam updates, including those before capture. Use `learner()` for a frozen predictor or a checkpoint at a completed boundary.

Publication includes the weights, both moments, and their clock. A rejected input or a failed check leaves all four at the previous boundary. Drop the window to train on new data or switch back to ordinary updates. Keep distributed synchronization off. Frozen parameters, gradient clipping, and transformed weights are unsupported.

Recording reads the existing optimizer state to the host once. [On one A16](../../crates/bench/compare/cubecl/optimizer-state/published/labelled/timing/window/README.md), reading four loss vectors together reduced waits. [Binding a whole block](../../crates/bench/compare/cubecl/optimizer-state/published/labelled/timing/bound/README.md) sometimes cost more to prepare. Choose width with the expected reuse and the need to reorder data in mind.

### Select a Device

Use the default CPU backend or enable CUDA explicitly. Examples and tests use `default_device()` and need a backend. To check the CPU learner alone, run `cargo check --locked --manifest-path crates/burn/Cargo.toml --lib --no-default-features --features cpu`.

Downstream workspaces supply their own Cargo profiles. If an AArch64 debug build fails inside `gemm-f16`, pass `--config profile.dev.package.gemm-f16.opt-level=1` to Cargo, as in the Burn workspace. The Burn and device manifests limit a debug workaround to `buildid` 1.1.0. That dependency overflows when reading some relocated executable addresses in containers. A downstream workspace building CUDA in debug mode can pass `--config profile.dev.package.buildid.overflow-checks=false` if it encounters that specific panic.

```sh
cargo run --release --manifest-path crates/burn/Cargo.toml --no-default-features --features cuda --example reach
cargo test --manifest-path crates/burn/Cargo.toml --no-default-features --features cuda,search -- --test-threads=1
cargo test --manifest-path crates/burn/Cargo.toml --no-default-features --features cuda,search --examples -- --test-threads=1 --nocapture
```

For complete **action** targets from a teacher, `QTable::update_returns(&rows, &targets, alpha)` and `Dqn::update_returns(&rows, &targets)` both skip the next-state backup. The table applies repeated pairs in order and commits the batch only after checking every update. For **state** targets use [`reanalyze_vtrace`](equivalence.md#correct-the-current-decision). Its advantage measures the change relative to the teacher's current state value.

## Search and Self-Play

[`GameEnv`](../../src/rl/planning/_game.rs) samples consecutive chance moves and combines their rewards and discounts into one real decision. A terminal payoff is counted once. Leading chance moves at reset must be free. `Planner` builds a fresh tree per decision so that new model weights can take effect. `Play::Improved` samples from the saved target policy. The default plays the recommendation. `step_batch` drives the trees together through `lockstep`.

For observations that carry no game state, pair the same runner with [`Planner::recurrent`](planning.md#supply-a-different-model). [`reanalyze`](planning.md#refresh-replay-labels) runs a new batch on stored inputs. `ReplayTrainer::update_reanalyzed` keeps the real experiences intact while learning from new decisions. See the [paired comparison](../performance/planning.md).

An `Encoding` supplies features and distinct action slots. Training accepts a subset of the legal moves and treats missing policy probabilities as zero. It checks whether each action is legal on the given history before calling the encoder. Prediction reads terminal outcomes directly from the game. `PolicyValue::update` uses the search value in `row.info.value`. To fit realized returns, replace it with a return in the same fixed coordinates. Call `predict` for checked inference, or inspect `last_error` after a driver reports a wrong evaluation count.

For two-player zero-sum games, choose the value convention together with the encoder.

- `PolicyValue::new` predicts two fixed player coordinates and projects them onto the zero-sum line during inference.
- `PolicyValue::for_mover` predicts one scalar relative to the player making the decision. Encode that player's pieces first. At inference the adapter maps the score back into fixed player coordinates. It reads the actual turn, including consecutive moves by the same player. At chance nodes use the viewpoint of player zero. Supply fixed coordinates when fitting game decisions in either convention. The indexed API always exposes the raw columns.

### Train on Grids

[`ResidualNet`](../../crates/burn/src/_residual.rs) takes one flattened row per observation in row, column, channel order. The stem applies a 3 by 3 convolution with zero padding and ReLU. Each block adds half the result of two convolutions to its input, with ReLU between the convolutions and after addition. There are no biases or running statistics. Two matrices read the flattened feature maps. Scale the value targets to the range of the final `tanh`, from −1 to 1. The policy columns remain logits.

```rust
use arbolearn_burn::{PolicyValue, ResidualConfig, ResidualNet, default_device};

let device = default_device();
let layout = ResidualConfig {
    image: [8, 8, 2],
    width: 16,
    blocks: 1,
    actions: 65,
    values: 1,
};
let model = ResidualNet::new(layout, &device, 2026)?;
let mut learner = PolicyValue::indexed(model, 1, &device, 0.002)?;
```

When the first action slots name cells in row-major order, [`PolicyLocality`](../../crates/burn/src/_residual/local.rs) adjusts a fitted policy before the next search. For each hidden feature at cell `i`, let `m` be its mean coefficient across cell actions. Replace its coefficient `w` for action `j` by `m + g(i,j) (w − m)`. Use the near gain when both row and column distances are within the radius. Centering prevents a coefficient shared across all cells from introducing a location preference. A shared gain of one preserves the original weights exactly.

```rust
let adjust = arbolearn_burn::PolicyLocality::new(1, 2.25, 0.93)?;
let weights = adjust.apply(layout, &learner.model().export()?)?;
let model = ResidualNet::from_weights(layout, &weights, &device)?;
```

Apply this once. The exported policy uses the original dense layout with no extra inference work. Additional action slots, such as pass, keep their original logits. Their probabilities can still change after normalization. Value outputs stay fixed. Tune gains on separate examples and check the [effect on search](../performance/training.md#compare-local-policy-adjustments).

For scalar returns on a square grid, [`ValueSymmetry`](../../crates/burn/src/_residual/local.rs) blends each final value coefficient with its mean under rotations and reflections. Each channel and output keeps a separate mean. Apply the gain **before** the value activation. The convolution stack can still distinguish orientations. Use only when the label should respect this symmetry and check the result on independent data. A gravity direction or an orientation-specific observation can invalidate that assumption.

```rust
let value = arbolearn_burn::ValueSymmetry::new(0.25, 0.875)?;
let weights = value.apply(layout, &weights)?;
```

The optional Othello trainer accepts `--value-symmetry BLEND GAIN` and `--policy-locality RADIUS NEAR FAR` for an export. Both transformations leave the inference layout unchanged. For a [paired comparison](../performance/training.md#compare-training-recipes-on-new-data) apply the same adjustment to both exported heads once during grading.

Use `update_indexed_pairs` when policy labels and values come from different observations. It reads the mask and probabilities from each target and associates its value with the corresponding row of a second feature batch. The game equivalent is `update_decisions_with_values`. The [Othello example](../../crates/burn/examples/othello.rs) trains policy on the current position and value on a sampled successor. Selecting only positions where some move changes the game result removes all losing positions from the roots. [Separate value examples](../performance/residual.md#which-values-to-teach) restore this missing information.

Use [`PolicyValue::update_targets`](../../crates/burn/src/planning/_game.rs) to train on borrowed pairs of positions and `TrainingTargets`. With `None` it reads the values from the targets. Use `Some(values)` to replace the value examples for that batch. This lets [several students](../../crates/burn/examples/othello/decisions/distill.rs) share one set of trees. For game trajectories with [recorded probabilities](equivalence.md#record-the-behavior-probability), `update_recorded` checks the executed action and fits the original search labels.

For repeated updates, `prepare_targets` and `prepare_indexed` store a validated [`PreparedBatch`](../../crates/burn/src/planning/_prepared.rs) on the active devices. `update_prepared` takes a fresh gradient at the current weights. `fit_prepared(&batches)` takes consecutive Adam steps and returns one loss per step. It stages the weights and optimizer until all losses pass validation. A single device can read losses together. Replicas still reduce gradients at every step. Keep groups small enough for the extra memory. Match feature, slot, and value conventions and use the same active device partitions. See the [training timings](../performance/training.md).

For repeated fits of independent residual networks, call [`learner.distillation()`](../../crates/burn/src/planning/_distillation.rs). Add each batch with `push_targets` or `push_indexed`. With `cpu-fast` call `fit_cpu(&initial_weights)`. With `cuda-fast` use `prepare_cuda(0)`, optionally call `capture()` once to record one update, and then call `fit(&initial_weights)`. The result holds the pre-update losses and final parameters in export order. Every fit starts with empty Adam moments and leaves the teacher untouched. A CUDA schedule requires fixed batch sizes, a common choice of joint or separate observations, enough memory for every row, cuDNN 9, cuBLAS, and NVRTC. See the [precision and timing comparison](../performance/training.md#control-gpu-rounding).

Use `learner.evaluator()` for a tensor snapshot. With `cpu-fast`, `learner.evaluator().prepare_cpu()?` packs frozen filters and both output matrices. Clones share that data. With `cuda-fast`, `learner.evaluator().prepare_cuda(0)?` uses cuDNN 9 and cuBLAS on device zero. Keep one instance per inference thread. Both expose the same masked predictions as the tensor snapshot, subject to rounding. Use `predict_indexed` with numeric slots or pass a game snapshot to `Planner::new`. Create a new snapshot after changing weights.

The [cuDNN snapshot](../../crates/burn/src/_residual/cuda/cache.rs) retains up to 128 exact batch shapes in insertion order. All shapes share one set of grids sized to the largest batch seen. Workspace capacity tracks the largest requirement separately, since a smaller convolution can use a different algorithm. Only active rows are transferred and evaluated. On a standalone `CudaResidual`, call `clear_cache()` to release the descriptors and scratch storage while keeping the weights and library handles.

Use `snapshot.with_batch_size(128)?` to share a fixed forward shape across requests. This setting survives conversion to a packed snapshot. Larger requests are split and a short last batch repeats real inputs. Padding never contributes to the returned results. Terminal states bypass inference. Use this only for models that process rows independently. By default each request uses the exact number of live rows. Compare both choices on your workload. Changing the batch size can change rounding.

`export` writes each convolution in forward order as `[output, input, row, column]` followed by the two row-major matrices for policy and value. Use `from_weights` with the original layout for inference. To resume training, use a checkpoint. It also checks the spatial shape, head sizes, and value convention. The [benchmarks](../performance/residual.md) cover accuracy, first calls, warm inference, and complete decisions on CPU and CUDA.

The adapter exposes the complete game state. Hidden information requires a player observation. See [sampled search](sampled.md). For whole trees on a device see [Rust and CUDA](device.md) or [JAX](accelerator.md).

## Evaluate and Resume

Use `evaluate` or `evaluate_batch` with fresh starts and a fixed policy. Both return undiscounted totals, lengths, and boundary types in seed order. `evaluate_batch_with` calls the task metric in completion order and supplies the episode index for pairing. Compare against an untrained policy on the same evaluation seeds. See the [measured results](../performance/learning.md).

For a paired comparison, run both policies with the same task, reset procedure, and evaluation seed. The [bandit example](../../examples/bandit.rs) pairs each choice with the same context and random reward threshold. Batch widths can differ. The report checks the seed, episode count, and step limit. Only the caller can check that the tasks match.

```rust
let reward = trained.paired_rewards(&baseline)?;
let length = trained.paired_by(&baseline, |episode| episode.steps as f64)?;
```

Each change is the trained score minus the baseline score. A lower length can mean an earlier failure, so also inspect the reward and termination reason. The standard error uses the sample deviation of the paired differences divided by the square root of the number of trials. It needs at least two pairs. It describes variation across independent evaluation starts for fixed policies. To measure variation from training, repeat training with several seeds.

### Stop at a Batch Boundary

Use [`evaluate_batch_until`](../../src/rl/_evaluation/_batch.rs) to keep the same episode starts, lane assignments, and model batch sizes until a decision is final. After each successful policy call, the callback receives the number of decisions and the completed episodes with their original indices. Count all decisions, even if the batch finished no episodes. A break returns the caller's decision and discards unfinished episodes. Only a complete run can return the usual report.

For a fixed set of evaluation starts, [`BoundedReturns`](../../src/root/_samples/bounded.rs) can determine the higher final score before every episode finishes. With uniform limits, supply rewards in completion order as in the [experiment with 32 active lanes](../performance/learning/replay/screen/batch.md). When each start has its own limits, buffer early completions until their turn in the original order. Otherwise the wrong interval can be removed and a losing controller can appear to win. Use the same inference width as the full evaluation. [Changing the batch](../performance/learning/replay/screen/README.md) can change floating-point ties and subsequent actions.

### Share the First Steps of a Pair

Use [`EpisodeStart::paired`](../../src/rl/_evaluation/_fork.rs) for two controllers that often agree. The environment resets once. Both controllers run on every shared observation with separate policy random streams. At the first different action, the evaluator clones the complete simulator and finishes each episode independently. The two controllers can have different types and consume different numbers of random draws.

```rust
let pair = start.paired(env, &mut baseline, &mut candidate, max_steps)?;
let [before, after] = pair.episodes;
let saved_decisions = pair.common_steps;
```

Clones must include hidden state and evolve independently. Shared mutable state such as an external interrupt flag can invalidate a comparison. Equal actions must have identical effects, including the simulator's random draws. Use `paired_by` to supply that test for custom actions. A macro counts as one decision. To compare the same amount of physical time, also cap the primitive steps.

This saves [environment calls](../performance/validation.md#when-does-a-shared-evaluation-save-time) while both controllers still pay for their searches. To study the effect of changing only the first action, use the four paths below.

### Separate an Action Change from a Policy Change

A longer search can change the next action, the controller used after it, or both. For a simulator that can be cloned, [`EpisodeStart::cross`](../../src/rl/_evaluation/_cross.rs) measures these effects on the same start. Supply a policy returning `Decision<[Action; 2], Info>`. For example, [CartPole](../../examples/cart_pole_model/votes.rs) reads two recommendations from the same search as its visit count grows.

Play the shared actions once. When the recommendations first differ, save the observation and decision in `fork`, then take each action from a copy of the simulator. At both children continue once under each rule.

| Path | First Disagreement | All Later Decisions |
|---|---|---|
| `paths[0][0]` | Original | Original |
| `paths[1][0]` | Alternative | Original |
| `paths[0][1]` | Original | Alternative |
| `paths[1][1]` | Alternative | Alternative |

Each path includes its common rewards and shares the original step limit. Compare `paths[1][0]` with `paths[0][0]` to isolate changing a single move. Compare `paths[1][1]` with `paths[1][0]` to keep that move fixed and change what follows. The two effects can interact. [Measured examples](../performance/budget.md#check-whether-one-changed-push-causes-a-fall) include both failures and recoveries.

Use independent snapshots of all mutable simulator and controller state. Both proposals must be meaningful on the observed history, including after an override. The environment and joint policy have separate random streams. After a split, actions can change how many draws a simulator consumes. Keep trial order paired when reporting the results.

Use `EpisodeStart::inspect_fork` to run a read-only callback on the simulator immediately before the first differing action. The callback runs at most once. It sees no future rewards. For instance, save the full CartPole state there to compare the real dynamics with a rounded observation or a learned transition. [The recovery study](../performance/budget.md#check-for-forced-failure) checks both actions at that exact state. For a specific reset distribution, `reset_with` adapts the reset rule while retaining the original step and episode semantics.

### Divide a Validation Budget among Checkpoints

With the `search` feature, [`select_by_halving`](../../src/rl/_evaluation/_halving.rs) treats the choice of a frozen policy as a root decision. Every validation episode supplies a terminal return. The adapter submits each report to [`HalvingRoot`](continuous.md#eliminate-candidates-between-rounds). Use that root directly for asynchronous workers, with a separate simulator per trial. The same [sequential halving schedule](../../src/sampled/_schedule/halving.rs) used for sampled search controls coverage, elimination, and ties.

The evaluator receives a candidate, a seed, and a trial count. Run `evaluate_batch` or `evaluate` with those settings and a fixed time limit. Use the same reset distribution, legal actions, and score throughout. Reinitialize policy memory between trials. The API checks the seeds, counts, and time limits. Each survivor receives at most one batch per phase. The seed advances by one from phase to phase, so reserve separate validation and test seeds.

For eight checkpoints, `HalvingBudget { episodes: 64, initial_rounds: 2, finalists: 2 }` spends 16 trials on all eight, 20 on four, and 28 on two. A partial last pass uses the [paired estimate](../../src/sampled/_schedule/halving/paired.rs). The winning index refers to the original input order. `evidence.root()` includes eliminated policies and their true visit counts. For training targets restricted to survivors use `evidence.paired_estimates()?.targets_with(rule)`. With no pruning and equal counts the winning rule agrees with `select_by_return`. The [braking example](../../crates/burn/examples/braking/offline/priority/windows/selection.rs) compares both allocations at fixed cost.

### Resume a Neural Learner

```rust
learner.checkpoint()?.save("run.bpk")?;
let state = arbolearn_burn::Checkpoint::load("run.bpk")?;
learner.restore(&state)?;
```

A [checkpoint](../../crates/burn/src/_checkpoint.rs) contains trainable weights, Adam state, and the target network and sync count for DQN. Restore into the same architecture with the same configuration and feature meanings. Resume PPO with fresh samples. For inference alone use the [Burn module records](https://burn.dev/books/burn/saving-and-loading.html).

`Checkpoint::load` reads the whole file through one open handle. Budget for its full size in host memory. The records share the buffer. Once loaded, the state and its clones survive a [replacement or removal](../../crates/burn/src/dqn/_tests/_checkpoint.rs) at the same path. Use `save` for replacement. An external writer changing bytes in place during a read can still mix versions.

### Resume a Rust Experiment

Save the [training state](../../src/rl/state.rs) at a step boundary. Choose an encoding that preserves floating-point values and all four 64-bit words of each random stream. Keep all parts of a run at the same step. The [continuation test](../../src/rl/state/_tests.rs) reconstructs each component after every step and compares the resulting training trace with uninterrupted execution.

| Component | What to Save | How to Resume |
|---|---|---|
| Each runner | `runner.state()`, the task and wrapper state, and the policy's recurrent memory | `Runner::from_state(env, state)` uses the pending observation or resets between episodes |
| [Shaped rewards](equivalence.md#change-the-baseline) | The pending potential `current` and wrapped environment | Restore both before the next step, using the original discount and potential |
| Frame stack | `history()` in order, and inner task state | Use `FrameStack::from_history` mid-episode or `stack` before the first reset |
| Priority replay | `trainer.state()` and `trainer.entries()` in order | `PrioritizedTrainer::from_state(state, entries)` resumes sampling with the saved counts |
| Replay | `trainer.state()` and `trainer.replay().iter()` in order | `ReplayTrainer::from_state(state, rows)` loads the buffer without firing the warmup trigger again |
| Multi-step targets | Horizon, gamma, and `pending_rows()` for each lane | Push the saved rows in order into an empty queue with the same settings |
| Table | `initial()` and `entries()` | Construct with `QTable::new` and load each pair with `set` |
| Population search | `optimizer.state()` | `CrossEntropy::from_state(state)` restores the candidate distribution and draw stream |
| Training order | `pool.order()`, `rng.state()`, and the original row numbering and pool layout | Recreate the pool with the same row count or branch widths, check `pool.restore_order(&saved)`, and restore the stream |
| Other streams | `rng.state()` for each sampler | `Rng::from_state(words)` rejects an all-zero state |

When pausing between batches, save the full permutation, the number of rows already consumed, and the batch size. [`restore_order`](../../src/learning/_order.rs) returns `None` for missing, repeated, or out-of-range indices. On success, use `order.get(consumed..)` to check the offset and finish that slice in batches before calling `shuffle` again. The caller must keep the same data at each index.

The caller must match observations with the corresponding environment state. For an external system that cannot restore a running episode, restart at a reset boundary. Keep original sample order and store any custom feature transforms with their parameters.
