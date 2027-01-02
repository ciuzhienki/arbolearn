# Arbolearn Alpha Preview

Arbolearn is available as a source preview for Rust users. Start with the [nine CPU examples](../../README.md#quick-start) or the [standalone instructions](start.md). No Python interpreter, JAX installation, or GPU is required for those examples. The preview has no public registry release. See the [acceptance results](acceptance.md). Follow the [verification instructions](validation.md) to test a checkout or assemble a private source package.

## What to Use

**Stable** identifies the recommended paths for this alpha. The API can still change before 1.0. A stable interface gives no guarantee of a good policy at every training length. **Experimental** paths are usable under stated constraints. **Research** results depend on an experimental design and a particular task. The [P0--P3 register](../progress.md) lists the evidence for each capability, including failed comparisons. Its labels describe the evidence. The table below describes which paths to use. An option can pass a specific test and still need more evaluation before it becomes a default.

| Area | Stable | Experimental | Research |
|---|---|---|---|
| Decisions | Root selection, complete one-step evaluation, rule-based and model-based trees, sampled search | Reusing a tree with alternative backups, mixed information and role-specific policies | Learned scoring, adaptive stopping, and computation budgets |
| Learning | Borrowed rows, train/test splits, grouped folds, standardization, linear regression and classification, K-means, batched evaluation | Multi-objective training, prediction from unlabeled trajectories | Active sampling, shared representations across tasks |
| Interaction | Environments, runners, tabular control, replay, finite models, return estimates | Options, interrupted actions, continuous proposals | Learned skills, covariance-based returns |
| Neural models | Burn CPU MLP, supervised fitting, Double DQN, policy and value distillation, same-layout checkpoints | Residual models, multi-device training, CUDA execution, graph replay | Fixed-layout optimizer plans and profiling features |
| Validation | Paired evaluation, recorded failures, independent command-line checks | Model selection and budget allocation in `arbolearn-validation` | Adaptive allocation across learning tasks |

### Choose a Boundary

- The [core crate](../../Cargo.toml) has no external dependencies. With no features it provides random streams and utilities. `learning` adds data and learning, `rl` includes `learning`, and `search` works alone. Both learning and search use [root calculations](../../src/root.rs). Defaults enable `rl` and `search`.
- [`arbolearn-envs`](../../crates/envs/) contains tasks and adapters. [`arbolearn-burn`](../../crates/burn/) owns the neural networks, automatic differentiation, and optimizer state. [`arbolearn-device`](../../crates/device/) batches tree operations and trajectory calculations. Both backend crates have separate manifests and lockfiles.
- [`arbolearn-validation`](../../crates/validation/) contains paired comparisons and experimental allocation. The [comparison harness](../../crates/bench/compare/) and [benchmark crate](../../crates/bench/runner/) contain measurements and reference implementations. Python and JAX remain independently usable comparisons.

Search is a decision layer. A complete evaluation of terminal action scores implements the depth-one case without a tree arena. A finite model can expand all actions and integrate successors exactly. Deeper trees spend visits on selected branches. The [conditions for equivalent decisions](../design/equivalence.md) include matching action support, values, and final selection. For deeper trees also match the interior backups, visit weights, treatment of initial predictions, and chance probabilities. The default [decision backup](../../src/search/_backup/_mean.rs) includes the node prediction with unit weight alongside the visited branches. This can differ from a Bellman maximum. `outcome.revalue(Rule::GREEDY)` can take maxima on the explored branches. It does not evaluate missing actions.

Fitting a network or finding cluster centers still uses its own optimization method. A scheduler can score a learning job as a decision only when it has a measurable payoff and cost.

The [delivery example](../../examples/delivery.rs) uses one transition function twice. A one-step sweep with zero leaf values takes the immediate reward of 1. The tree learns that paying 1 for loading allows a later reward of 4. A better leaf value can also change the one-step decision.

### What Changed

- The same [learner and evaluation routines](../design/details/learning-systems.md) accept labeled and unlabeled data, sequences, and online samples. Paired comparisons accumulate changes without retaining every score. Shared branch pooling and sequential halving serve both policy comparison and validation.
- A search backend reads both roles from `selector.profiles()`. Replace `selector.rules()` with `selector.profiles().map(|p| p.root_player)` only when the root player is the sole role of interest. Replace `outcome.tree_prior_targets(interior, beta)` with `outcome.tree_targets(TreeReadout::prior(interior, beta))`.
- Ambiguous action values with zero mass and no visits now report missing evidence. After a callback error, `BatchCursor` retries the same row indices at the same batch size. It keeps a newly shuffled order and cannot undo changes inside the callback. Restoration checks the grouped order, tensor precision, and parameter identities. A one-column supervised softmax is rejected because its loss and gradient would always be zero.
- Linear fits keep the coefficients and solver matrices on the heap. Row prediction needs no allocation. For a large saved matrix, call `Linear::<N, M>::try_from(rows)` with a `Vec<[f64; M]>` to restore without passing the entire array on the stack.
- The [checkpoint example](../../crates/burn/examples/fit.rs) compares final weights after 32 more Adam updates with and without a file round trip. A learner checkpoint does not contain application data, environment state, random streams, or replay. Preserve those separately and restore the same model layout. Cross-version checkpoint compatibility is unverified.
- The [supervised comparison](../../crates/bench/compare/training/supervised/README.md) now requires the long numerical check as well as the short one for a successful command. Historical exit records use the original short check. After [importing the attachments](../../crates/bench/measurements/README.md), use `scripts/test/archive --full` in a checkout with the historical Git objects. The [ordinary tests](../../scripts/test/archive) need no attachments.

## Evidence and Limits

The [compute studies](compute.md) compare predicted search gains, fixed and adaptive parameter averages, and the value of observing entire skills. On contracts the allocator had 401 severe losses in 8,192 pools against fixed width two. Adding a minimum allocation reduced the count to 265. The protected method took 14.2% longer than the fixed search before the common fit. A uniform online mean is a useful reference when fitting a neural network. On two small ordered grids with dense observations of every training action, [interpolating a table](../../crates/bench/compare/compute/history/interpolation/README.md) used less inference storage and earned higher return than choosing a parameter average from training samples. For skills that can fail late, [shared observations](../../crates/bench/compare/compute/risk/suffix/README.md) helped after the starting position. See [how to choose a method](compute.md#choosing-a-method). The public defaults stay unchanged.

The [backend comparison](evidence.md) separates synchronization cost, execution plans, numerical agreement, and final policy quality. Rust can run the algorithms independently. JAX is still useful for performance and numerical comparisons, especially on CPU and for long training sequences.

The [task panels](generalization.md) retain 278 losses in 3,136 comparisons. With [equal model-call budgets](../performance/generalization/transfer-budget/README.md), a separate safety check sometimes displaces a useful visit. Reusing observations saves that work but can [miss a fall on slippery terrain](../performance/generalization/transfer-budget/slippery/README.md). In the [private-bit game](../performance/generalization/replication/allocation/README.md), reallocating the reporter's visits can improve both players' scores while the guesser's policy stays fixed.

The [CliffWalking study](../../crates/bench/compare/training/quality/repeat/README.md) finds policies that succeed at one training length and loop at another. In the [target-copy study](../../crates/bench/compare/training/quality/refresh/README.md), Q error fell in 125 of 264 losses of reset success on fresh seeds. A [sustained 14-step period](../../crates/bench/compare/training/quality/refresh/periods/README.md) improved Double DQN return over a seven-step period on 40 of 48 CliffWalking seeds. The same change gave mixed results on the lake and inventory tasks. The [CPU restart test](../../crates/burn/tests/resume/process.rs) continues both estimators after a separate writer exits.

The [decision experiments](decisions.md) compare training objectives, timing, and checkpoint selection. At a fixed target period of 28, averaging nine sets of weights improved mean return on all three tasks relative to a checkpoint chosen on earlier seeds. A single refitted network per trajectory and spacing recovered the same greedy decisions on fully observed state tables. [Four parallel collectors](../../crates/burn/tests/resume/parallel.rs) also resumed after an interrupted write and committed three more snapshots.

The [risk experiments](generalization.md#risk-over-a-whole-skill) count every simulated step of a skill and measure repeated falls from reset. A [second game round](../performance/generalization/replication/allocation/multistage/README.md) tests whether allocating search by the expected frequency of a history still works with a mistaken prior.

The [follow-up studies](adaptation.md) show when stopping preserves the original decision, how the preferred order of checks changes with the budget, and why a better average can still hide serious losses. For a working example of an inference policy separate from the learner, see [averaging DQN parameters](../../crates/burn/examples/average.rs).

The [feedback tests](feedback.md) separate the value of a new observation from the cost of obtaining it. Using early outcomes improved the order of checks in Othello. A change in later play weakened the protection against harmful moves. A perfect choice among 21 trained averages still fell short of simple tables on two densely observed tasks.

The [default comparisons](foundations.md) separate the evidence needed for an experiment, a supported option, a recommendation, and a default. The faster opening allocation preserved every checked move. Keeping constant returns exact corrected decisions in constructed examples. Neither change adds a tuning parameter.

The [parallel planning results](parallel.md) distinguish exact draws, action choices, and training labels. See the [research criteria](research.md) and [negative results](diagnoses.md) for the difference between further investigation and a library recommendation. The [next comparison](jax-checklist.md) specifies the controls for Rust, Burn, Device, JAX, and mctx.

## Next Steps

1. Challenge a default on each new task. Include acting without search and give fixed alternatives the same tuning budget.
2. Compare learning from additional actions with learning longer on the original samples. Charge for every additional probe and validation label.
3. Test when to discard transferred skills after a change in rewards. Match target practice and exploration budgets.
4. Compare repeated fits with changing replay. Test recovery mid-step with an external simulator and collectors that advance at different rates.
5. Keep defaults unchanged until improvements transfer to new tasks with comparable total costs.
