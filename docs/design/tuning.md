# Choosing Training Updates with a Search Root

A training action specifies how to continue a checkpoint. The environment and objective are fixed. The action changes the learner. A visit evaluates a frozen candidate on one episode. This is a depth-one sampled search with terminal outcomes. Gradients, replay, and target construction stay in the learning extensions.

Use [`Tuner`](../../crates/validation/src/tuning.rs) with the `tuning` feature of `arbolearn-validation`. The extension needs only Rust. The [grid example](../../crates/validation/examples/tuning.rs) runs all training and evaluation in one process. The [capacity example](capacity.md) applies the same protocol to the number of stored action values.

To allocate a shared budget across data collection, replay, and planning, see [choosing the next computation](computation.md).

For an online learner with fixed limits, [plan replay directly](#plan-online-replay-from-a-budget). This path uses only the `rl` feature of `arbolearn` and requires no validation episodes.

## Separate Ranking from Promotion

1. Give the root the feasible actions. Train one candidate per action with a common training seed. Supply immutable checkpoints or independent copies, including optimizer state. An alias to a mutable model invalidates the comparison.
2. [Sequential halving](../../src/sampled/_schedule/halving/batch.rs) spends exactly the screening allowance in episodes. Each surviving action sees common starts within a phase. Less promising actions receive fewer *evaluations*. They still pay the full training cost.
3. Compare the winner with the original incumbent on fresh paired starts. Only `Stop::Promote` returns a replacement. A rejected checkpoint cannot affect a later comparison unless the caller passes it back.
4. Evaluate the deployed result on a third stream that neither training nor screening can see. A stopped comparison estimates evidence for a decision. Its observed mean is a poor measure of final performance.

Reuse a tuner for repeated decisions on one task. Round k spends risk `α / (k × (k + 1))` even if a callback fails. The sum is at most α. This controls false promotions under the conditional assumptions of the [paired test](../../crates/validation/src/race.rs). Each confirmation needs fresh bounded outcomes conditional on all earlier decisions. Changing the random seed cannot make duplicate data independent. The claim concerns the two frozen policies and the chosen score. It gives no guarantee about future training, another task, or another measure of quality.

[Li and colleagues](https://arxiv.org/abs/1603.06560) study how to allocate training resources to competing configurations. [Population-based training](https://arxiv.org/abs/1711.09846) adapts schedules while training a population. Here the halving root allocates validation episodes. The caller chooses training windows, can discard a whole round, and always has a fallback. Keeping one trained checkpoint per candidate can be expensive. Use compact snapshots or external handles for large models.

## Tune a Supervised Learner

The [binary classifier](../../crates/validation/examples/supervised.rs) fits one weight. A [`Learner`](../../src/learning.rs) closure updates it on borrowed batches. The search varies the learning rate and batch size at a fixed number of training rows per candidate. It scores a prediction by one minus its Brier loss, which stays in the declared range [0, 1].

```sh
cargo run --locked -p arbolearn-validation --features tuning --example supervised
cargo test --locked -p arbolearn-validation --features tuning --example supervised
```

One shuffle with [`split`](../../src/learning/_data.rs) partitions independent observations into 256 training rows, 128 screening rows, 1,024 confirmation rows, and 1,024 final test rows. For related observations, assign whole groups to partitions with [`grouped_folds`](../../src/learning/_folds.rs) before fitting any transforms. Score one independent unit per confirmation row.

[`Tuner::run_on`](../../crates/validation/src/tuning.rs) ranks candidates on a shared screening order. Screening rows can repeat. Confirmation sees a fresh block of 256 rows per round and compares two frozen models on the same prefix. A preflight error leaves the block available. Once training starts, even an error or an early stop consumes the whole block. Retry with the same tuner, remaining confirmation slice, and last promoted checkpoint. Include optimizer state in that checkpoint when the learner has one.

The fixed learner starts from the same initial weight and keeps its initial rate and batch size. It trains continuously on the same ordered rows as every candidate, including rejected fits. The example reports total training draws for each path and the extra screening scores, confirmation pairs, and reserved rows used by the search. Equal training draws can still mean different update counts and running times. [`evaluate`](../../src/learning/_data.rs) reports both final Brier losses on the same untouched test rows. Lower is better. One split illustrates the accounting and cannot establish a general advantage.

With the example seeds both paths consumed 5,120 training rows. The tuner also scored 512 screening cases and 804 confirmation pairs. It reserved all 1,024 confirmation rows, promoted once, then exhausted the next three blocks. On the 1,024 test rows the promoted model scored 0.107561 and the fixed schedule scored 0.099879. The fixed learner did better. Holding a model after an inconclusive comparison forgoes the updates its competitor makes with the same data.

The [paired comparison](../../src/root/_samples/paired.rs) measures the tuned model's Brier score minus the fixed model's on each test row. The mean difference was +0.007683 with a paired standard error of 0.001271. Tuning raised the loss on 880 rows and lowered it on 144. This measures variation across independent test rows for these two frozen predictors. To measure variation across training runs, repeat the whole trial on fresh seeds.

## Proposals and Feasibility

[`Updates::start`](../../crates/validation/src/tuning/updates.rs) uses the learner's rate and splits a draw allowance between batch size and number of updates using its integer square root. The caller caps batch size. `candidates` clamps the current action to the new caps, includes it and changes one decision at a time.

| Decision | Alternatives | Dependencies |
| --- | --- | --- |
| `rate` | Halve or double | Filter infeasible rates. Table interpolation requires at most one |
| `batch_size` | Halve or double, within capacity | Change `steps` to preserve the exact draw count. Skip partial batches |
| `steps` | Halve or double, within capacity | Changes replay intensity for fixed collection volume |
| `refresh` | Freeze the target for the block or copy after every update | [DQN](../../crates/burn/src/dqn.rs) has a one-use override on `DqnStep`. The default clock resumes on the following step |
| `reanalyze` | Use stored samples or regenerate targets for this block | Requires a model or teacher. Count labels separately |

The schedule can vary between accepted blocks. These are discrete proposals. A switch between two target or reanalysis frequencies cannot find every possible interval. Reanalysis may be a poor use of time if the model is inaccurate. Other learners can supply their own actions directly to `run`.

## Plan Online Replay from a Budget

When all transitions are available before training, use [`ReplayConfig::offline(rows, updates, batch_size)`](../../src/rl/training/_budget.rs). Load exactly `rows` transitions, then drain the scheduled calls. Uniform and prioritized replay both sample with replacement. Adding more rows can evict data and schedule another block of calls.

Use [`ReplayConfig::from_budget`](../../src/rl/training/_budget.rs) when you know the number of incoming rows, the work allowed for replay, the buffer capacity, and the largest batch that fits. It returns an ordinary [`ReplayConfig`](../../src/rl/training.rs). Both uniform and [priority replay](../../src/rl/training/_priority.rs) use the same counters and checkpoint format.

```rust
use arbolearn::rl::training::{ConfigError, ReplayConfig};

fn plan() -> Result<ReplayConfig, ConfigError> {
    ReplayConfig::from_budget(4_096, 8_192, 2_048, 16)
}
```

The example schedules eight batches of 16 after every 64 accepted rows, including the first 64. That gives 512 updates and 8,192 draws. Stop collection at 4,096 accepted rows and drain the remaining updates. The configuration repeats if you keep pushing. Save the collection limit with the run. A restored trainer continues from its saved row count.

Count one accepted row after any queue or filter, even when it evicts another. Sample with replacement. For sequence learning count starts. Long windows, teacher calls, and failed attempts can cost extra work. Draining after each collection batch keeps the delay short. Waiting to drain gives the same number of updates but can change every sampled batch. In an online loop it can also change later behavior.

### Window and Batch Sizes

Let `R` be accepted rows, `D` allowed draws, `C` storage capacity, and `M` the batch limit. All four counts must be positive.

1. Start at `min(C, floor(sqrt(R)))` rows per window. The square root balances rows per window against the number of windows. This limits the first wait and the number of separate triggers.
2. Increase the width to at least `ceil(R / D)` so that the first trigger can afford a draw. Call the result `W`. Reject `W > C` because the ordinary trainer requires warmup to fit in the buffer.
3. Set `warmup = every = W`. A full window can pay for `Q = floor(W D / R)` draws. Use the widest batch `B = min(M, W, Q)` that fits the device, initial occupancy, and allowance. Schedule `U = floor(Q / B)` updates.

After `n` accepted rows, the total draw count for completed and pending work is `floor(n / W) U B`. It cannot exceed `floor(n D / R)` because `U B ≤ W D / R`. Increasing only `D` cannot lower this count at any prefix. While the first draw requires extending the window, each window buys one draw and the wait can only shrink. Once the width is fixed the allowance grows, first filling one batch and then buying more full batches.

### Unused Draws

The schedule drops partial windows and unused draws within each window. At the planned end, `floor(R / W) > R / (2 W)` and `W D / R < Q + 1 ≤ 2 U B`. Thus the total exceeds a quarter of `D`. The exact count is more useful for comparisons. For 11 rows, seven draws, capacity three, and batch limit one, three complete windows each buy one draw. Only three of seven draws are used. A larger batch limit can also reduce use. With four rows, six draws, and capacity two, raising the batch limit from one to two cuts scheduled draws from six to four.

The split is a starting rule. It gives no guarantee about optimization or return. The [online replay comparison](details/replay-budget.md) varies update timing at the same actual draw count and measures the effect on later decisions.

## Check What the Extra Work Buys

The following comparison uses [`Updates::start`](../../crates/validation/src/tuning/updates.rs) on data already collected. Each of four grids uses 8 real draws per legal state-action pair with a generative simulator. The replay never grows. One ordinary block draws 64 batches of 64 with replacement. The control runs four blocks with learning rate 0.5, discount 0.97, and a refreshed target. Every contender sees the same legal order. Experiments use a maximum of 100 environment transitions. Reaching the goal in t steps scores `1 − t / 200`. Failure scores zero. This score favors fast success and can miss a costly fall.

The default search keeps the fully trained ordinary controller. Candidates start from scratch and share its stream of replay draws. Screening spends 64 episodes. Confirmation uses at most 256 pairs with overall risk 0.05. The fixed controller with equal draws spends the entire search draw count on ordinary training with that same initial stream. It pays no validation or teacher costs. This comparison matches sampled rows only.

The following results use seeds 10000 through 10063. A row summarizes 64 independent training seeds. Each policy is tested on 128 new starts per seed. Differences use the same starts and report one paired standard error **across training seeds**. The first 16 development seeds in each file are excluded.

| Information Available to Training | Grid | Success | Same Draws, Fixed | Difference ± SE | Draws / 16,384 | Model Labels | Mean Validation Episodes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Replay](../../crates/bench/measurements/index.md#validation-tuning) | FrozenLake | 0.239 | 0.149 | +0.090 ± 0.029 | 5.5 | 0 | 383 |
| Replay | Slippery CliffWalking | 0.337 | 0.296 | +0.041 ± 0.026 | 5.5 | 0 | 418 |
| [Empirical transitions](../../crates/bench/measurements/index.md#validation-tuning) | FrozenLake | 0.341 | 0.145 | +0.196 ± 0.027 | 6.5 | 16,384 | 318 |
| Empirical transitions | Slippery CliffWalking | 0.417 | 0.276 | +0.140 ± 0.023 | 6.5 | 16,384 | 388 |
| [Known transitions](../../crates/bench/measurements/index.md#validation-tuning) | FrozenLake | 0.694 | 0.145 | +0.549 ± 0.024 | 6.5 | 16,384 | 142 |
| Known transitions | Slippery CliffWalking | 0.542 | 0.276 | +0.266 ± 0.031 | 6.5 | 16,384 | 272 |

The ordinary 16,384-draw control succeeded on 0.154 and 0.292 of the two stochastic tasks' test episodes. Always reanalyzing with true dynamics at the same ordinary draw count reached 0.725 and 0.573. **Use that simple baseline when reliable dynamics are cheap.** The large improvements in the last two rows rely on additional information. Both deterministic tasks reached 1.0 with ordinary training and with a trained fallback.

## Failures Worth Retaining

* [Stopping after one inconclusive block](../../crates/bench/measurements/index.md#validation-tuning) left the untrained controller in place on all 64 deterministic CliffWalking seeds. Its return was −100 instead of −13. Failure to certify a short prefix says little about a longer training run.
* [Doubling the window until the first promotion](../../crates/bench/measurements/index.md#validation-tuning) restored success on that task but achieved only 0.428 on slippery cliffs. [Retrying after later inconclusive tests](../../crates/bench/measurements/index.md#validation-tuning) reached 0.534 there and 0.725 on the stochastic lake. It cost 7.51 and 10.84 times the ordinary draws. Retries start from the incumbent. They never continue a rejected model.
* Compare the chosen policy with the ordinary 16,384-draw control on the slippery cliff. With known transitions, seeds 10004, 10007, and 10031 gained success but lost raw reward. [Exact finite-horizon evaluation](../../src/rl/mdp/_policy.rs) after selection confirmed all three decreases. With replay alone on seed 10002, sampled return fell by 16.55 while expected return rose by 1.50. The files retain both statistics. A policy that needs a return guarantee should test return with valid task bounds. Wide bounds can require [many more pairs](capacity.md#why-a-useful-model-can-lose).

To replay the six conditions, omit `--held-out` for development. The first condition uses ordinary samples only. The final three explore stopping windows with full model access.

```sh
cargo build --locked --release -p arbolearn-validation --features tuning --example tuning
bin="${CARGO_TARGET_DIR:-target}/release/examples/tuning"
"$bin" --held-out
"$bin" --held-out --fitted
"$bin" --held-out --exact
"$bin" --held-out --exact --single-window
"$bin" --held-out --exact --cold
"$bin" --held-out --exact --retry
```

`draws`, `updates`, `target_copies`, and `model_labels` include rejected proposals. The `kept_` columns describe the deployed path. `validation_episodes` counts screening and confirmation. Initial data, separate baselines, final tests, and the post-selection audit are additional costs. Seeds are shared across configurations and tasks. Treat a per-task comparison as paired and keep tasks separate.
