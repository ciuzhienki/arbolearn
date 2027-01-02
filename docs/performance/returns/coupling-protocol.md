# Do Simulated Steps Help When the Critic Uses the Same Model?

## Fixed comparison

The [population experiment](population-protocol.md) uses independently fitted models for the simulated tail and the critic. Here we also evaluate a critic that solves the simulator's own finite-horizon prediction problem. We ask how much of an improvement over one step requires those predictions to disagree.

Use the three [existing tasks](covariance-protocol.md), uniform legal actions, discount 0.9, a 13-decision objective and candidate depths 1, 2, 4, 8 and 13. All paths start at the reset state. The target is its expected return under the fixed policy, averaging over the first action too. Stop at a terminal, zero discount or the limit. There is no continuation beyond the limit.

Use seed `0x6370_6c67_0000 + 256 * task_index + i`, where the indices for lake, cliff and inventory are 0, 1 and 2, and `i` runs from 0 to 63. This separate seed range excludes the earlier calibration and scoring panels. Fork the [generator](../../../src/rng.rs) in this order.

1. Fit model A with four true draws per legal state and action. The [empirical fit](../../../src/rl/mdp/_empirical.rs) stores the conditional mean reward and discount given each observed successor.
2. Fit B with independent draws and the same budget. Compute the uniform policy's exact remaining values in each fitted model, denoted by Vᴬ and Vᴮ.
3. Generate 512 independent true rollouts for calibration labels.
4. Generate 512 prediction paths. Each path shares the same real first transition across comparisons. Continue separately under A, B and the true task, starting each suffix from the same random generator state. A fresh fork per start keeps the next start independent of suffix lengths.

Fit [ReturnFit](../../design/adaptive-returns.md) separately for all six combinations of tail and critic below. Use the corresponding rollout label for each calibration start. Freeze each plan after 32 and 512 samples. The smaller prefix diagnoses calibration noise. The **primary comparison uses 512**. Never score a plan on a trajectory used to fit it. Integrate over the entire fresh prediction law conditional on the frozen models and plan. Exact task values and population-optimal weights only enter the audit.

| Group | Tail and critic pairs | Within-seed risk |
| --- | --- | --- |
| Same | A with Vᴬ, B with Vᴮ | Mean of the two MSEs |
| Cross | A with Vᴮ, B with Vᴬ | Mean of the two MSEs |
| Real | True task with Vᴬ, true task with Vᴮ | Mean of the two MSEs |
| Ensemble | Stop after the first true transition and use (Vᴬ + Vᴮ) / 2 | MSE of this single prediction |

The paired directions preserve both marginal sets of models. The ensemble spends the same two model fits as either cross direction. It requires no forecast calibration or independent rollout labels. All comparisons concern predictions at reset. They cannot establish an improvement in a trained policy.

## Why a matched critic cannot improve with depth

Condition on the fitted simulator, frozen plan and first real transition. Let Gᵢ be the return stopped at candidate i with the simulator's own exact remaining value at the leaf. Given the path up to any candidate i, the conditional expectation of Gⱼ for j ≥ i is Gᵢ by the Bellman equation. This holds even when the simulated dynamics are biased. The value must use the same remaining horizon, policy and discounts as the simulator.

Write V for the true reset value, Mᵢⱼ for E[(Gᵢ − V)(Gⱼ − V)], and W for the weighted sum of the Gᵢ. All candidates have the same bias. For i ≤ j we have Mᵢⱼ = Mᵢᵢ. The uncorrelated increments give

```text
MSE(W) − MSE(G₁) = E[(W − G₁)²]
                 = Σ_{k≥2} (Σ_{i≥k} wᵢ)² (Mₖₖ − Mₖ₋₁,ₖ₋₁) ≥ 0.
```

Check both identities on every same-model law, including nonunit task discounts in a unit test. In the [previous decomposition](population-protocol.md#split-the-effect-of-using-more-steps) the model and critic cross terms must cancel in this case. They may each be large. An approximate value network, a different continuation policy or weights selected using the scored suffix need not satisfy the identities. Sharing some training examples alone is insufficient.

## Metrics and decisions

Report cross minus same MSE to measure the effect of pairing. Compare cross minus ensemble to check whether the extra simulated steps and calibration buy anything over a simple use of both fitted models. Report cross minus real, and each group's excess over its own one-step forecast. Give mean, paired standard error, win/tie/loss counts and the worst seed separately by task and prefix. Use 64 paired seeds per cell, dividing the sample standard deviation by eight. Never count the two directions, nested prefixes or calibration starts as independent replications. Only the counts use a tie tolerance of `1e-12 * (1 + |a| + |b|)` for risks a and b.

Before considering a control experiment, require the mean of cross minus ensemble plus two paired standard errors to be negative on **each** task at 512 starts. This is a descriptive screening rule. Report every condition and any adverse seeds regardless of the outcome. No risk from the audit selects a horizon, a model or a task.

## Evidence and work

The [example](../../../crates/validation/examples/return_covariance.rs) prints 2304 rows. Each row has one task, seed, tail (`a`, `b` or `real`), critic (`a` or `b`) and calibration count `train`. The ensemble uses the same true first-step law in every row of a seed.

- `truth` is the true reset value. `n_step` and `w1` through `w13` give the calibration-selected single depth and the fitted mixture. `fit_bias`, `fit_diagonal` and `fit_cross` follow the [covariance protocol](covariance-protocol.md) using the noisy labels.
- `one_mse`, `single_mse`, `full_mse` and `ensemble_mse` are population risks for one step, the chosen single depth, the full fit and the ensemble. Each signed `_bias` is the corresponding mean forecast minus truth. Subtract its square from MSE to recover variance. `oracle_mse`, `oracle_gap`, `change_squared`, `model_cross` and `critic_cross` use the population protocol.
- `model_draws` counts true observations needed to fit the distinct models in this row. The ensemble needs two fits. `label_steps` counts independent rollout steps. `train_real`, `train_sim` and `train_leaves` cover the calibration paths through every candidate depth. Shared work across rows is counted once when reporting the whole panel.
- For frozen deployment let pₜ be the probability that a path is live after t decisions with p₀ = 1 and p₁₃ = 0. For deepest active horizon h, the first transition costs one real step. The suffix costs Σₜ₌₁…ₕ₋₁ pₜ steps under the chosen tail. Each positive-weight depth t costs pₜ leaf reads. `deploy_real`, `deploy_sim` and `deploy_leaves` record these expectations per target. The ensemble costs one real step, zero simulation and `ensemble_leaves` = 2p₁ reads. Counts exclude table construction, solver runtime and the population audit.

```sh
cargo test --locked -p mcts-validation --example return_covariance
cargo run --locked --release -p mcts-validation --example return_covariance -- --coupling > coupling.csv
```
