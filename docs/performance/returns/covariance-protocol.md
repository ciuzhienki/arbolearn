# Does Cross-Horizon Covariance Improve Return Estimates?

## Frozen Comparison

The [existing return tests](../../../tests/adaptive_returns.rs) vary the quality of the critic. Here we keep the mean error and variance of every candidate fixed and change which correlations the [solver](../../../src/rl/returns/_adaptive/_fit.rs) can see. Measure prediction error at the reset state under a fixed policy. A gain in this experiment says little about the policy that a learner might later train with these targets.

Use the uniform distribution over legal actions. Count at most 13 decisions with agent discount 0.9 and zero continuation after decision 13 or a terminal transition. Evaluate the exact finite value by dynamic programming. The [inventory task](../../../crates/validation/examples/common/inventory.rs) shares its dynamics, reset stock, and costs with the replay experiment. Its policy, discount, and scoring horizon here differ.

| Task | Seeds, Inclusive |
|---|---|
| FrozenLake with slip | 9113000--9113063 |
| Slippery CliffWalking | 9114000--9114063 |
| Inventory with stochastic demand | 9115000--9115063 |

For each seed, fork the generator in this order.

1. Fit transition model A with four true draws per legal state and action pair.
2. Fit B the same way with independent draws. Each model estimates probabilities and conditional mean rewards given the successor. The latter can reduce within-successor reward noise.
3. Generate 512 independent true trajectories for the noisy calibration labels.
4. Generate 512 calibration paths, each with two versions. Both share the actual first transition. Continue one in the true task and one in A. Start the two tails with identical generator states. Fork afresh for every reset.
5. Freeze every choice below before generating 1024 new pairs of paths for scoring.

Cross the two paths with three critics (zero, exact evaluation in B, exact evaluation in the true task) and two labels (true reset value, independent trajectory return). At depth d a live critic uses 13 − d remaining decisions. The label and prediction estimate the state value under the same policy. Each draws its own first action. Use the first 32 and all 512 calibration pairs. Fit no parameters on the scoring paths.

## Isolating Covariance

For each calibration path take the backed-up predictions at depths 1, 2, 4, 8, and 13 from the same prefix. Subtract the label. Let b and C be the mean and population covariance of these five errors. Shared noise from an independent label adds the same constant to every entry of C in expectation. This leaves the population objective's minimizer unchanged for the full fit. If only the diagonal remains, the extra term favors spreading the weights.

The full fit minimizes squared bias plus variance on the simplex. The diagonal fit uses the same solver with the same b and marginal variances. Construct two equally weighted vectors per coordinate i, in the original fit's scaled units.

```text
b ± sqrt(5 C_ii) e_i
```

Here `e_i` is a coordinate vector. The ten synthetic vectors have covariance diag(C) and mean b. Feed them through identity edges with zero labels. Check the resulting moments after undoing the synthetic fit's own scale. These vectors use only calibration statistics and add no observations. Report signed bias, diagonal variance and the sum of off-diagonal contributions for both plans under the **original** C. Squaring the bias and adding both contributions reconstructs calibration MSE.

## Scoring and Work

Compare both frozen mixtures, one step, the full rollout and the single horizon with the lowest calibration MSE. Score all five on exactly the same held-out paths against the true reset value. The primary difference is full minus diagonal MSE. A negative value favors the full fit. Also compare full minus the best single horizon chosen during calibration. Report each task and condition separately. With 64 paired seeds per condition, summarize the mean, sample standard error of the paired difference, wins, losses, and worst seed. Count differences within `1e-12 * (1 + |a| + |b|)` as ties for the two mean squared errors a and b. Keep the unrounded differences for means and errors. All comparisons are descriptive.

The [experiment](../../../crates/validation/examples/return_covariance.rs) emits 4608 rows. The 24 rows per task and seed reuse models, trajectories, and nested prefixes. Never sum work across those rows or count them as independent replications.

- `model_draws` and `critic_draws` charge A or B once when the respective fit is needed. The oracle cases require knowledge of the task.
- `train_steps` and `test_steps` count transitions to collect all horizons. In the hybrid case, only the first step per path comes from the true task. `label_steps` counts additional independent true transitions. `train_leaves` counts distinct live critic requests per path across all candidate depths.
- `single_steps`, `full_steps` and `diag_steps` estimate the transitions needed to deploy each plan on the scoring paths. Share one prefix and stop at termination or the deepest positive weight. The matching leaf counts include only active live depths. The zero critic needs no reads. Divide by 1024 for costs per target. The scoring code evaluates all horizons for comparison. These counts omit fitting, table construction, and elapsed time.

```sh
cargo test --locked -p mcts-validation --example return_covariance
cargo run --locked --release -p mcts-validation --example return_covariance > return_covariance.csv
```
