# Does Clustering Predicted Motion Improve Control?

**On CartPole with full observations**, direct decisions gained 239 points and MCTS gained 134 when clustering predicted changes. **On Pendulum with position history**, both lost about 207 points even though prediction beat the mean baseline in every block. Better motion prediction alone gives little guidance for choosing a partition.

A [retrospective check](bellman.md) compares motion and Bellman errors on identical validation rows and asks which errors reveal losses in real return.

## What the Predictor Learns

The [protocol](prediction-protocol.md) and [checksum](prediction-protocol.sha256) predate the new blocks. The [experiment](prediction.rs) gives both partitions identical random trajectories and the same [visible features](README.md). Fit the standardization on 4,096 current training observations. The raw partition uses these standardized coordinates z. For each action, fit a [linear map](../../../../../src/learning/linear.rs) from z and a constant to the next z minus the current z. Use the observed final frame at each episode boundary. The loss sums squared errors plus a unit penalty on every squared coefficient, including the constant. Only the controller model sees rewards.

Concatenate the predicted changes for every action and fit 32 centers to those vectors. If an action predicts Wₐz + bₐ, the squared distance between two such vectors is **Σₐ ‖Wₐ(z − z′)‖²**. The offsets cancel. This changes the importance of directions in the visible input. It cannot distinguish identical inputs or guarantee that two nearby points have similar rewards. This one-step predictor makes no claim to represent the distribution of future observations.

## Real Return and Model Optimism

Both controllers use the [existing planners](budgets.md) with three initial sweeps and 256 visits per cluster for MCTS. Each block tests them from 32 paired starts. **Change** subtracts raw return from prediction return. **Losses** counts blocks with lower real return. Parentheses show standard errors of paired differences across eight independent blocks.

**Model Change** compares the returns each partition's empirical model forecasts for its own controller. Score both forecasts over the task horizon without discounting from the actual reset clusters. **Optimism** subtracts real return from the forecast, shown as raw → prediction.

| Task | View | Policy | Raw | Prediction | Change | Losses | Model Change | Optimism |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CartPole | Position | Direct | 15.76 | 13.77 | −1.99 (1.88) | 5 | −1.02 | 18.12 → 19.09 |
| CartPole | Position | MCTS | 13.91 | 16.05 | 2.14 (1.75) | 2 | −2.75 | 22.13 → 17.24 |
| CartPole | History | Direct | 32.42 | 35.25 | 2.83 (13.77) | 4 | −2.08 | 1.08 → −3.82 |
| CartPole | History | MCTS | 30.72 | 18.30 | −12.42 (5.79) | 6 | −2.30 | 1.60 → 11.72 |
| CartPole | Full | Direct | 93.05 | 332.30 | 239.24 (65.95) | 1 | 189.83 | 107.65 → 58.24 |
| CartPole | Full | MCTS | 42.09 | 176.30 | 134.21 (68.24) | 2 | 128.06 | 31.40 → 25.25 |
| Pendulum | Position | Direct | −1,239.11 | −1,227.08 | 12.03 (21.27) | 3 | −47.93 | 522.02 → 462.07 |
| Pendulum | Position | MCTS | −1,233.80 | −1,218.08 | 15.72 (25.93) | 4 | −49.55 | 567.16 → 501.89 |
| Pendulum | History | Direct | −1,224.72 | −1,432.26 | −207.54 (83.16) | 8 | 90.86 | 139.30 → 437.70 |
| Pendulum | History | MCTS | −1,312.15 | −1,519.34 | −207.18 (88.86) | 6 | −32.57 | 309.41 → 484.03 |
| Pendulum | Full | Direct | −1,248.96 | −1,451.93 | −202.97 (69.11) | 6 | 6.61 | 186.87 → 396.44 |
| Pendulum | Full | MCTS | −1,331.72 | −1,459.92 | −128.20 (42.02) | 7 | −41.47 | 320.21 → 406.94 |

- **Pendulum History.** For direct decisions the model forecast rose by 90.86 while real return fell in every block. Optimism increased by 298.40 points (SE 87.46).
- **Pendulum Full, block 2.** The diagnostic motion loss fell from 0.08268 for the mean to 0.05332 for the linear predictor. Every cluster and action pair had at least 15 samples. The direct and MCTS forecasts rose by 183.11 and 36.30 respectively. Both controllers lost on **all 32 starts**, averaging losses of 398.28 and 187.99.

## What Search Added

These changes compare MCTS with direct decisions in the same partition. **Minimum Count** gives the smallest number of observations for any cluster and action pair across the eight fits, raw → prediction. Only CartPole Position in block 2 lacked a pair in the predictive partition. Each controller could choose only observed actions.

| Task | View | Raw | Prediction | Minimum Count |
| --- | --- | ---: | ---: | ---: |
| CartPole | Position | −1.84 (2.26) | 2.29 (2.37) | 1 → 0 |
| CartPole | History | −1.70 (5.80) | −16.95 (12.31) | 1 → 1 |
| CartPole | Full | −50.96 (22.33) | −156.00 (102.60) | 1 → 1 |
| Pendulum | Position | 5.30 (11.18) | 9.00 (18.45) | 5 → 6 |
| Pendulum | History | −87.43 (54.45) | −87.07 (53.28) | 13 → 10 |
| Pendulum | Full | −82.76 (45.58) | −7.99 (64.52) | 15 → 11 |

On CartPole Full the largest mean gain from changing representation came with direct decisions. In block 0 their mean rose from 77.81 points to 500, reaching the limit on every start. MCTS dropped from 61.59 to 32.19. Even in this favorable setting, improving the representation and adding search had different effects.

## Predicting Motion on Separate Trajectories

**Mean** and **Linear** show average squared error summed across coordinates per transition on 1,024 fresh random transitions per block. Both use the action actually taken. The baseline always predicts the training mean change for that action. **Gain** subtracts linear loss from baseline loss. Here **Optimism** is training gain minus diagnostic gain. Different views predict different targets.

| Task | View | Mean | Linear | Training Gain | Diagnostic Gain | Optimism |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CartPole | Position | 0.046507 | 0.025373 | 0.02209 | 0.02113 (0.00121) | 0.00095 (0.00098) |
| CartPole | History | 0.358278 | 0.317463 | 0.04207 | 0.04082 (0.00138) | 0.00125 (0.00129) |
| CartPole | Full | 0.047833 | 0.000006 | 0.04749 | 0.04783 (0.00162) | −0.00033 (0.00120) |
| Pendulum | Position | 0.075919 | 0.075513 | 0.00122 | 0.00041 (0.00023) | 0.00081 (0.00028) |
| Pendulum | History | 0.096914 | 0.056058 | 0.04115 | 0.04086 (0.00379) | 0.00029 (0.00334) |
| Pendulum | Full | 0.096734 | 0.055900 | 0.04113 | 0.04083 (0.00382) | 0.00030 (0.00338) |

The linear predictor improved on the mean in 46 of 48 diagnostic comparisons. Both losses occurred on Pendulum Position, in blocks 1 and 2. The diagnostic samples random actions. A controller can visit a different set of states. Even an accurate motion model can assign little weight to a slowly changing coordinate that matters for return. This experiment does not isolate either mechanism.

## Cost and Reproduction

Each row covers 24 partitions. **Direct** and **MCTS** count recurrent model requests. **Encodings** includes vectors for clustering, empirical model construction, and both real policies. **Live** counts the subset from real decisions. CartPole episodes last longer when controllers keep the pole upright. **Fits** counts the additional linear maps.

| Task | Map | Direct | MCTS | Encodings | Live | Fits | Linear Predictions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CartPole | Raw | 1,536 | 166,870 | 348,876 | 58,356 | 0 | 0 |
| CartPole | Prediction | 1,535 | 166,218 | 442,062 | 151,542 | 48 | 884,124 |
| Pendulum | Raw | 2,304 | 196,608 | 602,112 | 307,200 | 0 | 0 |
| Pendulum | Prediction | 2,304 | 196,608 | 602,112 | 307,200 | 72 | 1,806,336 |

Each encoding in the predictive partition calls two or three linear maps with 20 coefficients each. The center width rises from four to eight or twelve. Computing both motion losses adds 122,880 individual linear predictions per task outside the table. The counts exclude arithmetic in clustering and policy evaluation. Equal visit budgets leave these costs unequal.

The [archive](../../../measurements/index.md#representation-aggregation) retains both partitions. Win, loss, and worst-start columns compare each decision method with its raw counterpart. Block and start indices begin at zero. The [checker](verify_prediction.py) verifies coverage and counts and accepts a replay for byte comparison.

```sh
d=crates/bench/compare/representation/aggregation
(cd "$d" && sha256sum --check prediction-protocol.sha256)
cargo test --locked -p arbolearn --example aggregation
csv=$(mktemp)
cargo run --locked --release -p arbolearn --example aggregation -- --prediction > "$csv"
python3 -BS "$d/verify_prediction.py" "$csv"
```
