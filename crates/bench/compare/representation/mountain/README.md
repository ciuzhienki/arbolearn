# Predict Motion From Position Alone

The [MountainCar example](world.rs) uses observed position changes to predict where three short action sequences will end. The learner sees only position and the executed action. It learns from 25,600 transitions without rewards, velocity labels, or a search teacher. The first evaluation measures local stabilization. A [second evaluation](#does-better-prediction-help-the-car-climb) uses the real task return. The same predictor reached the top on all 512 test starts when used to build momentum and on none when used to stay near the starting position.

## What the Model Learns

At step t, let x be the observed position, d the change since the previous frame, and a the chosen action. Set d to zero at reset. Predict the next change y from the six features 1, x, x², x³, d and a − 1. Only the label uses the next observation. Include the final transition before each reset. The [linear fit](../../../../../src/learning/linear.rs) minimizes summed squared errors plus 10⁻⁶ times the sum of squared coefficients.

For finite second moments, squared loss targets the conditional mean. The cubic approximates smooth motion over the observed range. The lag carries information about velocity. Sampling each primitive uniformly during training covers all actions without using hidden state. To forecast eight steps, add each predicted change to x and use it as the next d. Uncertainty and prediction errors can accumulate during this recursion.

## What the Predictions Buy

Each [block](../../../measurements/index.md#representation-mountain) fits on 16 random episodes. Test on 16 fresh resets, drawing a new uniform command every step or every eight steps. Block b runs from 0 through 7. Reset seeds start at 31,000,000 + 1,000b for training and 100 later for testing. Add 1,000,000 for the action stream. Each episode lasts up to 200 steps. Both test policies use the same resets.

At each eight-step boundary choose between coasting, pushing left, and pushing right for eight steps. Break ties in that order. Choose before executing any evaluation clones. Each clone stops at the first terminal or the end of the sequence. Excess movement is the absolute displacement of the chosen sequence minus the smallest of the three actual displacements. The table averages block means. MSE is one-step mean squared error.

| Predictor | Random MSE | Repeated MSE | Random Excess Movement | Repeated Excess Movement |
| --- | ---: | ---: | ---: | ---: |
| Training mean | 4.31e-5 | 2.35e-4 | 0.01997 | 0.02710 |
| Mean by action | 4.25e-5 | 2.29e-4 | 0.01997 | 0.02710 |
| Stay in place | 4.31e-5 | 2.34e-4 | 0.01997 | 0.02710 |
| Repeat d | 9.71e-7 | 2.10e-6 | 0.01997 | 0.02710 |
| d plus mean of y − d by action | 3.10e-7 | 1.53e-6 | 0.00446 | 0.00620 |
| Fit without d | 4.25e-5 | 2.57e-4 | 0.01994 | 0.02681 |
| Fit without action | 6.66e-7 | 9.21e-7 | 0.01997 | 0.02710 |
| Full fit | 5.23e-14 | 8.22e-8 | 0 | 0.0000218 |

All models share the same 3,200 complete random windows and 3,196 complete repeated-action windows. Two repeated-action episodes ended early. Including one partial window changes the full fit's repeated-action excess movement from 0.000021815 to 0.000021810. Evaluation clones cost another 76,800 and 76,716 steps respectively. The CSV records excess movement in `regret` and `all_regret`, the smallest actual displacement in `oracle`, and eight-step error across all three sequences in `endpoint_mse`.

## Where the Assumptions Break

- **Hidden motion.** Seeds 31000103 and 31000107 both show position −0.51576799 and action left at steps 11 and 146, counting from zero. The stored positions match exactly. The next changes have opposite signs, +0.00067705 and −0.00722337. The lagged model predicts both signs.
- **Impact.** Nine of 25,573 repeated-action transitions touch the left wall. They account for 83.15% of the full fit's squared error. The wall cancels outward velocity, even when d is negative. On seed 31004106 at step 171 the model predicts leftward movement as the car moves right.
- **Extrapolation.** Under repeated actions 4,588 test positions fall outside their training range. In block 3 the fit without d has eight-step MSE above 10⁹. All predictions remain in the averages.

## Does Better Prediction Help the Car Climb?

The [environment](../../../../envs/src/classic.rs) charges one point per physical step until the car reaches the goal or the 200-step deadline. The [return experiment](task.rs) freezes the same eight fits. At each decision forecast the effect of repeating each action for D steps. Choose the largest absolute displacement to build momentum. Execute the chosen sequence with [Options](../../../../../src/rl/options.rs), updating the visible history on every physical step. The [protocol](return-protocol.md) and its [checksum](return-protocol.sha256) were fixed before measuring returns.

For each model and training block choose D from 1, 2, 4, and 8 by real return on 16 new validation starts. Test on 64 more starts. All candidates share the same resets. Training never sees rewards. Duration selection does. Each predictive rule has a budget of 600 model calls per episode. The direct sign rule pushes in the direction of the last displacement, going right at rest, and needs no model.

| Selected Rule | Goals Out of 512 | Mean Return | Mean Decisions | Mean Predictions |
| --- | ---: | ---: | ---: | ---: |
| Full fit | 512 | −112.586 | 77.54 | 338.21 |
| Lag plus mean residual by action | 511 | −124.016 | 124.02 | 372.05 |
| Direct sign | 512 | −119.381 | 119.38 | 0 |

The full fit improved mean return in all eight blocks against both controls. The mean paired gain against the lag baseline was 11.430 points with standard error 2.100 across blocks. It won 420 starts, tied 33, and lost 59. Against direct sign the gain was 6.795 with standard error 1.467. It won 385 starts, tied 38, and lost 89. On seed 31000309 the selected two-step forecast needed 184 steps. Both controls finished in 123.

**Prediction error alone can mislead.** Removing action from the fit gave lower repeated-action MSE than the lag baseline, yet the model tied all actions and coasted to timeout. The mean and history-free fits also failed on every test. Even the full fit failed every time when used to minimize movement or maximize rightward progress instead of absolute movement.

| Fixed D With Full Fit | Blocks Selected | Goals Out of 512 | Mean Return | Mean Decisions | Mean Predictions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 511 | −112.676 | 112.68 | 338.03 |
| 2 | 5 | 512 | −112.662 | 56.46 | 338.73 |
| 4 | 0 | 512 | −113.113 | 28.77 | 345.23 |
| 8 | 0 | 509 | −117.518 | 15.07 | 361.73 |

Fixed D = 2 roughly halved decisions relative to D = 1 at similar return. Selecting D gained only 0.076 points over fixing it at two, with standard error 0.141. Validating all four lengths for the full fit used 57,390 real steps and 174,219 predictions. The eight-step rule timed out on seeds 31003334, 31003345, and 31005357. This comparison varies the forecast horizon and commitment length together. All three programs are fixed by hand.

The [return archive](../../../measurements/index.md#representation-mountain) retains every duration. Return and work columns are sums. Each paired comparison uses the duration selected for its reference in that block. The `lag` and `sign` columns report wins, losses, and the first worst seed with its return difference. The [checker](verify_return.py) reconstructs validation choices, verifies the costs, and reports paired block differences.

## When Does It Help to Decide Again?

The [intervention](replan.rs) forecasts H steps and executes D. The [protocol](replan-protocol.md) and [checksum](replan-protocol.sha256) fix the grid and 512 fresh starts. Each start uses the same fitted model across all rows. There is no further selection. The physical limit stays at 200 steps. Each decision costs 3H predictions, even if the car finishes early. The [archive](../../../measurements/index.md#representation-mountain) compares each row with (8, 8) in `base` and with (8, D) in `fixed`. Both references use scheduled decisions only.

| H | D | Goals Out of 512 | Mean Return | Mean Decisions | Mean Predictions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 511 | −116.082 | 116.08 | 348.25 |
| 2 | 1 | 511 | −115.713 | 115.71 | 694.28 |
| 2 | 2 | 511 | −116.123 | 58.19 | 349.14 |
| 4 | 1 | 511 | −115.234 | 115.23 | 1,382.81 |
| 4 | 2 | 511 | −114.834 | 57.53 | 690.35 |
| 4 | 4 | 511 | −116.674 | 29.64 | 355.73 |
| 8 | 1 | 511 | −118.268 | 118.27 | 2,838.42 |
| 8 | 2 | 508 | −117.650 | 58.99 | 1,415.81 |
| 8 | 4 | 507 | −118.811 | 30.14 | 723.42 |
| 8 | 8 | 507 | −120.555 | 15.46 | 371.16 |
| 8 | 8 with turn reviews | 507 | −118.551 | 16.90 | 405.70 |

Moving from (8, 8) to (2, 2) gained 4.432 points on average. The [checker](verify_replan.py) splits this gain along the chosen path and computes standard errors across eight paired blocks.

- **Shorter commitment at H = 8.** Moving to D = 2 gained 2.904 points with standard error 0.177. It improved 318 starts, hurt none, and rescued one timeout. Moving again to D = 1 doubled the predictions and lowered mean return. On seed 31000644 the (8, 1) rule lost 90 points against (8, 8).
- **Shorter forecast at D = 2.** Moving to H = 2 gained 1.527 points with standard error 0.975. The mean hides uneven effects. It won 115 starts and lost 364 against (8, 2), with gains in five of eight blocks. Against (8, 8) it recovered all five timeouts but introduced one.

**Reviewing a turn saves steps on successful climbs.** At (8, 8) interrupt if consecutive observed displacements have opposite signs inside an interval. Forecast eight steps again and keep the next scheduled decision at the original boundary. Of 901 extra decisions, 305 changed the action. The rule gained 2.004 points with standard error 0.116, improving 278 starts and hurting none. It used fewer calls than deciding every four steps at H = 8 and still missed the same five goals.

**A visible turn can come too late.** On each of the [three earlier timeouts](../../../measurements/index.md#representation-mountain), the first action change came after step 32 and the first visible reversal after step 35. Of 175 possible single extra reviews per start, only a review after step 31 reached the goal. The turn rule failed all three. At H = 8, deciding every two or four steps also failed, while deciding every step succeeded in 169 or 170 steps. At H = D = 2 all three took 101 steps. The successful review time comes from hindsight and supplies no trigger for new starts.

## Reproduce

Run from the repository root. The [motion checker](verify.py) compares 128 rows with the saved results and checks selected errors against an independent Python pilot. The Rust tests cover hidden motion, wall contact, duration ties, and real task losses.

```sh
d=crates/bench/compare/representation/mountain
cargo test --locked --release -p arbolearn --example mountain_world
csv=$(mktemp)
cargo run --locked --release -p arbolearn --example mountain_world > "$csv"
python3 -BS "$d/verify.py" "$csv"
(cd "$d" && sha256sum --check return-protocol.sha256 replan-protocol.sha256)
cargo run --locked --release -p arbolearn --example mountain_world -- --return > "$csv"
python3 -BS "$d/verify_return.py" "$csv"
timeouts=$(mktemp)
cargo run --locked --release -p arbolearn --example mountain_world -- --replan > "$csv"
cargo run --locked --release -p arbolearn --example mountain_world -- --timeouts > "$timeouts"
python3 -BS "$d/verify_replan.py" "$csv" "$timeouts"
```
