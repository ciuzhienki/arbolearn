# Planning from Recorded Experience

These [planning experiments](../design/planning.md) ask when a policy benefits from search. In CartPole the fitted model chooses whether to search at all. In a finite task search refreshes estimates on recorded states. A separate board experiment compares a frozen neural teacher with a teacher refreshed after each update. Unless marked otherwise, the runs use a CPU.

```sh
cargo run --release --example cart_pole_model
cargo run --release --example cart_pole_model -- --confirm
cargo run --release --example model_based
cargo run --manifest-path crates/burn/Cargo.toml --example board -- --offline
```

## Continuous State Control

The [CartPole experiment](../../examples/cart_pole_model.rs) gets 8,192 real steps of uniformly random pushes per training seed. Each step before failure and the step that ends the run earn one point, up to 500 points per episode. The [models](../design/planning.md#learn-continuous-dynamics) see the public observation and action. They know the reward and the position and angle limits. They have no access to the simulator's internal state or equations of motion.

| Controller | Initial Run | Confirmation Run | Confirmation SD across Seeds |
|---|---:|---:|---:|
| Highest fitted action value | 424.70 | 408.60 | 105.25 |
| Search with zero leaf values, 32 visits | 205.45 | 204.89 | 0.22 |
| Search with fitted leaf values, 2 visits | 297.99 | 292.83 | 141.89 |
| Search with fitted leaf values, 8 visits | 435.34 | 432.65 | 95.80 |
| Search with fitted leaf values, 32 visits | 320.12 | 357.38 | 117.80 |
| Select in the fitted simulator | 493.91 | 491.88 | 29.39 |

The confirmation run chose direct control 14 times, 2 visits four times, 8 visits eight times, and 32 visits six times. The selection improved on direct control for 18 training seeds and tied it for 14. The mean paired gain was 83.28 points with a standard error of 18.02 across the 32 training seeds. The worst selected controller averaged 340.86. The [budget study](budget.md) attributes much of the drop at 32 visits to the position dependence of the learned leaf values. It also tests alternative dynamics and a task with hidden velocities.

### Validation and Cost

- Fit a linear change in all four state coordinates with a ridge penalty of `1e-6`. Fit the discounted Monte Carlo return under random behavior with penalty `0.01` and discount `0.99`. Use all 15 pairwise products with repetition of the four coordinates and a signed push. The squared push is the constant feature. Only complete episodes train this second predictor. Clip its predictions to the possible range from 1 to 100.
- A search starts from the current public observation with uniform priors, sequential halving, no root noise, and packets of one. A new leaf gets either zero or the higher fitted return of its two pushes. The search uses the same discount as training.
- Before testing any controller, simulate the direct policy and each fitted-leaf search budget from the first eight recorded starts. Choose the highest mean undiscounted return, breaking exact ties in favor of less search. This costs up to 16,000 simulated control steps plus up to 168,000 search visits per trained model. Testing the selected policy can also require search at every decision.
- A pilot used training seeds 41, 128, and 257. The initial run used 311, 313, 317, 331, 337, 347, 349, 353, 359, and 367. It used 32 independent test starts from seed 7123. The confirmation run repeated the protocol with training seeds 1000 through 1031 and 64 test starts from seed 81173. Each controller saw the same test starts within a run. The initial and confirmation columns report the mean across fitted models.
- Check one-step predictions on a separate 2,048-step random trajectory stream from seed 81991 or 91517 respectively. In the confirmation run, velocity and angular velocity root mean squared errors were about 0.09% and 0.63% of the error of predicting no change. No one-step terminal classification disagreed. This check cannot measure accumulated errors after many simulated moves or accuracy outside the observed distribution.

The results cover a task with simple dynamics and two actions. Validation adds work and can favor a policy that exploits errors in the learned model. Hold back real episodes for the final score. The [policy search](learning.md) and [PPO](standard.md#parallel-training) examples use different data and training budgets.

## Planning in a Learned Lake

The [finite model experiment](../../examples/model_based.rs) collects 32,000 real steps per seed with uniform actions. It knows the start ID, 16 state IDs, and four action slots. It never reads the map or the simulator's transition table. The fitted model covers all 44 legal pairs in the 11 observed decision states. Each round uses the current frozen values to search all 11 states, then replaces them with the expected returns under the improved policies. Evaluation plays the recorded recommendation for each state.

Each seed starts from three value iteration sweeps at a discount of 0.97. Search uses tracking at both the root and interior, one visit per request, uniform priors, and zero root noise. Each schedule allows 256 visits per state in total. Starting more trees incurs additional setup work. Only the selected policy uses extra validation runs.

| Policy | Dry Success | Slippery Success | Slippery SD across Seeds |
|---|---:|---:|---:|
| Three sweeps alone | 0% | 31.04% | 19.90 points |
| One round of 256 visits | 100% | 12.38% | 8.08 points |
| Last of 16 rounds of 16 visits | 0% | 54.61% | 12.93 points |
| Last of four rounds of 64 visits | 100% | 53.63% | 14.88 points |
| Best of four on the fitted model | 100% | 58.95% | 14.81 points |
| Value iteration to convergence on the fitted model | 100% | 67.93% | 3.96 points |

On the slippery lake, four rounds beat a single search on all ten collection seeds before checkpoint selection. The mean gain was 41.25 percentage points. Selecting a checkpoint added another 5.31 points. It improved three seeds and tied seven. The dry lake shows why a small budget per round can fail. On this small table, converged value iteration remains a strong and inexpensive baseline.

### Protocol

- Collect with seeds 251, 271, 293, 313, 347, 373, 397, 421, 457, and 479. The table shows means and sample standard deviations over those ten fitted models.
- Select among the four policies using 128 simulated episodes per round on the fitted model, starting with seed 119. Keep the first winner on ties. This adds up to 512 simulated episodes per seed.
- Evaluate each committed policy on 512 episodes of the actual environment from the same seed 8042. Both evaluation and selection stop after 100 steps. Success is reaching the goal. The discount affects planning. The reported reward is undiscounted.
- The example prints the paired difference and its standard error over episodes within each seed. Those errors describe variation across evaluation episodes for a fixed model. The table describes variation across training seeds.
- The value iteration reference uses tolerance `1e-10` and a limit of 2,000 sweeps. Neither its training cost nor that of the three-sweep baseline matches the visit budget. No learned policy receives the reference values.

## Frozen and Refreshed Teachers

The [offline board experiment](../../crates/burn/examples/board/offline.rs) records 2,048 decisions from uniformly random play starting after five marks. Each learner starts from the same weights and takes 384 Adam updates on matching samples of 64 positions. Both teachers run fresh searches with 12 visits, packets of three, and no root noise. One keeps the initial network. The other copies the current student before each update. Neither can see the evaluation labels.

Evaluation uses the student alone on earlier positions with four marks. Exhaustive minimax distinguishes moves on 640 of the 756 boards. The score counts positions where the selected move attains the best possible result.

| Seed | Initial | Frozen Teacher | Refreshed Teacher |
|---|---:|---:|---:|
| 17 | 207 | 475 | 473 |
| 61 | 236 | 494 | 484 |
| 105 | 214 | 477 | 489 |
| Combined correct choices | 657 / 1,920 | 1,446 / 1,920 | 1,446 / 1,920 |

Both trained networks improved on the initialization. Updating the teacher gave no aggregate gain in this run. The same 640 boards recur across three seeds. The denominator counts repeated evaluations. For a fixed deterministic teacher, caching its labels could avoid repeated searches. The experiment deliberately recomputes both sides to match search work.

A separate run on [HW6](../../crates/bench/measurements/hardware.md) with the same seeds gave 1,445 correct choices with the frozen teacher and 1,442 with the refreshed teacher. The initial score was again 657. The extra search for new labels did not improve the total score in either run.

For online play with changing trajectories, see the [self-play measurements](learning.md). For timing and precision checks on fixed batches, see the [Python comparison](tables.md).
