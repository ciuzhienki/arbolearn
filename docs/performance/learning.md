# Learning Experiments

These are small regression tasks. They test whether each path learns from interaction and behaves sensibly on evaluation data. A result on one task says little about the relative quality of different algorithms on other tasks. The [learning guide](../design/learning.md) gives the commands to run one example at a time.

For standard task scores, remote sampling, and GPU comparisons, see the [standard benchmarks](standard.md).

## Reproduce the Checks

Run the following commands at the repository root. When replaying a preregistered protocol in the current checkout, use `-p arbolearn` for the historical `-p mcts` and `-p arbolearn-validation` for `-p mcts-validation`. Example tests run the listed training seeds. The printed results use Rust 1.100.1 on a CPU worker, with Burn 0.22.1 and its `Flex` backend for the neural examples.

```sh
cargo test --lib rl::
cargo test --examples
for example in bandit key_grid delayed_cue cart_pole self_play
do
    cargo run --release --quiet --example "$example"
done
cargo test --manifest-path crates/burn/Cargo.toml
cargo test --manifest-path crates/burn/Cargo.toml --examples -- --test-threads=1 --nocapture
```

Each control task uses a fixed sequence of evaluation starts, separate from training. The untrained and trained policies see the same starts. Multiple training seeds reuse this sequence. Three runs of 128 trials therefore cover 128 evaluation starts. Changing the backend can change floating-point reductions, predicted actions, and subsequent training data.

## Rust Core

| Example | Training Budget | Evaluation | Before | After |
|---|---|---|---|---|
| [Contextual bandit](../../examples/bandit.rs) | 2,000 decisions, seed 37 | Mean reward over 4,000 new draws | 0.493 | 0.895 |
| [Key and door](../../examples/key_grid.rs) | 10,000 decisions, seed 31 | Mean length and timeouts in 100 trials | 39.06 steps, 90 timeouts | 10 steps, zero timeouts |
| [Delayed cue](../../examples/delayed_cue.rs) | 1,500 decisions, seed 17 | Correct answers over 4,096 trials with one frame vs three | 50.42% with one frame | 100% with three |
| [Cart and pole](../../examples/cart_pole.rs) | 10 generations of 64 policies on six starts per generation | Mean length over 100 trials, capped at 500 | 9.37 | 500.00 |
| [Take away](../../examples/self_play.rs) | 240 self-play games, seed 11 | Optimal moves without search | 10/16 | 16/16 |

The bandit rewards the best arm with probability 0.90. Matching the 4,000 contexts and random reward thresholds gives a mean improvement of 0.4020 with a paired standard error of 0.0078. This measures the variation across trials at fixed policies. The test also checks training seeds 3, 18, and 711.

In the grid, three moves to pick up the key, four horizontal moves, and three moves up reach the goal. Q-learning, expected SARSA, and three-step replay found this shortest path in all trials for seeds 31, 44, and 150. Replay uses eight independent streams.

The delayed cue row compares observation histories after equal training. The first frame shows the answer. Two frames later the agent has to choose. With one or two frames the choice has no information about the answer. With three frames the policy chose correctly on every evaluation trial for seeds 17, 61, and 103.

The cart and pole follow the [classic control task](https://gymnasium.farama.org/environments/classic_control/cart_pole/). The implementation solves the coupled equations for a uniform rod and a cart, then advances both with a 20 ms Euler step. It uses the Rust random stream and double precision. The policy has four weights, and training observes only episode totals. Seeds 41, 128, and 257 all reached the evaluation cap. The take-away test covers both sides of every winning position in the training domain, including for seeds 58 and 93. This checks imitation on familiar states.

### Time a Table Update

The [CPU benchmark](../../crates/bench/runner/tests/learning.rs) reports median time per decision after a warmup. Each of the eleven timed runs must match the warmup's result. The grid includes observation construction, action selection, and learning. The other cases reuse the action lists to measure selection and expected SARSA as the number of legal actions varies.

```sh
cargo test -p arbolearn-bench --release --test learning -- --ignored --nocapture
```

During development we compared two optimized builds with Rust 1.100.1 on a single pinned CPU. During the backup the first build looked up the next state for each legal action. Both action selection and the backup allocated a vector of action values. The second build looked up the state once per list and used a stack buffer for up to 16 values. Both ran the grid for 140,000 decisions per trial. We reversed their order on alternate trials and checked matching results. Across eleven pairs after a warmup, the median ratios of new to old time were 0.841 for Q-learning and 0.840 for expected SARSA. The command above measures the current code. Timings depend on the machine and task.

## Neural Control

Score a stop or arrival from the final position and velocity. An escape or timeout counts as a failure. Each row tests 128 initial conditions with exploration off. Returns are undiscounted.

| Task | Seed | Initial Successes | Final Successes | Initial Return | Final Return |
|---|---|---|---|---|---|
| [Braking](../../crates/burn/examples/braking.rs) | 31 | 0 | 128 | −0.951 | +1.749 |
| Braking | 97 | 0 | 128 | −1.510 | +1.756 |
| Braking | 148 | 2 | 128 | −0.932 | +1.760 |
| [Two-dimensional control](../../crates/burn/examples/reach.rs) | 29 | 5 | 128 | −7.228 | +2.347 |
| Two-dimensional control | 73 | 0 | 128 | −7.610 | +2.322 |
| Two-dimensional control | 127 | 1 | 128 | −7.696 | +2.358 |

Double DQN takes 4,800 real decisions across eight carts. A warmup of 128 decisions followed by four updates per eight new rows gives 2,340 optimizer steps. The rate starts at 0.004. Over the final 240 rounds it decreases linearly to 0.0004. PPO takes 80 rollouts of 16 steps across 16 environments. Four shuffled passes of batches of 64 give 1,280 optimizer steps over 20,480 decisions. Its trained mean length ranges from 4.37 to 4.42 steps.

### Offline Return Targets

The [offline experiment](../../crates/burn/examples/braking/offline.rs) freezes 4,096 real transitions per training seed. Each action has probability one third. A timeout after 24 steps retains the final observation. Within a seed all methods use the same rows, a network with two inputs, 32 hidden units and three outputs, the same initial parameters, and the same 16 permutations of the rows. Each run uses 1,024 Adam updates of 64 recorded actions, Huber loss, a rate of 0.003, and a discount of 0.95. Evaluation gives each fitted policy the same 128 unseen starts with seed 913. The table averages eight fits per method.

| Teacher | Lambda | Mean Stops out of 128 | Mean Steps | Mean Absolute Final Position | Mean Return |
|---|---:|---:|---:|---:|---:|
| Expected SARSA | 0 | 119.625 | 6.613 | 0.0750 | 1.58739 |
| Tree Backup | 0.85 | 117.875 | 6.946 | 0.0789 | 1.55377 |
| Retrace | 0.85 | 114.875 | 7.564 | 0.0881 | 1.49168 |
| Greedy one-step model | 0.85 | 128 | 4.993 | 0.0523 | 1.75335 |
| Search with 32 visits | 0.85 | 128 | 5.194 | 0.0773 | 1.72033 |

The first three rows estimate the next decision with a target network frozen for each epoch. The target chooses uniformly with probability 0.15 and otherwise maximizes Q. All failures were timeouts. The last two teachers have extra information. They know the equations of motion, operate on the same rounded inputs as the network, and assign zero to leaves. Both use [Retrace](../design/planning.md#evaluate-recorded-actions) on the real actions. The one-step model chooses the first greedy action. Search uses the improved distribution with zero exploration noise. A fixed teacher needs one pass over the recordings. Equal optimizer steps do not imply equal computation.

#### Why the Search Student Lost Reward

All eight search students scored lower. The paired decrease was 0.03302 with standard error 0.00303 across the eight fit differences. In a successful episode the total reward is `abs(start) - abs(finish) + 1.2 - 0.04 * steps`. On the shared starts, 0.02497 of the loss came from stopping farther away and 0.00805 from the extra 0.201 steps. The success count alone hid both effects.

The controls below keep the same starts. The middle column uses the 32-visit search with a horizon of one, retaining the action allocator and target policy while preventing deeper returns. Each fitted row averages eight runs. The direct rows use one deterministic policy.

| How the Cart Chooses Actions | One Step | Search to Depth One | Full Search |
|---|---:|---:|---:|
| Teacher recommendation | 1.75106 | 1.75106 | 1.75548 |
| Greedy over fresh one-step targets at lambda zero | 1.77914 | 1.77844 | 1.76895 |
| Network fitted at lambda zero | 1.75604 | 1.75558 | 1.72336 |
| Network fitted at lambda 0.85 | 1.75335 | 1.75354 | 1.72033 |
| Same network at 0.85 with the last decision corrected | 1.75634 | 1.75736 | 1.73164 |

1. Driving directly with full search took 4.625 steps and earned slightly more than the greedy teacher's 4.906 steps. Training asks a different question. For each candidate action the second row simulates one step, then uses [`bootstrap_returns`](../../src/rl/returns/_reanalyze.rs) to score `r + d V(next)`. The model uses rounded observations. Search supplies its policy expectation at each new root. This extra backup already gave full search a deficit of 0.01018.
2. Fitting the recorded action with lambda zero widened the deficit to 0.03268. Limiting search depth nearly eliminated it. Cutting the trace at one step changed little. This locates the reversal in the deeper estimates used for training and the fit to the sampled actions.
3. At the first opportunity to stop, force the action that stops closest to zero. Leave all earlier decisions untouched. The full search student missed that opportunity in 8.75 starts on average and chose a more distant stop in another 19.25. For the one-step student those counts were 28.375 and 10. The correction leaves a gap of 0.02470. Decisions before the final approach matter. Stopping at the first opportunity can also cost reward when one more step would substantially reduce the distance.

#### Fit Relative Scores

Subtract the same [baseline](../design/equivalence.md#change-the-baseline) from every alternative at a given observation with lambda zero. This preserves the ranking of the exact labels. Repeat training with the original recorded actions. The constant is the mean target in that training set. Distance is the absolute current position. Teacher value is the expected value at the current decision. Fitted scores with a baseline are used only to choose an action.

| Subtracted Baseline | One Step | Full Search |
|---|---:|---:|
| None | 1.75604 | 1.72336 |
| Constant | 1.75586 | 1.72566 |
| Distance | 1.75885 | 1.72712 |
| Teacher value | 1.76158 | 1.73496 |

Subtracting the search value improved all eight search fits, with a paired gain of 0.01160 and standard error 0.00159. The remaining gap limits the explanation. This change helps the network fit a useful ranking but cannot account for the complete difference. Using the [shared baseline](../../src/rl/returns/_reanalyze.rs) reproduced all 64 evaluation summaries from computing the current values separately.

A repeat used eight new training seeds and a different set of 128 starts. The full search student scored 1.72346 without a baseline and 1.73409 after subtracting the teacher's value. Seven fits gained reward. The paired change was +0.01064 with standard error 0.00519. One of the 1,024 trials under the shifted policy timed out, while every cart stopped without a baseline. The one-step student went from 1.75818 to 1.74914, a change of −0.00904 with standard error 0.00682. Both students used the same discount, data size, and training procedure as before. Neither baseline is a universal default.

With training seed 1055 and evaluation seed 94213, the only timeout was episode 84, counting from zero. The [recorded states and actions](../../crates/burn/examples/braking/offline.rs) show the cart at position 0.12407 with velocity −0.15051 after five steps. With no thrust the next position would have been 0.01119 and the velocity −0.11289. Both are inside the stopping limits of 0.13 and 0.12 in absolute value. Positive thrust reduced the speed further but put the cart at 0.13119, just beyond the target. The policy then used no thrust for all 18 remaining steps and drifted out to 0.15241. With the same last-decision correction as above, all 128 carts stopped. This diagnostic uses the simulator and leaves the trained policy unchanged.

```sh
for mode in --offline --offline-audit --offline-baseline
do
    cargo run --locked --manifest-path crates/burn/Cargo.toml --example braking -- "$mode" 31 97 148 201 329 433 547 623
done
cargo run --locked --manifest-path crates/burn/Cargo.toml --example braking -- \
    --offline-baseline --eval 94213 411 513 664 790 823 934 1055 1136
```

#### Separate the Selector and Critic

[`--offline-double`](../../crates/burn/examples/braking/offline.rs) uses the same Retrace labels, exploration rate of 0.15 and lambda of 0.85. The learner recomputes targets at the start of each epoch. Copying the online network at every epoch makes the two snapshots identical at each refresh. Change the copy interval to **two epochs** and compare three assignments. With **lagged** both selection and evaluation use the older snapshot. With **double** the current network selects and the older copy evaluates. With **reverse** the older copy selects and the current network evaluates. These use the same [expected policy value](../design/equivalence.md#separate-selection-and-evaluation) with different scores.

Each entry is the mean undiscounted evaluation return over fits, each with 128 starts. The last column gives the paired mean change from lagged to double and its standard error over training seeds. The exchanged evaluation seeds repeat the same fits and count only as a check on the choice of starts.

| Training Seeds | Starts Seed | Every Epoch | Lagged | Double | Reverse | Double − Lagged |
|---|---:|---:|---:|---:|---:|---:|
| First eight | 913 | 1.49168 | 1.64066 | 1.72190 | 1.53155 | +0.08124 ± 0.03589 |
| First eight | 94213 | 1.49730 | 1.66179 | 1.71913 | 1.54852 | +0.05733 ± 0.02461 |
| Next eight | 94213 | 1.52745 | 1.56900 | 1.57251 | 1.54997 | +0.00351 ± 0.02144 |
| Next eight | 913 | 1.52044 | 1.58725 | 1.58575 | 1.55886 | −0.00150 ± 0.02510 |
| 4901 through 4932 | 77331 | 1.58484 | 1.67336 | 1.70974 | 1.59603 | +0.03638 ± 0.01922 |

Double beat lagged in all eight first fits and four of the next eight, with either set of starts. The final 32 new fits favored double in 21 pairs. The average number of successful stops rose from 123.625 to 125.656 out of 128. A large part of the change from the original Retrace result came from slowing the copies alone. The remaining advantage varies across training sets and initial weights. These experiments vary both with the training seed and do not isolate their separate effects.

```sh
for starts in 913 94213
do
    cargo run --locked --manifest-path crates/burn/Cargo.toml --features search --example braking -- \
        --offline-double --eval "$starts" 31 97 148 201 329 433 547 623 411 513 664 790 823 934 1055 1136
done
cargo run --locked --manifest-path crates/burn/Cargo.toml --features search --example braking -- \
    --offline-double --eval 77331 $(seq 4901 4932)
```

The [braking study](budget/braking.md) keeps the 32 double estimators fixed. It compares them as direct controllers, continuations after one step, and predictions at search leaves. An exact solution from the first changed state explains why some additional visits hurt.

### Change Which Rows the Learner Sees

The [braking replay experiment](../../crates/burn/examples/braking/offline/priority.rs) trains Double DQN on 4,096 fixed transitions per seed collected with a uniform policy. Each update draws 64 rows with replacement. Copy the network to the target every 64 updates. Use width 32, discount 0.95, rate 0.003 and greedy evaluation on 128 held-out starts with a 24-step limit. The experiment uses Burn with the `cpu-fast` feature, one worker, and [HW1](../../crates/bench/measurements/hardware.md). Keep the initialization, replay data, initial masses, first batch and evaluation starts common to all methods for one seed.

After an update, set the [visit mass](../design/details/scheduling.md#sample-stored-transitions) of each sampled row to the nearest positive integer to `1024 (0.01 + |error|)^alpha`. The error is the unweighted target minus the online estimate **before** updating. All draws use the old probabilities. With probability `p`, multiply the Huber loss by `(4096 p)^(-beta)` and take the mean over 64 draws. Beta one estimates the uniform loss gradient conditional on the current model and buffer. Adam and the evolving sampling law can still change the fitted parameters.

The table gives mean successful stops out of 128 for training seeds 20500 through 20527 and evaluation seed 41323.

| Alpha | Beta | 128 Updates | 512 | 1,024 |
|---:|---:|---:|---:|---:|
| 0 | 0 | 113.86 | 124.21 | 119.64 |
| 0.5 | 0 | 102.71 | 110.86 | 82.96 |
| 0.5 | 0.5 | 105.21 | 117.36 | 98.79 |
| 0.5 | 1 | 112.68 | 122.79 | 112.64 |
| 1 | 0 | 61.25 | 106.29 | 101.89 |
| 1 | 0.5 | 94.54 | 112.14 | 95.75 |
| 1 | 1 | 114.57 | 122.36 | 118.68 |

At 128 updates uncorrected linear priority lost on all 28 fits. With full correction it won 14, tied two, and lost 12. At 1,024 updates even uniform replay lost some of its earlier gains.

#### Separate the Rate from the Root Rule

Hold the first 256 updates fixed. After that, either lower the learning rate linearly toward 0.0003 over 768 updates, replace the greedy successor with `Rule::EpsilonGreedy(0.1)`, do both, or leave the fit alone. The rule changes the expected backup. Actual evaluation remains greedy. The four variants matched at all three checkpoints up to update 256 on every fit within each sampling method.

On seeds 30500 through 30563 and evaluation seed 75721 the two changes together increased final stops from 109.89 to 125.47 with uniform replay and from 118.73 to 125.44 with fully corrected linear priority. Freeze the schedules. Test again on 128 new seeds, drawing a **different** set of evaluation starts per seed. The figures below use only that second test. All failures at the last checkpoint were timeouts.

| Replay | Change | Stops at 512 | Stops at 1,024 | Final Reward | Final Steps |
|---|---|---:|---:|---:|---:|
| Uniform | None | 123.38 | 115.50 | 1.484 | 7.80 |
| Uniform | Rate | 123.94 | 122.49 | 1.628 | 6.26 |
| Uniform | Rule | 122.71 | 119.92 | 1.573 | 6.84 |
| Uniform | Both | 123.80 | 124.90 | 1.676 | 5.71 |
| Corrected | None | 123.95 | 118.81 | 1.541 | 7.27 |
| Corrected | Rate | 124.91 | 124.26 | 1.653 | 6.08 |
| Corrected | Rule | 124.61 | 124.31 | 1.658 | 6.01 |
| Corrected | Both | 124.34 | 124.73 | 1.675 | 5.69 |

At 1,024 updates the joint change gained 9.40 ± 1.86 stops for uniform draws and 5.91 ± 1.52 for corrected draws. Paired standard errors treat a training seed and its assigned evaluation starts as one observation. Reward improved for 102 and 95 of the respective 128 fits. Either intervention helped by itself. The gain from applying both left little difference between the two samplers here. Use uniform replay as a starting point. These controls isolate effects on the learned policy. They do not identify the cause of every individual timeout.

```sh
export RAYON_NUM_THREADS=1
cargo build --locked --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example braking
brake=${CARGO_TARGET_DIR:-burn/target}/release/examples/braking
"$brake" --priority-curve --eval 41323 $(seq 20500 20527)
"$brake" --priority-schedule --eval 75721 $(seq 30500 30563)
for seed in $(seq 91300 91427)
do
    "$brake" --priority-schedule --eval "$((7758129 + 10007 * (seed - 91300)))" "$seed"
done
```

The [Flex replication on 24 new fits](learning/braking/README.md) crossed the first differing action with each policy's continuation. Between 512 and 1,024 updates, the constant-rate greedy baseline lost 6.46 ± 2.33 stops per 128 starts. Most of its reward loss came from later decisions. Validation recovered much of that loss at the cost of extra simulator steps.

A [three-task follow-up](learning/replay/README.md) separated late training errors from action selection. A depth-one backup recovered all 120 failed braking starts in a new panel. The same intervention destabilized two strong CartPole policies. Independent validation retained both at the cost of additional environment and model steps.

### Choose the Number of Model Steps

The [braking comparison](windows.md) uses one replay window interface to change the successor evaluator, the number of real transitions and the point at which search stops. On 256 new fits, expanding all legal actions once gave the highest average stopping rate among the 256-update methods. Training longer hurt that method.

## Scheduling

The [dispatch example](../../crates/burn/examples/dispatch.rs) draws four positive job lengths. When a job runs, all remaining jobs wait for its duration. The cost sums all four completion times. An adjacent swap that puts the shorter job first lowers that sum by the difference in the two durations, so sorting gives the optimum. Only evaluation uses that reference. The [five-way training comparison](budget/dispatch.md) measures how much tree search helps and when its targets deteriorate.

Each run uses categorical PPO with 64 environments, 80 rollouts of four decisions, and 1,280 optimizer steps. The available job slots shrink after each decision. The gap is the ratio of mean completion cost to mean optimal cost, minus one. All runs use the same 512 new queues.

| Seed | Initial Gap | Final Gap | Initial Optimal Orders | Final Optimal Orders |
|---|---|---|---|---|
| 47 | 20.589% | 0.249% | 12 | 367 |
| 98 | 22.157% | 0.248% | 15 | 360 |
| 171 | 19.490% | 0.310% | 18 | 346 |

## Neural Self-Play

The [board example](../../crates/burn/examples/board.rs) uses 32 games and 12 visits per decision. It fits search distributions and values with 1,398 updates on 7,680 real decisions. Training starts with five marks on the board. Scoring uses all 756 reachable boards with four marks. Neither the games nor their search trees can visit these earlier positions during training.

Exhaustive minimax identifies 640 boards on which the choice matters. The other 116 have the same outcome under every legal move. The score counts boards for which the highest legal prior preserves the best outcome. The evaluated student uses no tree and receives no minimax labels during training.

| Seed | Initial Optimal Choices | Final Optimal Choices |
|---|---|---|
| 17 | 207/640 | 534/640 |
| 61 | 236/640 | 531/640 |
| 105 | 214/640 | 536/640 |

## GPU Check

The same budgets, training seeds, and evaluation sets ran on [HW6](../../crates/bench/measurements/hardware.md) with CUDA 12.8.1. The example tests and the CUDA learner tests exercised inference, gradients, and updates.

| Task | Training Seeds | CPU Results in Seed Order | CUDA Results in Seed Order |
|---|---|---|---|
| Stops out of 128 | 31, 97, 148 | 128, 128, 128 | 128, 128, 128 |
| Arrivals out of 128 | 29, 73, 127 | 128, 128, 128 | 128, 128, 128 |
| Optimal job orders out of 512 | 47, 98, 171 | 367, 360, 346 | 334, 336, 312 |
| Scheduling gap above optimum | 47, 98, 171 | 0.249%, 0.248%, 0.310% | 0.335%, 0.362%, 0.465% |
| Optimal moves out of 640 | 17, 61, 105 | 534, 531, 536 | 528, 521, 538 |

The scheduling scores show why both measures matter. Swapping two jobs of similar duration can lose the exact order while adding very little to the total cost.

The three final GPU braking returns were +1.742, +1.756, and +1.750. With a constant learning rate of 0.004, the third run had 25 timeouts and returned +1.272. Before repeating the test, we compared constant rates of 0.004 and 0.001 with the decreasing schedule on training seeds 42, 117, and 361 and evaluation seed 2119. All 18 CPU and GPU development runs reached 128 stops. The additional runs give no evidence of a general advantage for one schedule. The original three seeds are a regression check after this change.

Use multiple training seeds on the intended device. A speed comparison would need matched batch shapes, compilation warmup, and synchronized timing. See [CUDA setup](../design/learning.md#neural-networks).
