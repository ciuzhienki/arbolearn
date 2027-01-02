# Transfer Skills from Recorded Episodes

When can an option from one task hurt on another? The [Rust study](../../../examples/options/observed.rs) compares two ways to estimate each command's advantage, tests whole-controller selection and calculates the expected loss on every failed selection. It keeps the source option frozen across experiments.

## Run the Study

```sh
cargo build --release --example options
bin=target/release/examples/options
"$bin" --observed
"$bin" --held-out
"$bin" --refits
"$bin" --oracle
"$bin" --confirmation
"$bin" --attribution
"$bin" --estimate-mc
"$bin" --estimate-model
"$bin" --estimate-model --attribution
cargo test --example options
cargo test --release --example options -- no_new_transfer_losses --ignored
```

[Source training](../../../examples/common/transfer.rs) uses 16 trajectories from search on a one-row FrozenLake, with a value-iteration bootstrap. Transfer requires a known mapping between state keys and primitive labels. A target lake adds a second safe row and can have a hole in the top row at column 2, 5 or 9, counting from zero. The other target is CliffWalking. Its adapter maps the safe row above the cliff onto the source corridor and reverses the action IDs.

Each layout has deterministic and stochastic variants. A stochastic lake follows the chosen direction with probability 0.9. On the slippery cliff the chosen direction and its two perpendicular directions are equally likely. A fall costs 100 and resets the position within the same episode. All variants use a limit of 64 primitive transitions and a discount of 0.97. An enabled skill takes precedence wherever it can start. Otherwise the controller picks a uniform primitive.

## Fit and Select on Separate Episodes

1. **Collect.** Run 4,096 uniform episodes starting at seed `s`. Each episode provides one sampled return per visited key, from its first visit. Use [trajectory backups](../../../src/rl/returns.rs) with a trace coefficient of one and zero value at the horizon. Keep the first action and its return together. Repeated visits in this episode cannot supply extra independent evidence.
2. **Refine.** Compare the estimated command value with the uniform average across legal actions. [Skills::refined](../../../src/rl/options/_skills.rs) keeps a command only for a positive difference. Missing evidence for any legal alternative disables that key. Losing a command prevents starting there and also stops a running option before it executes that command.
3. **Select.** Run 256 paired validation episodes starting at `s + 10000`. Compare complete controllers with the uniform baseline by discounted return. [One decision root](../../../examples/options/observed/selection.rs) selects the largest average gain. Ties favor the baseline, then the source skill, then the refined controller. A poor local estimate can drop a useful part of a sequence. Keeping the unmodified source in this comparison protects that possibility.
4. **Score.** For sampled results, compare frozen policies over 1,024 new paired starts at `s + 20000`. Each pair shares a dynamics stream and a separate fallback draw indexed by primitive time. The output includes raw score, discounted gain over uniform play, paired standard error, wins, losses, steps, and decisions. The standard error describes variation across starts for a fixed controller. It excludes variation from fitting.

The target exposes reset and step during fitting. There are no counterfactual resets to a chosen intermediate state. The benchmark clones an environment only to begin a new episode. The collection size, horizon, validation effort and scoring effort are experiment resources. The study fixes these across tasks.

The [development run](../../../crates/bench/measurements/index.md#general-skill-transfer) uses `s = 1100000` and six targets. The [held-out run](../../../crates/bench/measurements/index.md#general-skill-transfer) uses `s = 1200000` and adds both variants of the near and far obstacles. The next [eight fits](../../../crates/bench/measurements/index.md#general-skill-transfer) start at 1300000 through 2000000 in steps of 100000. Tasks reuse the same blocks of seeds. The counts below describe tested conditions, with ten related tasks per block. They cannot be treated as independent draws from a population of tasks.

Each sampled comparison has five rows. `source` and `observed` are the original and locally refined skills. `validated` and `both` apply the positive validation gate to each of these in isolation. Read `selected_policy` to identify the winner of the three-way root and read its score from the corresponding `uniform`, `source` or `observed` row.

## Distinguish Sampling Noise from Loss

[Exact scoring](../../../examples/options/observed/oracle.rs) constructs the true target model only after selecting the controller. The joint state contains the underlying task state and one bit indicating whether a skill is running. A skill can continue at a key where it cannot start. Conversely, drawing the same primitive from the uniform fallback must leave the skill idle. The bit suffices here because there is one deterministic table skill whose invocation limit equals the episode horizon. Other controllers may need additional internal state.

The [finite solver](../../../src/rl/mdp/_policy.rs) evaluates the resulting mixture for 64 primitive steps, integrating all stochastic outcomes. The [exact archive](../../../crates/bench/measurements/index.md#general-skill-transfer) covers the same 96 training and validation cases. The three-way rule improved expected return on five of six development targets and nine of ten held-out targets. The remainder tied the fallback.

| Method on the Next 80 Fits | Expected Losses | Ties | Gains |
|---|---:|---:|---:|
| Direct transfer | 40 | 0 | 40 |
| Local first-visit calibration | 8 | 0 | 72 |
| Whole-controller mean | 3 | 5 | 72 |
| Mean minus one paired standard error | 1 | 7 | 72 |

Direct transfer had 39 sampled losses and 40 expected losses. Each of the three whole-controller losses was smaller than one standard error on the test starts, yet all three were real. On the slippery cliff their expected differences were −0.228, −0.684 and −1.754. The validation estimates had the opposite signs at +1.203, +0.461 and +2.816. Subtracting one validation standard error still admitted the last case.

## Confirm on Fresh Data

The [next eight seed blocks](../../../crates/bench/measurements/index.md#general-skill-transfer) use 2100000 through 2800000. Three rules share the same validation budget and candidates. The first ranks by mean. The second subtracts one paired standard error from each candidate's mean. The third uses the first 128 validation pairs to nominate a winner and the last 128 to confirm positive gain. A veto returns control to the fallback. The second half cannot nominate a different skill.

| Method on 80 Fresh Fits | Expected Losses | Ties | Gains |
|---|---:|---:|---:|
| Whole-controller mean | 2 | 6 | 72 |
| Mean minus one standard error | 0 | 9 | 71 |
| Independent confirmation | 0 | 9 | 71 |

Both checks avoided expected losses of 5.554 and 1.031 on the slippery cliff. Both passed up an expected gain of 0.0191 on the deterministic far obstacle. These safeguards can reject useful skills, and neither guarantees improvement.

## Trace a Loss to Its Commands

For a remaining horizon of $h$ primitive steps let $U_h$ be the value of uniform play. For each key and command compute $Q_h^{U}(s,a) - U_h(s)$, using $U_{h-1}$ after one transition. Propagate the selected controller's discounted probability of reaching each joint state from the true start. Multiplying this mass by the advantage gives that command's contribution. Uniform actions have zero mean advantage but still change future visits. Summing over keys and times cancels the intermediate baseline values and recovers the exact gain. The diagnostic checks this identity within $10^{-10}(1 + |\Delta|)$.

The [five losses](../../../crates/bench/measurements/index.md#general-skill-transfer) contain 18 executed key and seed combinations. Sixteen had negative true advantages at **every** remaining horizon from one to 64 despite positive first-visit estimates. Along the safe row above a cliff, choosing right has a one-third chance of stepping down. Uniform play has a one-quarter chance. Column 9 and the last command at column 10 can still benefit from moving toward the goal when enough time remains.

At seed 2600000, column 2 had 779 samples for the command and at least 747 per legal alternative. Its estimated advantage was +0.341. Even its best true advantage was −6.249. Columns 2 and 3 contributed −5.343 of the total −5.554. Coverage alone failed to protect the controller from noisy returns. These losses persist across all remaining horizons for the two commands, ruling out the time limit as the sole cause.

## Estimate Transitions from the Same Data

The [model estimator](../../../examples/options/observed/estimate.rs) feeds the original primitive rows into [Empirical](../../../src/rl/mdp/_empirical.rs). A complete snapshot supplies a uniform continuation over 63 more steps. One batch of `ActionEvaluator` queries scores all distinct legal key and command pairs. Unlike the sampled returns, these estimates use a full 64-step horizon at every key. If any known legal pair lacks data, the entire fit falls back to the original first-visit procedure. The caller provides finite state and action bounds. An observation that omits relevant history may violate the model's Markov assumption.

Eight new blocks from 2900000 through 3600000 compare [first visits](../../../crates/bench/measurements/index.md#general-skill-transfer) and [learned dynamics](../../../crates/bench/measurements/index.md#general-skill-transfer). The methods replayed the same 16,562,436 primitive transitions and the same validation starts. Every known legal action had support. The table shows the refined skill's mean expected **gain over uniform play** before whole-controller selection. Each cell averages eight fits. The task score scales differ.

| Target | First Visits | Learned Dynamics |
|---|---:|---:|
| Dry open | 0.69740 | 0.71955 |
| Dry near | 0.05617 | 0.06334 |
| Dry middle | 0.04251 | 0.04129 |
| Dry far | 0.02272 | 0.02450 |
| Dry cliff | 95.799 | 172.546 |
| Slippery open | 0.63793 | 0.64736 |
| Slippery near | 0.04766 | 0.05785 |
| Slippery middle | 0.03539 | 0.03944 |
| Slippery far | 0.02018 | 0.02389 |
| Slippery cliff | −6.6338 | −0.05650 |

The learned model improved average local performance on nine targets. Yet a smaller expected loss could be harder to detect. After selection by mean, the first-visit method had 72 gains and eight ties. Learned dynamics had 72 gains, four ties and four losses on the slippery cliff. Subtracting one standard error admitted a loss of 0.0194 at seed 3600000. Independent confirmation admitted a different loss of 0.0941 at seed 3400000.

The [nine executed commands in those four cases](../../../crates/bench/measurements/index.md#general-skill-transfer) show two sources of error. Six commands had negative true advantages at every horizon, despite positive model estimates. At seed 3100000, 127 visits to column 6 yielded an estimate of +3.661 against a true 64-step advantage of −3.121. In contrast, column 9 had a positive 64-step advantage of +1.952 in two cases. Its actual contributions were negative because the controller often arrived late. A more accurate full-horizon estimate alone cannot fix that timing error. The study leaves these methods optional.

## Replay a Reversal with Frozen Commands

Run `cargo test --release --example options -- frozen_transfer`. The [tests](../../../examples/options/observed/replay.rs) train the source once per test, retain the listed rightward commands with `Skills::refined`, and replay validation and exact evaluation. Fixing the command set isolates the selection error from the estimator that proposed it.

The cases came from an experiment with two models trained on consecutive halves of the same 4,096 episodes. Each model weighted the command's advantage at the remaining horizon by the discount accumulated before the first visit to that key. Both estimates had to be positive. If a model lacked a legal transition, its half used first-visit returns. Across ten tasks per block, selection by paired mean produced 72 gains in each panel. Losses fell from four to one on blocks 2900000 through 3600000 and rose from three to four on fresh blocks 3700000 through 4400000, compared with a single full-horizon model. Blocks are 100000 seeds apart.

All five losses and one missed gain occurred on the slippery cliff. For each collection seed $s$, the two columns of paired means use 128 episodes each, starting at $s+10000$ and $s+10128$. The exact column compares the same frozen skill with uniform play over 64 steps.

| Seed | Keys | First Half | Second Half | Paired Mean | Standard Error | Exact Gain |
|---:|---|---:|---:|---:|---:|---:|
| 3600000 | 8, 9, 10 | 0.000000 | 1.628071 | 0.814036 | 0.416629 | −0.019347 |
| 3700000 | 7, 10 | −0.117023 | 1.216223 | 0.549600 | 0.649578 | −0.071798 |
| 3800000 | 9 | 0.113513 | 0.030551 | 0.072032 | 0.058718 | −0.005171 |
| 4000000 | 9 | 0.000000 | 0.030104 | 0.015052 | 0.349361 | −0.005171 |
| 4100000 | 9, 10 | −0.127993 | −0.248863 | −0.188428 | 0.139701 | 0.004775 |
| 4300000 | 9 | 0.937193 | 0.000000 | 0.468596 | 0.338343 | −0.005171 |

At seeds 3800000 and 4100000 both halves agree on the wrong sign. A sample mean more than one standard error from zero can still miss a small effect. For key 9 alone, the exact contribution is $\sum_h w_h (Q_h^U(9,2)-U_h(9))$, where $w_h$ is the discounted probability of executing that command with $h$ steps left. Those visits include repeats under the deployed skill. The positive advantage with 64 steps left misses the losses on later arrivals.

The dry cliff separates three events. Starting at key 9, both controllers report `Stop::Finished`. Keeping only command 9 hands back control at key 10. Keeping commands 9 and 10 reaches the learned goal at key 11. Both successors still have actions. Taking the remaining primitives to the cliff exit must give the same return $-1-\gamma-\gamma^2$ from key 9. Check arrival at the learned goal against the observed successor and use the environment boundary for bootstrapping.

## Check One Proposal with Another Model

On blocks 29 to 52 we removed commands with negative contributions under the fitted model, counting repeat visits. We kept a change only when the model predicted higher whole-skill gain. Three of 240 proposals changed. Their exact gains improved but stayed negative. At seed 4300000 removing key 4 left key 9. The true gain rose from −0.614224 to −0.005171 and validation accepted a previously rejected loss.

A separate experiment split the same 4,096 episodes into consecutive halves. Each half fit a model and proposed a skill using the 64-step estimator. Each model then scored the **other half's proposal** against uniform play. If either gain was zero or negative, a selected pooled proposal reverted to uniform play. A missing legal transition or different observed action support left the decision unchanged. The source and validation starts stayed fixed.

Multiply block indices by 100000 for training seeds. We fixed the rule after blocks 29 to 52 and tested blocks 53 to 60. Across the four consecutive 80-case panels, losses fell from 4 to 2, 3 to 1, 3 to 2, and 3 to 0. Each panel retained 72 gains. Only the slippery cliff changed decisions. There the original rule accepted no beneficial proposal.

Blocks 61 to 68 repeated the five stochastic targets. We also placed the skill on each row of both standard lakes, both rows of each corridor at the standard one-third action probability, and the two higher cliff rows. Only the chosen row shared column keys with the skill. These 216 cases share seeds and some trajectories.

The veto prevented three of four losses but rejected three of 38 useful proposals with sufficient coverage. All 64 eight-column cases lacked coverage. The [56 cliff records](../../../crates/bench/measurements/index.md#general-skill-transfer) include every selected loss and changed choice. Run `cargo test --release --example options -- frozen_transfer` to replay the exact gains.

- On the top row at seed 6300000 both models got the signs right for the two half-sample proposals. The veto rejected a third skill, the pooled keys 8 through 10 with gain +0.003590.
- At seed 6600000 the first half and pooled log both proposed keys 9 and 10 on that row. The other model estimated −0.024949 against a true gain of +0.014328.
- On the middle row at seed 6800000 both models approved a transfer with gain −0.182447.

Checking a different proposal can reject useful skills even with perfect scoring. The last two errors persist for a fixed proposal. The veto remains experimental.

A [follow-up on validation noise](../../performance/generalization/noise-study/README.md) kept the same proposal throughout each comparison. Centering the random fallback removed almost all estimation error on deterministic tasks. On the fresh stochastic tasks the median paired standard error fell by 4.6%, yet eight losses persisted across all three estimates.

## Measure the Cost

Run each method in a fresh process. Use the same release build and pin both to the same CPU. Alternate their order over eight rounds. The timed section covers reset, uniform interaction, return processing, and fitting for each case. The model also keeps the first-visit fallback. The timer excludes source discovery, validation, and scoring. Peak resident memory covers the full process, including startup and source discovery.

```sh
/usr/bin/time -f '%M' "$bin" --estimate-mc --timing > first-visits.csv
/usr/bin/time -f '%M' "$bin" --estimate-model --timing > model.csv
```

[One AArch64 run](../../../crates/bench/measurements/index.md#general-skill-transfer) reports the 40th and 76th ordered durations among 80 fits per round in milliseconds. Throughput divides the number of primitive steps by total timed duration, in millions of steps per second. Each cell below is the median of eight round statistics.

| Method | P50 | P95 | Throughput | Peak RSS (KiB) |
|---|---:|---:|---:|---:|
| First visits | 67.62 | 79.20 | 3.52 | 4,496 |
| Learned dynamics with fallback | 95.84 | 139.94 | 2.38 | 4,660 |

The median paired ratio of total fitting times was 1.55. Peak RSS ranges overlapped at 3,724 to 5,672 and 3,840 to 5,560 KiB. The run does not resolve a small difference in memory use.

The [regression test](../../../examples/options/observed/replay.rs) refits all nine failed cases. A remaining loss may not grow. The optional full test repeats 336 combinations across the four archives, rejects new losses and checks that the number of gains stays at least as high. A controller that always abstains would fail that check.
