# When a Depth-One Backup Helps or Hurts

A full depth-one backup recovered all 120 missed stops on Braking and improved scheduling reward in 15 of 16 fits. On CartPole the same rule lost all 141 episodes that had survived to 500 steps. Two strong fits account for those losses. Selecting between the two controllers on fresh validation starts retained every one of those episodes at a substantial cost in simulator experience.

## Two Independent Experiments

The [training study](training.md) first found a disagreement between network scores and a one-step backup on 53 missed stops. Holding or averaging weights helped Braking and hurt other tasks. We then froze the [depth-one protocol](depth.md) and used 16 **new** training seeds. Groups C and D each had eight seeds. Each fit used 4,096 uniform transitions, a width-32 Double DQN, 1,024 updates of 64 draws each, and 128 held-out starts. The pilot was separate.

**Direct** takes the greedy network action. **Full** expands each legal action once with the existing simulator, then ranks rewards plus discounted greedy values at live children. The backup uses the same frozen network. The model receives the original f32 observations. **Once** executes the first changed recommendation and follows Direct thereafter. For the matched control, Direct also computes every backup until its first disagreement and ignores the recommendation. We verified equal simulation and live leaf counts for each matched pair. Later policy choices can change how long an episode lasts.

| Task | Direct Reward | Once − Direct | Full − Direct | Full Wins / Ties / Losses |
|---|---:|---:|---:|---:|
| Braking | 1.594 | +0.132 ± 0.049 | +0.158 ± 0.055 | 14 / 0 / 2 |
| CartPole | 72.86 | -2.14 ± 2.94 | -20.58 ± 26.94 | 6 / 7 / 3 |
| Dispatch | -4.963 | +0.197 ± 0.042 | +0.238 ± 0.056 | 15 / 0 / 1 |

Each estimate uses the mean difference in undiscounted episode reward ± one standard error across paired fits. Wins and losses count fits by reward. The individual starts below share fitted models. Full changed CartPole reward by +22.26 ± 9.89 in C and -63.42 ± 49.89 in D. The two panels differ markedly in their direct policies. The pooled mean hides both large gains and severe losses.

| Task | Direct Successes / 128 | Once | Full | Once Lost / Recovered | Full Lost / Recovered |
|---|---:|---:|---:|---:|---:|
| Braking | 120.50 | 126.81 | 128.00 | 12 / 113 | 0 / 120 |
| CartPole | 8.81 | 8.00 | 0 | 39 / 26 | 141 / 0 |
| Dispatch | 25.50 | 40.75 | 46.19 | 238 / 482 | 238 / 569 |

Success means stopping on time, balancing to the cap, or attaining the optimal completion cost. Lost and recovered counts cover all 2,048 starts per task. In 87 of the 120 failed direct Braking episodes the backup proposed a terminal action in place of a live one somewhere along the path. Once recovered 83 of those 87, plus 30 of the other 33. A terminal recommendation alone cannot explain the gain.

## Why Two CartPole Policies Collapsed

The two fits with successful Direct episodes provide a failure analysis selected after seeing the results. In all 256 starts the first disagreement occurred by the third decision. Both pushes kept the episode alive and paid one. The [CartPole integrator](../../../../crates/envs/src/classic.rs) advances position and tilt using the current velocities. The push changes the next velocities. The backup therefore ranks these two live actions entirely by the difference in their predicted child values.

| Fit Seed | First Push Advantage Predicted by Backup | Actual Discounted Gain of Once | Direct Steps | First Change | Further Changes | Full Steps |
|---|---:|---:|---:|---:|---:|---:|
| 9452831 | +0.02025 | -0.00564 | 369.87 | -46.06 | -216.27 | 107.54 |
| 9453170 | +0.05253 | -0.00840 | 382.11 | +1.48 | -306.04 | 77.55 |

The first two columns compare the recommended action with the network action at the same state. A remaining lifetime of n steps earns `(1 − 0.95^n) / 0.05` in discounted reward. Both long-lived controllers approach 20, so small leaf errors can reverse a ranking. At these early decisions even the largest omitted tail after a 500-step truncation is below 1.7 × 10⁻¹⁰. The observed reversal persists under the training discount. This audit compares the learned leaf values with following Direct. It cannot separate all sources of error in those predictions.

The final columns count real steps. First change equals Once minus Direct. Further changes equal Full minus Once. Full replaced the network action on average 44.72 and 28.99 times per episode, respectively. In each fit all 128 Full episodes ended through excessive tilt. No cart left the track. The first substitution alone accounts for little of the damage.

### Delay the Handoff by One More Decision

We replayed every disagreement on all 256 starts of those two fits. At disagreement j, follow Full up to that state, hand control back to Direct and record the total lifetime H(j), keeping the original deadline. The difference H(j + 1) − H(j) measures the effect of accepting one more recommendation. The controllers agree between consecutive disagreements. At the end use the lifetime under Full. Summing these differences reproduces the full loss on every start.

For each of the 141 lost survivals we located the **last** handoff where Direct could still finish the episode. On 30 of these paths an earlier handoff had already failed and a later one succeeded again. The first failed handoff would therefore give a misleading boundary. Delaying control by one more disagreement after this last success had the following effects.

| Fit Seed | Lost Survivals | Boundary at First Disagreement | Median Decision Index | Predicted Gain | Real Discounted Gain | Steps Lost | Greater Tilt Two Steps Later |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9452831 | 62 | 14 | 15 | +0.02188 | -0.01027 | 301.23 | 53 / 62 |
| 9453170 | 79 | 12 | 4 | +0.03471 | -0.03674 | 351.34 | 79 / 79 |

These means condition on lost survivals. At all 141 boundaries the proposed action strictly outranked the direct action by the backup, with the opposite network ranking. The first push sets the next angular velocity. This fixes the tilt two steps ahead independently of the next push. The proposed action increased that absolute tilt in 132 cases. Nine exceptions still lost the episode, so an immediate tilt check alone would miss some failures. These comparisons identify where changing the action broke the direct controller's recovery. An alternative later policy could still rescue some paths.

This follow-up used 9,435 handoffs, 23,691 replayed environment steps, 1,223,939 simulated transitions and 1,246,042 inference rows. The simulator count includes 1,128,611 direct continuation steps. The [raw handoffs](../../../../crates/bench/measurements/index.md#learning-replay) and [terminal counts](../../../../crates/bench/measurements/index.md#learning-replay) support the analysis. Both were recorded after the main evaluations.

## Choose on Independent Starts

We applied [`select_by_return`](../../../../src/rl/_evaluation/_selection.rs) to Direct and Full on 32 paired validation starts per fit. A tie retains Direct. Validation was complete before testing, with no new training. The table reports reward change against Direct, the number of fits taking Full, and mean validation work per fit. Neural rows include the Direct root and the live children used by Full.

| Task | C | D | Pooled ± SE | Picked Full / 16 | Environment Steps | Model Steps | Neural Rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| Braking | +0.190 | +0.129 | +0.1593 ± 0.0545 | 14 | 388 | 489 | 678 |
| CartPole | +22.26 | +14.43 | +18.34 ± 6.75 | 6 | 3,990 | 3,243 | 5,548 |
| Dispatch | +0.226 | +0.250 | +0.238 ± 0.056 | 16 | 256 | 320 | 416 |

CartPole validation gave 383.38 versus 111.88 steps for seed 9452831 and 386.81 versus 79.28 for seed 9453170. It retained Direct on both. Mean CartPole test reward reached 91.20. Validation cost nearly another training dataset on that task. Dispatch seed 9453057 is a counterexample. Validation preferred Full, while its test reward dropped from -4.763 to -4.767. This is an optional empirical comparison, with no guarantee of improvement.

## Charge the Computation

Each cell gives mean model transitions and neural rows per 128 test episodes. The first two columns report matched work through the first disagreement. They count live child inference only. The remaining columns describe deployment, including all required neural decisions. Full can skip scoring the current root using the interior scope of [Scored](../../../../src/rl/planning/_scored.rs).

| Task | Matched Transitions | Matched Leaves | Direct | Once | Full | Selected |
|---|---:|---:|---:|---:|---:|---:|
| Braking | 1,707 | 1,612 | 0 / 879 | 1,707 / 2,297 | 1,933 / 1,786 | 1,691 / 1,641 |
| CartPole | 1,403 | 1,291 | 0 / 9,326 | 1,403 / 10,344 | 13,383 / 13,127 | 8,436 / 15,796 |
| Dispatch | 805 | 783 | 0 / 512 | 805 / 1,295 | 1,280 / 1,152 | 1,280 / 1,152 |

The control can omit all model work at deployment. Once still needs both candidate scores before the disagreement. Full can therefore use fewer neural rows than Once even while making more transitions. Aggregate costs change with the policy's state distribution, including early failure. These are logical row counts on deterministic simulators. They provide no wall-clock comparison or evidence about learned or stochastic models.

C and D used 196,608 real collection steps, 49,152 updates, 3,145,728 draws, 74,149 validation steps, 64,838 validation transitions and 106,273 validation inference rows. All four measured test arms, including a shadow of Direct that records every disagreement, used 632,501 real steps, 751,920 model transitions, 632,501 root rows and 726,712 live leaf rows. A width-one audit added 3,469 real steps, 8,688 transitions, 3,469 root rows and 7,992 leaf rows. These counts cover one completed run of the panels. They exclude pilots, interrupted runs, diagnostic follow-ups and replication.

A [follow-up on validation bounds](screen/README.md) checks when a prefix proves the full-panel winner. It also identifies three trajectories where changing inference width changed the chosen action.

See [reproduction and data layout](../../../../crates/bench/compare/learning/replay/README.md) for the exact checks, simulator accounting, adverse-start exports and the numerical audit.
