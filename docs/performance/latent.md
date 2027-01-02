# Search with a Learned State

The [Rust and Burn example](../design/latent.md) trains an encoder from observed histories and a predictor from actions. A frozen model can act directly, score each action once, or run MCTS. These experiments test memory, the effect of increasing the search budget, and the cost of running identical predictions in Rust and JAX. A high score on one test need not transfer to the others. [Two-player replay and additional HW5 comparisons](turns.md) cover value targets on forced moves and precision at legality thresholds.

## Compare Tree Precision with the Same Model

The [tree precision](../design/accelerator.md#choose-recurrent-tree-precision) control changes visit arithmetic and storage while keeping the same prediction function and state precision. These calls compare single-precision trees against both a double-precision reference and a JAX tree with single-precision values. They report changed decisions, changed visit vectors, maximum absolute errors, and times to read all six output columns on the host.

```sh
python3 crates/device/bench/affine.py --batch 128 --budget 32 128 --repeat 23 --spread --compare-precision
python3 crates/device/bench/latent.py --batch 256 --widths 8 32 64 128 --budget 32 --workers 4 --repeat 21 --spread --compare-precision
```

On the Arm host with four workers and JAX 0.12.2, no precision variant changed an action or a visit vector across those six cases. At 128 visits on the affine model the maximum policy errors against double precision were 0.00000294 for Rust, 0.000000974 with compensated backups, and 0.00000199 for JAX. The median times were 6.08, 6.44, and 15.77 ms respectively. The specialized JAX formula took 15.65 ms. At hidden width 128 the medians were 7.80, 7.77, and 29.94 ms with p95s of 7.92, 7.89, and 30.88 ms. These models exercise both dynamics paths. Near a [tie](planners.md#precision-and-ties), tiny errors can still change later visits.

### Measure Both Tree Precisions on HW5

Use JAX 0.12.2 and CUDA 13. These are warm median / p95 milliseconds from 19 samples, so the p95 here is the maximum. Include the transfers for all six outputs. Keep the model in double precision. The two affine runs have 512 roots. The latent runs have 1,024 roots and 32 visits. None of the paired runs changed an action or visit vector. That includes the optional compensated backups.

```sh
python3 crates/device/bench/affine.py --cuda 0 --batch 512 --budget 32 128 --repeat 19 --spread --compare-precision
python3 crates/device/bench/latent.py --cuda 0 --batch 1024 --widths 8 32 64 128 256 512 \
    --budget 32 --repeat 19 --spread --compare-precision
```

| Model | Rust `f64` | JAX `f64` | Rust `f32` | JAX `f32` |
| --- | ---: | ---: | ---: | ---: |
| Affine, 32 visits | 2.38 / 3.42 | 25.69 / 35.44 | 1.58 / 2.15 | 20.77 / 27.96 |
| Affine, 128 visits | 10.95 / 11.20 | 172.39 / 242.02 | 4.92 / 6.46 | 143.09 / 150.58 |
| Width 8 | 3.63 / 8.74 | 14.65 / 30.40 | 2.92 / 5.13 | 13.02 / 22.00 |
| Width 32 | 5.48 / 13.26 | 15.95 / 32.58 | 5.30 / 11.58 | 13.63 / 25.20 |
| Width 64 | 9.82 / 24.83 | 19.81 / 41.43 | 11.35 / 26.80 | 17.48 / 34.22 |
| Width 128 | 14.23 / 37.29 | 28.01 / 57.99 | 7.47 / 15.25 | 25.94 / 46.90 |
| Width 256 | 22.59 / 34.50 | 55.08 / 61.75 | 15.49 / 17.69 | 51.35 / 57.97 |
| Width 512 | 64.75 / 69.38 | 130.30 / 145.66 | 50.64 / 52.08 | 122.16 / 129.00 |

The table uses the original automatic schedule. Width 64 exposes a reversal between Rust precisions. With `--compare-kernels --compare-precision --repeat 63` and 1,024 roots, a thread per tree took 9.84 ms at the median in double precision and 11.34 ms in single. A warp per tree took 11.74 and 5.71 ms respectively. The compensated single-precision medians were 11.42 and 6.17 ms. These results depend on the number of concurrent trees.

[Automatic dispatch](../../crates/device/src/cuda/latent.rs) now accounts for tree precision. The weights and hidden states still use the same representation. In a separate run with 512 roots, 32 visits and width 64, one thread per single-precision tree took 10.49 ms and a warp took 3.26. With 2,048 roots the medians were 13.78 and 10.04. With 4,096 roots and 16 visits they reversed to 9.16 and 10.29. Use `--compare-kernels` to check the crossover on a different GPU.

The following [HW5](../../crates/bench/measurements/hardware.md) measurements with JAX 0.12.2 include host results and use 39 warm calls after the change. Columns show median / P95 milliseconds. Search has no additional depth cap. Repeat with `--cuda 0 --spread --repeat 39 --compare-precision` and set `--batch`, `--budget` and `--widths` from the table.

| Roots × Visits | Width | Rust `f64` | JAX `f64` | Rust `f32` | JAX `f32` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 × 32 | 64 | 6.19 / 9.13 | 15.91 / 32.04 | 3.16 / 4.65 | 14.31 / 19.02 |
| 1,024 × 32 | 64 | 10.23 / 14.12 | 22.41 / 42.11 | 6.35 / 8.51 | 20.06 / 25.27 |
| 2,048 × 32 | 64 | 13.46 / 15.62 | 26.74 / 40.53 | 10.29 / 16.55 | 23.91 / 35.28 |
| 4,096 × 16 | 64 | 10.72 / 14.08 | 20.45 / 33.63 | 11.03 / 14.04 | 18.65 / 25.68 |
| 8,192 × 8 | 96 | 14.39 / 17.22 | 20.38 / 27.49 | 16.29 / 18.27 | 18.92 / 25.81 |

All 12 settings matched in actions and visits. The additional widths were 32 at 512 roots, 48 and 96 at 1,024, 96 at 2,048, 96 and 160 at 4,096, and 128 at 8,192. Both Rust trees beat their same-precision JAX counterparts on both warm time measures in all 12. Double precision can still win within Rust on larger batches. Compilation and model preparation are separate costs.

### Give Each Root Its Own Budget

The [layout](../../crates/device/src/plan/blocks.rs) shares a prefix of slots across roots. Each longer tree then has its own range. Caching projections only in the shared prefix can prevent reuse for the entire batch when just one root has no visits. The new layout also reserves cache entries for individual trees up to the same per-tree limit.

Use 256 Arm roots with a maximum budget of 64. Repeat one of three patterns. The first has a zero followed by seven 64s. The second is `3 5 20 43 4 33 6 9`. The control gives every tree 32 visits. Alternate the original and current builds with identical inputs for 41 measured calls. All six outputs match exactly for widths 32, 128, and 256 with one or four workers. Both summaries improved in the twelve mixed cases. The table shows median / p95 in milliseconds with four workers. Uniform calls were close at the median and varied in the tail.

| Width | Pattern | Shared Prefix Only | Also Cache Later Nodes |
| ---: | --- | ---: | ---: |
| 128 | First | 26.02 / 26.65 | 18.60 / 19.52 |
| 128 | Second | 5.56 / 6.12 | 4.12 / 4.17 |
| 128 | Uniform | 7.78 / 7.94 | 7.78 / 8.59 |
| 256 | First | 83.00 / 83.94 | 58.38 / 60.08 |
| 256 | Second | 17.98 / 18.32 | 11.71 / 12.08 |
| 256 | Uniform | 23.07 / 23.64 | 23.10 / 23.55 |

Repeat the mixed comparisons on HW5 against JAX 0.12.2. JAX retains the rectangular visit loop with a mask. The first run has 57,344 visits. At width 256 the double-precision median / p95 were 64.13 / 68.22 ms for Rust and 121.64 / 123.03 for JAX. The second has 7,872 visits. At width 128 the corresponding times were 4.94 / 13.79 and 32.48 / 70.97. At single precision the latter pair became 3.52 / 8.40 and 29.77 / 64.22. These include the same readout as above.

```sh
python3 crates/device/bench/latent.py --cuda 0 --batch 1024 --budget 64 \
    --row-budgets 0 64 64 64 64 64 64 64 --widths 32 128 256 --compare-cache 0 1 8 32 --spread --repeat 19
python3 crates/device/bench/latent.py --cuda 0 --batch 512 --budget 43 \
    --row-budgets 3 5 20 43 4 33 6 9 --widths 8 33 128 --spread --compare-precision --repeat 19
```

## Remember a Cue

The [first task](../../crates/burn/examples/latent.rs) shows a direction once, waits for a number of blank screens and asks the agent to choose left or right. Only one choice pays one. Before the choice the only legal action is to wait. A wrong answer identifies the correct direction. We use this task rule to supply a policy label and a value of one. We retain the actual action and reward for dynamics training.

Record 32 random episodes at each of one, two and three blanks, for a total of 384 transitions. Train with 16 hidden coordinates and 128 Adam updates of 48 windows, with up to three target decisions per window. A table with five real frames can still see the cue at the familiar delays. At seven or more blanks its choice contains no information about the cue.

The learned memory can also fail. A regular extension inserts four copies of each observed blank-to-blank wait. The three training delays become 1, 6, and 11. A varied extension cycles through 0, 8, 3, 5, 2, 6, 1, 7, and 4 copies. Each extension adds 384 simulated waits, uses the same 384 original starting decisions and allows enough history for the longest example. This augmentation depends on the task admitting arbitrary waits.

The table reports the fraction of correct choices over all 64 delays from 1 through 64, both directions, and ten fits. Each entry covers 1,280 choices. One step takes the highest predicted reward plus discounted continuation. The sweep reuses the seeds of the earlier held-out experiment to investigate the observed errors.

| Encoder | Extra Waits | Direct Policy | One Step |
|---|---|---:|---:|
| Plain | None | 73.83% | 73.75% |
| Gated | None | 77.73% | 76.33% |
| Plain | Regular | 55.00% | 52.89% |
| Gated | Regular | 99.53% | 100.00% |
| Plain | Varied | 90.39% | 90.16% |
| Gated | Varied | 99.77% | 100.00% |

For the plain encoder with regular waits, **every one-step answer was correct at delays congruent to 1 modulo 5**, including 31. At residues 0, 2, 3 and 4 the accuracies were 27.50%, 50.38%, 45.38% and 39.23%. A check at 31 blanks alone would miss this periodic error. Varying the waits helped the plain encoder. The gate also changed which histories remained distinguishable. There is only one consequential choice, so this task gives no evidence for a benefit from deeper planning.

## Control without Velocity Labels

The [second task](../../crates/burn/examples/latent_cart.rs) records 8,192 random CartPole interactions per fit. Only cart position and pole angle are visible. The teacher uses the [two-frame estimator with the previous push](budget.md#hidden-velocities), translated trajectories, a mean leaf, and eight visits. It spends 62,477 to 62,698 simulated predictions per fit labeling the logged observations. The student receives the search policy and value, the executed action, and the real outcome.

- The encoder sees position, five times the angle, and either two zeros or the change of both coordinates per second. At reset the changes are zero. Both variants also have memory, the preceding action, and the preceding reward.
- Use a gated width of 24, a learning rate of 0.007 and 384 Adam updates of 64 windows. Encode up to eight preceding steps. Train at simulated depths zero through three on the recorded actions. Live inference carries state throughout the episode.
- Multiply rewards and teacher values by 0.04. With shared units both regression heads fit these labels directly. With separate units divide the reward label by 0.04 in the loss and undo the conversion in the exported head. The value unit stays one. Planning uses the same units in both cases and a discount of 0.99.
- Use seeds 5000 through 5007 and the same 32 test starts from seed 62131 per fit. Report mean real steps up to 500. The last two columns let the tree expand without a depth cap.

| Input | Units | Direct | One Step | 8 Visits | 32 Visits |
|---|---|---:|---:|---:|---:|
| Position and angle | Shared | 183.36 | 124.69 | 155.82 | 80.16 |
| Position and angle | Separate | 211.47 | 175.61 | 182.00 | 120.62 |
| With changes | Shared | 437.44 | 100.83 | 158.60 | 89.00 |
| With changes | Separate | 429.16 | 241.88 | 325.48 | 177.74 |

The last row lost 147.75 steps on average when increasing the budget from eight to 32. Every fit lost. The paired standard error over the eight fit means was 38.24. These are small networks and short training runs. The direct policy is a useful control even when search provided all the policy labels.

### Why the Same Two Predictions Can Reverse a Decision

With two actions, equal visits, a depth limit of one, and zero root noise, the [standardized score](../../src/search/_settings.rs) compares `log(p0 / p1) + sqrt(max_visits) * (Q0 - Q1) / sigma` against zero.

The two child estimates fix the scale `sigma` after their first evaluations. A cutoff at a live prediction contributes one residual. A repeated visit contributes no new residual. In this experiment each action gets four visits with budget eight and 16 with budget 32. Even with **two recurrent predictions in both cases**, the multiplier on Q doubles.

The [calibration check](../../crates/burn/examples/latent_cart/diagnosis.rs) holds the observed histories fixed. It collects 2,048 decisions per fit and input variant using a separate random policy. Of 32,768 paired choices, 300 changed with position and angle alone and 212 changed with the additional differences. All 512 switched to the action preferred by the one-step backup. Doubling just the root logits at 32 visits restored every eight-visit choice. This preserves the sign in the formula. It need not preserve policy probabilities. A [small regression test](../../src/rl/planning/_guided.rs) reproduces a reversal without a trained network.

Rerun real episodes with the extra differences and separate units. The last two columns count recurrent predictions per decision for the original policies.

| Depth Limit | 8 Visits | 32 Visits | 32 with Doubled Root logits | Calls at 8 | Calls at 32 |
|---|---:|---:|---:|---:|---:|
| 1 | 325.47 | 274.48 | 325.47 | 2.00 | 2.00 |
| 3 | 316.93 | 269.00 | 289.71 | 6.86 | 9.03 |
| None | 325.48 | 177.74 | 238.87 | 8.00 | 32.00 |

At greater depths the policy also changes which states it evaluates. The Q values and scale can change. Correcting just the weight at the root recovers part of the loss. The [experiments with a fitted simulator](budget.md) isolate a different source of error and a separate sensitivity to simulated play.

### Limit the Visit Factor

Repeat `--calibrate` on the same eight fits with [`root_scale_limit`](../design/root.md#calibrate-the-final-scores) set to four. Keep 32 visits, the original prior, zero root noise, and the same training data. Four is the maximum root action count at the earlier budget of eight. No search decision before the final comparison uses the cap.

| Observation | Depth | 8 Visits | 32 Visits | 32 with Limit |
|---|---|---:|---:|---:|
| Position and angle | 1 | 196.47 | 194.35 | 196.47 |
| Position and angle | 3 | 189.27 | 170.19 | 192.31 |
| Position and angle | Full | 182.00 | 120.61 | 135.75 |
| Also differences | 1 | 325.47 | 274.48 | 325.47 |
| Also differences | 3 | 316.93 | 269.00 | 289.71 |
| Also differences | Full | 325.48 | 177.74 | 239.23 |

At depth one the capped search restored all 512 changed choices across 32,768 recorded decisions. It also reproduced both shorter episode means. At full depth the model can produce new Q estimates and a new residual scale. With differences the cap recovered 61.50 points but left a gap of 86.25. This intervention uses a reference budget chosen after studying the failure. For deployment [validate on independent episodes](validation.md).

### Check Reward Error and Prediction Drift

Every push in this task earns one, including the last push. Replace only the reward columns and biases with this constant in the appropriate units. With frame changes and shared units the eight-visit result rises from 158.60 to 337.20 and the 32-visit result rises from 89.00 to 193.94. With separate units the corresponding results become 309.78 and 197.17. Even with perfect rewards the larger budget still loses on every fit with separate units.

On 2,048 held-out steps from seed 81247, start a prediction at each real encoded state and follow the recorded actions. Compare the policy and value with those obtained by encoding the real observations. Compare the reward and continuation with the labels on the executed action. Use the model with frame changes and separate units. Only histories that remain in the same episode count at each depth.

| Depth | Histories per Fit | Policy Total Variation | Absolute Value Difference | Absolute Reward Error | Absolute Continuation Error |
|---:|---:|---:|---:|---:|---:|
| 0 | 2,048 | 0.000 | 0.000 | 0.080 | 0.048 |
| 3 | 1,790 | 0.044 | 1.722 | 0.037 | 0.039 |
| 8 | 1,360 | 0.122 | 2.585 | 0.052 | 0.069 |
| 16 | 761 | 0.302 | 4.169 | 0.065 | 0.130 |

Value and reward are in original points. The shared-unit reward error at depth zero was 0.741. The two estimates of value can agree and still both be wrong. The increasing disagreement past the training depth measures prediction drift on random actions. It does not quantify the contribution of drift to every search reversal.

### Separate Q from Its Weight

The [attribution experiment](../../crates/burn/examples/latent_cart/attribution.rs) reconstructs each decision from its log prior odds, the difference between the two Q values and the multiplier `sqrt(max_visits) / sigma`. The code checks equal visit counts and exact agreement with the chosen move before swapping components. Each fit contributes 2,048 histories from the same random policy. Both searches start at each history. Use frame changes, separate units, and no depth limit.

For each reversal from eight to 32 visits, change one quantity at a time in the eight-visit decision. Count which changes suffice to produce the new winner. The four rightmost columns partition the reversals. Repeat at different [lambda weights](../design/equivalence.md#use-lambda-returns-in-a-tree) on deeper returns.

| Lambda | Reversals in 16,384 | Q Gap Alone | Multiplier Alone | Either Alone | Both Required |
|---:|---:|---:|---:|---:|---:|
| 0 | 237 | 0 | 237 | 0 | 0 |
| 0.75 | 505 | 151 | 215 | 32 | 107 |
| 1 | 3,844 | 1,206 | 394 | 242 | 2,002 |

With lambda zero the largest change in the Q gap was zero. The multiplier can still change because deeper evaluations contribute residuals to the shared scale. At lambda one the largest absolute change in the gap was 0.479 in training units. Over half of the reversals needed both changes together.

Also swap components during **real episodes** at lambda one. A mixed controller runs both trees at each decision and pays for 40 visits. It makes the swap on the current observation, so the next observation reflects the mixed action. Use the original 32 test starts per fit.

| Visits for Q | Visits for Multiplier | Mean Length | Gain over 32 for Both | Paired Standard Error |
|---:|---:|---:|---:|---:|
| 8 | 8 | 325.48 | 147.75 | 38.24 |
| 32 | 8 | 292.25 | 114.52 | 36.30 |
| 8 | 32 | 262.52 | 84.79 | 23.83 |
| 32 | 32 | 177.74 | 0.00 | 0.00 |

Both swaps recovered steps on every fit relative to 32 visits. Their gains overlap. Adding them would count some choices twice and ignore changes to later histories. The multiplier here includes both the visit count and the noise estimate. The earlier depth-one control isolates the effect of the visit count.

### Limit the Influence of Distant Predictions

Use the eight fits above to choose a lambda. Leave the logits unchanged. At lambda zero this search can still update the scale below the root. A strict depth limit of one omits these updates and is cheaper.

| Lambda | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---:|---:|---:|---:|---:|
| 8 visits | 303.65 | 295.42 | 311.59 | 325.11 | 325.48 |
| 32 visits | 253.01 | 241.38 | 248.58 | 304.29 | 177.74 |

Take 0.75, the best of these five for 32 visits, and compare with the original on **16 new fits**, seeds 6000 through 6015. Use 32 new starts from seed 97301 and no depth limit. Doubling the root logits is the correction suggested by the depth-one calculation. Keep all interior logits unchanged.

| Lambda | 8 Visits | 32 Visits | 32 with Doubled Root logits |
|---|---:|---:|---:|
| 1 | 333.66 | 169.91 | 250.77 |
| 0.75 | 345.98 | 292.75 | 345.42 |

At 32 visits the combined gain was 175.52 steps with a paired standard error of 34.31 across fit means. Fifteen fits improved and one lost. The direct policy scored **387.74** and one step scored 307.14. The corrected 32-visit policy still averaged 42.31 steps below the direct policy, with standard error 31.66. The search teacher helped produce a policy worth testing on its own. These results leave the default lambda at one.

### Choose on Validation Episodes

Compare the direct policy, one step and the six unadjusted searches above on eight starts per method from seed 31777. With changes and separate units, five fits chose the policy, two chose one step and one chose eight visits at depth one. The selected controllers averaged 472.44 steps on the independent test starts. The paired gain over the direct policy was 43.28 with standard error 27.02. This selection cost an average of **19,009 extra real steps** and 114,998 simulated predictions per fit. Include this cost when comparing with a fixed controller.

## Time a New Observation

The [online benchmark](../../crates/device/bench/stream.py) measures the decision after the last real step. Each route includes encoding the needed frames, preparing the roots, eight visits per tree to depth four, and returning all six fields to Python. `Rebuild` creates a new model and processes the full history. `Replay` keeps the parameters and processes the same history. `Advance` starts from the encoded prefix and only processes the final frame. All run fresh searches. The benchmark rotates the order, checks every field with zero absolute and relative tolerance, and reports median milliseconds over seven warm calls.

These runs use three workers on an Arm CPU. They start with synthetic float32 weights. The [binding](../../crates/device/python/src/latent.rs) checks a byte snapshot of a plain NumPy float32 parameter vector without first converting each parameter to a Python object.

| Roots | Width | Real Steps | Rebuild | Replay | Advance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 32 | 1 | 2.269 | 2.263 | 1.906 |
| 256 | 32 | 16 | 8.477 | 8.306 | 2.108 |
| 256 | 128 | 16 | 22.181 | 21.436 | 5.389 |
| 64 | 256 | 32 | 32.834 | 32.500 | 3.911 |
| 16 | 512 | 4 | 9.929 | 8.647 | 3.712 |

At 32 steps, reusing the weights saved about 1%. Reusing the prefix as well cut the total time by 88%. With one worker the same three times were 64.341, 63.643, and 8.798 ms. The prefix was already available from the previous decision. Include its cost when starting a new episode or switching to a different snapshot.

With HW5 the host still encodes observations on one CPU worker. The GPU runs the search. The timings include the transfers involved in each decision after warmup, including uploading the search weights again in `Rebuild`.

| Roots | Width | Real Steps | Rebuild | Replay | Advance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 32 | 1 | 3.375 | 3.406 | 2.499 |
| 256 | 32 | 16 | 18.072 | 17.615 | 2.692 |
| 256 | 128 | 16 | 64.586 | 64.396 | 6.779 |
| 64 | 256 | 32 | 81.455 | 82.088 | 4.849 |
| 16 | 512 | 4 | 21.601 | 16.367 | 6.638 |

At width 256, replaying 32 frames took about the same time with or without cached parameters. Processing only the latest frame gave a 16.8× speedup over rebuilding. Keeping the network also helped at width 512 with a four-step history. Compare the routes within a row. The two machines used different host CPUs and worker counts.

```sh
python3 crates/device/bench/stream.py --workers 3 --batch 64 --widths 256 --steps 32 --repeat 7
python3 crates/device/bench/stream.py --cuda 0 --batch 64 --widths 256 --steps 32 --repeat 7
```

## Device Search

With the native Python bindings and NumPy, run `python3 crates/device/bench/latent.py --native-only --batch 48 --budget 16 --trace-decay 0.76 --compare-kernels`. An [independent evaluator](../../crates/device/bench/latent.py) reconstructs the encoder, prediction heads, and recurrent steps for the first 32 roots. It checks the results through the callback interface before timing. The full batch also runs with the projection cache off. Add `--cuda 0` to check a GPU or `--weights latent.json` to replay an exported model. Omit `--native-only` for the compiled JAX comparison.

The JAX comparison starts both planners from the same encoded states, legal actions, policy, and value in single precision. Widen the inputs and weights to double precision. Each planner computes all subsequent transitions independently. The synthetic case has five features, four actions, random weights from seed 3821, and discount 0.95. It tests numerical agreement and speed. The trained cue case uses the exported model from seed 17, alternates both signs at delays from 1 to 31, and stops at depth one. Both implementations picked the correct side on every row of that batch.

Use complete calls from Python with prepared models. JAX 0.12.1 gets ready tensors. Rust receives a list of root indices and returns contiguous arrays. Copy results to the host, then check equal actions and visit counts and a maximum absolute error of `2e-6` in values, policy values, improved policies, and Q. Exclude the first call per shape, rotate the order and report the median of seven more calls in milliseconds. The CPU container requests four CPUs. JAX uses its runtime scheduling. The GPU is [HW6](../../crates/bench/measurements/hardware.md). See [finite models](planners.md) for Mctx and pinned CPU comparisons.

### CPU and Prediction Batches

Use 1,024 roots with 32 visits each. The first three timings use the full CPU allocation. The last two come from a fresh process pinned to one logical CPU. The Rust library distributes whole trees to workers. JAX uses a batched matrix multiplication for each hidden layer. Rust widens and packs the hidden matrix once. The CPU streams tiles of 16 outputs and a final short tile, with runtime AVX detection on x86-64. A [coordinate test](../../crates/device/src/nn/_latent.rs) checks the result against the original dot products.

| Hidden Width | Rust | Rust with 4 Workers | JAX | Rust Pinned | JAX Pinned |
|---:|---:|---:|---:|---:|---:|
| 16 | 31.28 | 9.87 | 75.65 | 30.46 | 23.25 |
| 32 | 44.24 | 12.87 | 74.28 | 44.54 | 28.34 |
| 64 | 69.84 | 19.68 | 87.03 | 69.83 | 35.39 |
| 96 | 99.18 | 26.73 | 96.81 | 97.37 | 46.76 |
| 128 | 128.22 | 34.15 | 105.66 | 127.77 | 63.57 |
| 256 | 297.32 | 77.16 | 125.65 | 298.68 | 158.62 |

The conclusion changes with affinity. The full allocation helped four Rust workers. Pinning helped JAX at most widths. These runs have no control over other activity on the host. A single Rust worker lost to JAX at every width in the pinned run. In a separate depth-one run at width 16, four Rust workers took 2.07 ms against 1.99 ms in JAX. The trained cue batch from an earlier run took 1.87 ms in Rust, 1.67 ms with four workers and 1.52 ms in JAX.

To test the importance of batching, pin a fresh process and divide **only the JAX prediction** into groups with [`lax.map`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.map.html). Hold tree selection, backup, input states, and the number of examples constant. Check the outputs of every group size against the full batch.

| Width | Rust | JAX 1 per Group | JAX 8 | JAX 64 | JAX 1,024 |
|---:|---:|---:|---:|---:|---:|
| 32 | 46.54 | 55.28 | 42.69 | 33.61 | 30.77 |
| 128 | 133.00 | 222.04 | 102.10 | 76.38 | 66.09 |
| 256 | 302.80 | 885.03 | 348.44 | 195.93 | 160.46 |

At width 256, grouping by eight more than doubled the JAX time. Grouping by one increased it over fivefold. Smaller groups include loop overhead and can change the arithmetic kernels the compiler chooses. The same effect is weaker with narrow layers. This experiment shows where JAX benefits from running the neural part across trees. It cannot isolate the cost of each instruction.

Use `--native-only --prediction-groups 1 8 64` to vary the number of predictions per callback without JAX. A [Rust tree](../design/device.md#predict-a-batch-on-the-host) sends missing edges to a CPU NumPy model. The last group can be shorter than requested. Even with `--cuda 0`, this reference runs on the CPU. The comparison includes the cost of calling Python. The JAX version requires groups that divide the batch evenly.

### Group Independent Trees

The original CPU runs above finish one tree before starting the next on a worker. The [grouped loop](../../crates/device/src/kernel/model/group.rs) visits up to eight independent trees together. Two parents that need a fresh projection can [read one matrix tile together](../../crates/device/src/nn/_latent/rows.rs). They keep separate accumulators and caches. A single remaining parent uses the original operation. Both schedules reuse projections among siblings. This changes neither the order of products for each output nor the order of visits in a tree.

Repeat the 1,024 by 32 workload with the two schedules in one process, still using seven warm calls. Compare on a single logical CPU and again on the unrestricted host. All fields passed the same checks against JAX. Unit tests also require exact equality of complete search results across Rust schedules with mixed budgets, masks, and horizons.

| Hidden Width | Tree Pinned | Grouped Pinned | JAX Pinned | Rust with 4 Workers | JAX Unrestricted |
|---:|---:|---:|---:|---:|---:|
| 64 | 72.20 | 69.22 | 41.89 | 22.09 | 117.47 |
| 128 | 139.32 | 127.97 | 71.97 | 39.40 | 121.97 |
| 192 | 213.54 | 190.72 | 107.79 | 54.77 | 132.11 |
| 256 | 313.29 | 272.96 | 169.24 | 72.03 | 144.40 |
| 384 | 522.30 | 426.05 | 321.20 | 112.15 | 159.95 |
| 512 | 826.40 | 651.26 | 550.18 | 166.67 | 190.94 |

The four-worker column used automatic selection. That version started grouping at width 192 for multiples of 16 with space for cached products. At 512 it saved 21% on the pinned worker. The improvement at 64 varied from 1% to 4% in the two pinned trials. JAX retained the lead in every pinned case. Its larger matrix batches can reuse a weight across more than two inputs. The unrestricted comparison at 512 was close enough to reverse on a different run, with Rust at 181.32 ms and JAX at 177.43 ms. Search targets must still pass the same checks regardless of the faster implementation.

### CPU Precision

For hidden widths divisible by 16, Rust packs groups of 16 output coordinates. The [CPU loop](../../crates/device/src/nn/_latent/rows.rs) can use a different number of parent states per load. By default Arm and AVX workers process two parents at a time, finishing a tile for all pairs before moving to the next tile. They use the original loop for an odd final parent. On x86 with AVX-512 it can reuse each load across [up to eight parents](../../crates/device/src/nn/_latent/rows/wide.rs). Both loops keep the order of the multiplications and additions. Matrix products for partial groups of zero to 17 parents agree exactly with individual products in the test.

The default `vector-tanh` feature affects CPU hidden activations. On AArch64 and on x86-64 with AVX and FMA, the [activation loop](../../crates/device/src/nn/_latent/activation.rs) evaluates eight coordinates together. It uses the odd and even parts of the diagonal Padé approximation to `exp(2x)`. If a coordinate lies outside the interval from −4 to 4, the entire group calls scalar `tanh`. Incomplete groups and other CPUs also use the scalar function. The CUDA kernel keeps its own math.

The test checks 131,072 points on a uniform grid against the platform function. It allows eight last-place units and requires absolute error below `9e-16`. This checks a single activation. Rounding can accumulate over transitions, and a close decision can change a later path. To use scalar activations, pass `--no-default-features` when building `arbolearn-device`. For a Python build with worker reuse, use `--no-default-features --features pool`. Check that other dependencies do not enable `vector-tanh` in the same Cargo build.

The [automatic CPU cache](../../crates/device/src/recurrent.rs) retains only the root projection for depth one, even on narrow models. Deeper searches start caching at width 16 on AArch64 and 32 elsewhere. The default holds up to 128 projections with at most 256 KiB per tree or 2 MiB per block of eight. A projection larger than that budget bypasses the cache. An explicit limit overrides these choices. Vary the cache independently from grouping.

Compare seven search shapes with nine hidden widths on one Arm worker. All 63 warm medians passed in a 31-repeat run. Seven p95s failed, including 2,048 roots, four visits, and width 31 at 17.700 ms versus 8.534 ms in JAX. Six failures had roughly ten milliseconds of extra latency. Repeat the whole set with fewer concurrent tasks on the host and 113 warm calls per shape. All 63 medians and p95s pass. The minimum and median JAX / Rust ratios are 1.069 and 1.384 for median time, 1.057 and 1.404 for p95. The two runs differ in both host load and repeat count.

```sh
for shape in "2048 4 1" "512 64 8" "256 128 8" "1024 32 1" "512 16 4" "128 32 8" "2048 8 2"; do
    set -- $shape
    JAX_PLATFORMS=cpu RAYON_NUM_THREADS=1 taskset -c 2 python3 crates/device/bench/latent.py \
        --widths 8 16 24 31 32 64 128 192 256 --batch "$1" --budget "$2" \
        --depth "$3" --workers 1 --repeat 113 --spread --require-no-slower
done
```

### Fuse the Projection on Arm

The optional `fused-projections` feature in `arbolearn-device` and `arbolearn-native` uses one rounding per multiply and add in the CPU projection. The default keeps the previous rounding. CUDA has its own kernels. On AArch64 fused projections can reuse a tile across three inputs, keeping 24 NEON accumulators live. When one input would remain, the final four use two pairs. This also works with partial tiles. For a Python build pass `--features fused-projections` to `maturin`.

[HW1](../../crates/bench/measurements/hardware.md) ran paired full searches with 32 visits. With 512 roots on four workers at width 512, switching from separate operations to fused pairs cut the median / P95 from 165.56 / 169.07 to 118.95 / 121.25 ms across 21 warm calls. Fused pairs had lower medians on all 28 cases from width 8 to 512 on one or four workers. All actions and visits matched and numeric fields agreed within `1e-10`. A different input near a tie could change the decision.

In a second comparison with 31 timed calls, fused pairs took 119.13 / 121.45 ms and triples took 111.70 / 113.69 on the same wide case. All 16 medians improved and all outputs matched exactly. At width 96 on four workers, P95 increased from 10.51 to 11.38 ms.

Here are fresh results against JAX 0.12.2 with 1,024 roots, 32 visits, and 21 warm calls. Each cell shows median / P95 milliseconds. Pin both engines to one logical CPU for the first two columns with `--depth 8`. The other columns use four logical CPUs under a 3.5 CPU quota and omit the depth cap. Use `--workers 4 --batch 1024 --budget 32 --widths 192 256 384 512 --spread --repeat 21` for the latter pair.

| Width | Pinned Rust | Pinned JAX | Rust × 4 | Parallel JAX |
| ---: | ---: | ---: | ---: | ---: |
| 192 | 117.39 / 117.97 | 223.34 / 226.61 | 40.80 / 43.28 | 106.39 / 126.66 |
| 256 | 184.80 / 185.63 | 357.41 / 360.39 | 64.95 / 65.87 | 134.49 / 137.96 |
| 384 | 355.38 / 356.45 | 704.44 / 710.83 | 125.77 / 128.08 | 234.41 / 246.98 |
| 512 | 627.78 / 629.32 | 1,177.29 / 1,186.62 | 223.94 / 226.91 | 371.50 / 380.40 |

### Reuse across Parent Pairs

The earlier pinned results used the old activation and grouping loops. To isolate [pairing on Arm](../../crates/device/src/nn/_latent/rows.rs), use the new activation on both sides and the same projection cache. Each row times 1,024 independent roots at 32 visits. The three implementations rotate in the same process, including JAX 0.12.2. Times are median / 95th percentile in milliseconds. A single CPU had a depth bound of eight and 13 warm samples. The four-worker comparison used the whole host, a quota of 3.5 CPUs and 17 warm samples with no depth bound. Compare entries within a row.

| Workers | Width | Previous Rust | Paired Rust | JAX |
|---:|---:|---:|---:|---:|
| 1 | 192 | 160.84 / 161.14 | 157.37 / 157.93 | 227.35 / 229.88 |
| 1 | 256 | 261.95 / 262.32 | 261.34 / 262.06 | 357.02 / 361.08 |
| 1 | 384 | 585.72 / 589.32 | 522.97 / 523.73 | 692.34 / 703.89 |
| 1 | 512 | 1099.99 / 1101.38 | 954.26 / 954.76 | 1155.60 / 1163.18 |
| 4 | 192 | 53.55 / 54.42 | 54.14 / 58.40 | 100.22 / 105.32 |
| 4 | 256 | 91.92 / 94.68 | 91.62 / 93.99 | 136.33 / 148.89 |
| 4 | 384 | 250.62 / 264.57 | 186.55 / 189.89 | 235.51 / 254.13 |
| 4 | 512 | 441.60 / 479.77 | 336.97 / 346.91 | 370.39 / 388.97 |

The 512 by 512 matrix alone occupies 2 MiB in double precision. A tile of 16 columns at this width occupies 64 KiB. Reusing that smaller region helped most with several simultaneous readers. For 192 coordinates the old loop had a small lead on four workers. With 13 or 17 samples, the reported 95th percentile is the slowest observed call.

A follow-up on the same Arm machine alternated tree order and grouped order on one and four workers in a new random order each round. The table gives medians of 13 warm calls in milliseconds with 1,024 roots, 32 visits, and a depth bound of eight. The same test used 16 roots at 32 visits, 256 at eight visits, and 128 at 64 visits without a depth bound. With 32 or 48 coordinates the order could go either way. At each tested width from 96 to 256, grouping reduced the median on all four workloads at both worker counts. The [automatic schedule](../../crates/device/src/nn/_latent.rs) now starts grouping at width 96 on AArch64 and x86-64 and at 192 elsewhere. Set `--compare-kernels` in the [benchmark](../../crates/device/bench/latent.py) to choose explicitly.

| Width | Tree, 1 Worker | Grouped, 1 Worker | Tree, 4 Workers | Grouped, 4 Workers |
|---:|---:|---:|---:|---:|
| 32 | 26.83 | 26.88 | 9.42 | 9.40 |
| 64 | 42.60 | 41.89 | 14.83 | 14.52 |
| 96 | 66.40 | 62.38 | 22.77 | 21.34 |
| 128 | 91.60 | 86.97 | 31.30 | 30.26 |
| 160 | 131.55 | 124.31 | 45.10 | 42.37 |

On the 512-wide workload above, a subsequent run took 328.48 / 331.73 ms with four workers and 369.54 / 384.82 ms with JAX. The pinned comparison took 934.65 / 935.37 ms and 1,155.22 / 1,161.24 ms. At widths 8 through 160 we also tested with and without CPU affinity. At 160 a single Rust worker took 132.92 ms against 88.37 ms for unrestricted JAX. Pinning both to the same CPU gave 132.81 ms and 174.50 ms. Always report affinity with worker count.

### Handle a Short Last Tile

A width of 511 used to bypass grouping. The [projection loop](../../crates/device/src/nn/_latent/rows.rs) now shares full tiles between parents and dispatches the last one to its exact length. It leaves the accumulation order of each output intact. No padding enters the CUDA layout. On Arm, at 1,024 roots and 32 visits with four workers, the median for width 383 fell from 346.62 to 199.25 ms and width 511 fell from 504.76 to 306.47 ms in separate runs.

Here is a fresh comparison against JAX 0.12.2. All timings are warm median / P95 milliseconds, including readout, with both implementations on the same host. Arm used 31 rounds and 32 visits. The single worker and JAX shared a single pinned CPU and a depth bound of eight. The four-worker and JAX calls used the available CPU allocation with no depth bound. HW5 used 23 rounds, 16 visits, depth four, and automatic kernel selection. All three runs used 1,024 roots.

| Width | Pinned Rust | Pinned JAX | Rust × 4 | JAX | CUDA | JAX on HW5 |
|---:|---:|---:|---:|---:|---:|---:|
| 255 | 252.25 / 253.13 | 362.43 / 365.80 | 87.63 / 89.57 | 146.78 / 150.69 | 10.17 / 10.56 | 25.86 / 27.75 |
| 383 | 561.25 / 561.89 | 727.63 / 732.27 | 197.66 / 203.23 | 253.42 / 261.82 | 18.57 / 19.73 | 44.97 / 49.63 |
| 511 | 869.18 / 870.98 | 1180.97 / 1185.30 | 305.24 / 310.62 | 390.37 / 402.49 | 26.00 / 29.97 | 70.58 / 72.17 |

Automatic dispatch beat JAX on both summaries at all 13 HW5 widths below. Forcing one thread per tree at width 511 took 142.74 ms at the median. Dispatch selected a warp per tree. Setup took 278.79 ms at that width. The benchmark compares actions, visit counts and all continuous outputs before accepting a timing.

```sh
python3 crates/device/bench/latent.py --batch 1024 --budget 32 --workers 4 --repeat 31 --spread \
  --widths 128 191 255 256 383 384 511 512
python3 crates/device/bench/latent.py --cuda 0 --batch 1024 --budget 16 --depth 4 \
  --repeat 23 --spread --compare-kernels --widths 31 63 95 127 128 129 163 191 255 256 383 511 512
```

### Read the Policy and Value Together

The CPU prediction used to read a column of weights for each logit and then one for value. The [new loop](../../crates/device/src/nn/_latent/heads.rs) reads the contiguous part of each row that contains all these outputs. Up to eight actions use fixed-size accumulators. Larger action sets use the output slice. Each coordinate still sums products in the original order. CUDA threads retain the column traversal to avoid a store for each hidden coordinate.

Use the same synthetic task and compare two release extensions in one process. The second build uses `heads::columns` for CPU inference. Alternate the two with JAX on one logical CPU, comparing all Rust fields exactly and checking both against JAX. The following numbers are milliseconds per 1,024 roots with 32 visits, after the first call.

| Width | Columns | Rows | JAX |
|---:|---:|---:|---:|
| 64 | 66.62 | 61.78 | 37.15 |
| 128 | 121.46 | 108.76 | 65.98 |
| 192 | 181.30 | 160.00 | 103.94 |
| 256 | 244.11 | 223.79 | 157.05 |
| 384 | 389.70 | 356.40 | 300.77 |
| 512 | 606.02 | 560.07 | 499.86 |

At width 128 an isolated output calculation fell from 465 to 108 nanoseconds. The activation alone still took about 1,173 nanoseconds per transition. The complete call saved 10.5% and JAX remained faster on one core. With the full CPU allocation in a separate process the four-worker Rust time was 29.12 ms against 102.41 ms in JAX at width 128. The speeds depend on processor, affinity, and host load. Compare within one run. No approximation to `tanh` is needed for this change.

### Repeat on One x86 Core

On [HW9](../../crates/bench/measurements/hardware.md), pin both libraries to one logical CPU. Use JAX 0.12.2, 1,024 roots, 32 visits, and 33 warm calls. Compare the previous Rust extension with vector `tanh` to the version with AVX heads, tile reuse across pairs, and automatic grouping from width 96 on x86. Keep double precision. The table shows median and 95th percentile in milliseconds, excluding setup and compilation.

| Width | Previous Rust | Rust | JAX |
|---:|---:|---:|---:|
| 16 | 20.03 / 24.66 | 20.27 / 23.07 | 26.81 / 35.64 |
| 32 | 22.36 / 42.99 | 23.11 / 43.46 | 32.28 / 57.62 |
| 64 | 32.81 / 51.02 | 31.85 / 47.12 | 56.97 / 87.63 |
| 96 | 51.38 / 67.56 | 46.92 / 64.59 | 77.64 / 109.78 |
| 128 | 62.02 / 96.06 | 57.86 / 87.62 | 107.95 / 148.43 |
| 192 | 83.40 / 125.18 | 81.51 / 118.99 | 168.28 / 209.95 |
| 256 | 132.90 / 203.29 | 126.48 / 186.40 | 241.69 / 306.07 |
| 512 | 495.33 / 727.17 | 422.63 / 903.50 | 784.26 / 1,149.20 |

Both Rust versions beat JAX in both columns here. The new version lost to the previous one on two medians and two tail timings. At depth one with 512 roots, eight visits and widths 32, 64, 96, 128 and 256, the new version also beat JAX on both timings. Use `latent.py --widths 16 32 64 96 128 192 256 512 --repeat 33 --require-no-slower`. Add `--previous-module PACKAGE` to include the previous extension. Only the requested worker count enters the check. Forced schedules stay diagnostic.

### Share a Matrix Product across Actions

For a parent state `h` and a one-hot action `a`, the next state is `tanh(h W + b + A[a])`. Store `h W + b` when expanding the first child. Siblings can reuse it exactly. Each entry costs eight bytes times the hidden width. The limit counts the first nodes allocated in each independent tree. A one-step horizon uses only the entry for the root. The [test](../../crates/device/src/nn/_latent.rs) compares complete searches with limits zero, one, eight, and the entire tree, including different row budgets.

Vary the limit in a single process per device with the same inputs. On HW6, use the thread kernel at width 64 and the warp kernel at width 256. The last setting can store up to 32 entries. At 16 visits only 16 parents can have children. The CPU timings use one worker.

| Device | Width | Roots × Visits | Disabled | Root Only | First 8 | First 32 | JAX |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 64 | 1,024 × 32 | 83.92 | 82.30 | 76.26 | 72.36 | 92.61 |
| CPU | 256 | 1,024 × 32 | 440.71 | 459.11 | 370.37 | 306.08 | 123.74 |
| HW6 | 64 | 1,024 × 32 | 7.85 | 7.59 | 9.26 | 7.25 | 12.09 |
| HW6 | 256 | 1,024 × 32 | 19.07 | 18.05 | 15.34 | 12.60 | 24.76 |
| HW6 | 64 | 8,192 × 16 | 10.39 | 9.61 | 10.67 | 9.25 | 13.22 |
| HW6 | 256 | 8,192 × 16 | 65.60 | 58.38 | 47.58 | 44.15 | 59.89 |

The timings do not decrease monotonically. In the thread kernel at width 64, the eight-entry setting was worse than disabling reuse. Threads can take different paths once only some of their parents have entries. A root-only cache avoids much of that cost and limits memory. At width 256 with 8,192 trees, eight entries cost 128 MiB on the GPU and recover most of the speedup possible with 256 MiB. In this case JAX beat the uncached Rust kernel and lost to the cached version. Neither search changes its recommended moves.

### HW6

The [thread kernel](../../crates/device/src/kernel/model.rs) assigns one tree to each CUDA thread. The [warp kernel](../../crates/device/src/kernel/model/warp.rs) spreads each transition across 32 lanes. Lane zero selects the action, installs the child, and backs up the value. For wide layers each lane can accumulate four outputs while reading a parent coordinate once. The schedules use the cache limits described in the [device guide](../design/device.md). These timings include allocation of a fresh workspace for each call from Python.

| Roots | Width | Visits | Depth | Auto | Thread | Warp | JAX |
|---:|---:|---:|---|---:|---:|---:|---:|
| 64 | 32 | 32 | Full | 1.56 | 3.74 | 1.56 | 9.38 |
| 64 | 128 | 32 | Full | 2.03 | 17.56 | 2.05 | 10.43 |
| 1,024 | 16 | 32 | Full | 3.07 | 3.08 | 8.62 | 11.45 |
| 1,024 | 64 | 32 | Full | 7.51 | 7.50 | 7.38 | 12.24 |
| 1,024 | 128 | 32 | Full | 8.82 | 18.24 | 8.81 | 14.80 |
| 1,024 | 256 | 32 | Full | 12.61 | 57.84 | 12.57 | 24.53 |
| 8,192 | 64 | 16 | Full | 9.30 | 9.53 | 19.54 | 12.97 |
| 8,192 | 128 | 16 | Full | 19.48 | 19.41 | 25.07 | 24.13 |
| 8,192 | 256 | 16 | Full | 45.91 | 56.24 | 45.92 | 59.12 |
| 1,024 | 16 | 32 | 1 | 0.83 | 0.94 | 1.03 | 1.22 |
| 1,024 | 128 | 32 | 1 | 1.15 | 1.79 | 1.15 | 1.64 |

Width alone cannot pick the faster schedule. At width 128 the warp wins with 64 or 1,024 roots. The thread kernel wins with 8,192 roots. The automatic choice uses thresholds from these runs. Other devices or batch shapes may favor different settings. First calls can cost seconds due to compilation. The times above describe repeated use.

### HW5

This run fixes depth at four and uses 16 visits per root. Times in milliseconds include returning all six fields. Rust and JAX 0.11.1 use the same learned-state architecture with synthetic double-precision weights. The first three rows use seven warm repetitions and the rest use five. Setup, including encoding the Rust inputs, is separate from the repeated search.

| Roots | Width | Auto | Thread | Warp | JAX |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 8 | 2.627 | 2.605 | 1.925 | 10.153 |
| 128 | 128 | 1.888 | 15.079 | 2.048 | 12.672 |
| 1,024 | 128 | 6.850 | 13.821 | 7.030 | 15.328 |
| 1,024 | 512 | 29.018 | 139.594 | 28.326 | 67.966 |
| 8,192 | 64 | 14.423 | 14.023 | 33.476 | 30.439 |
| 8,192 | 128 | 37.482 | 39.798 | 46.991 | 56.673 |
| 8,192 | 256 | 85.099 | 125.785 | 88.425 | 142.652 |

JAX beat a forced one-thread-per-tree schedule at width 512. The warp schedule parallelizes the long matrix products and cut the time below JAX. At width 64 with 8,192 roots, JAX beat a forced warp schedule. Here the thread kernel already has many independent trees and avoids coordinating lanes. The automatic schedule was faster than JAX in each row. Small differences between automatic and forced runs of the same kernel reflect timing variation. For 1,024 roots at width 128 a separate five-repeat run gave 11.051 ms for auto and 22.615 ms for JAX.

## Reproduce

Run the control studies with the CPU backend. The longer runs train many networks. Each option is independent.

```sh
mkdir -p target
cargo run --manifest-path crates/burn/Cargo.toml --example latent -- --sweep
cargo run --quiet --manifest-path crates/burn/Cargo.toml --example latent -- --export > target/cue.json
for mode in confirm shared-unit calibrate attribution lambda lambda-confirm
do
    cargo run --manifest-path crates/burn/Cargo.toml --example latent_cart -- "--$mode"
done
```

Build the [native extension](../design/device.md#call-rust-from-python) with CUDA support for GPU runs. The `--native-only` commands use NumPy. Install JAX for the other comparisons. For pinned runs, use one Rust worker and prefix the command with `taskset -c` and one CPU from the process's allowed set. Use `--batch 64` for the small case, `--depth 1` for the short horizon, and `--compare-cache 0 1 8 32` on the GPU to compare storage limits.

```sh
export PYTHONPATH=research/jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python3 crates/device/bench/latent.py --weights target/cue.json --workers 4
python3 crates/device/bench/latent.py --workers 4 --widths 16 32 64 96 128 256
python3 crates/device/bench/latent.py --workers 4 --compare-kernels --widths 64 128 192 256 384 512
python3 crates/device/bench/latent.py --widths 32 128 256 --prediction-groups 1 8 64
python3 crates/device/bench/latent.py --native-only --batch 19 --widths 8 --depth 4 --budget 5 --trace-decay 0.7 --prediction-groups 1 3 16
python3 crates/device/bench/latent.py --widths 64 256 --compare-cache 0 1 8 32
python3 crates/device/bench/latent.py --trace-decay 0.5
python3 crates/device/bench/latent.py --cuda 0 --compare-kernels --widths 16 32 64 96 128 256
python3 crates/device/bench/latent.py --cuda 0 --compare-kernels --widths 64 96 128 256 --batch 8192 --budget 16
python3 crates/device/bench/latent.py --cuda 0 --compare-kernels --widths 128 256 512 --batch 1024 --budget 16 --depth 4 --repeat 5
```
