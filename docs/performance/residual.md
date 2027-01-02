# Othello with a Residual Network

The [Rust example](../../crates/burn/examples/othello.rs) fits a small network, freezes its weights, and evaluates decisions against a solver. It needs neither a Python process nor a GPU. See [training on grids](../design/learning.md#train-on-grids) for the interfaces. The optional comparisons below use JAX 0.12.1 and Pgx 2.6.0 in temporary containers with four CPUs. Rust builds use release mode with Rust 1.100.1 and Burn 0.22.1.

See also [teacher and student budgets](distill.md) and the [paired Burn and JAX training experiment](training.md).

## Which Values to Teach

Play random legal moves to six or seven empty squares. Keep positions with at least two moves where the best and worst moves have different game outcomes. Solve all root moves in win, draw, and loss units. Train on 512 positions and evaluate on 128 others. The [audit](../../crates/burn/examples/othello/diagnosis.rs) checks for overlap including children and solves the held-out children again to check the perspective of every value label.

Use two feature planes relative to the player to move, a width of 16, one residual block, 65 action logits including pass, and one scalar value. Fit masked cross entropy against the uniform distribution over optimal moves and squared error against the chosen value label. Use Adam at 0.002 for four epochs of 16 batches of 32 roots. Keep the initialization, policy labels, order and 64 updates identical within each pair.

- **Roots** learn the optimal outcome of each training root. By construction that player can at least draw. Every losing root would have all moves tied for a loss.
- **Children** learn the outcome after one uniformly sampled legal action per root on each pass over the training data. Convert the solved move's score to fixed player coordinates once. The learner reads the coordinate of the player making the next decision. No extra solver calls supply training labels. This uses twice as many network input rows.

Use dataset seed 2718 and initialization 2026 for the first check. For confirmation use eight new pairs with dataset seeds 9200 through 9207 and initialization seeds 7220 through 7227. In the confirmation runs all 4,096 training roots were draws (394) or wins (3,702). The following means weight each held-out child equally.

| Outcome for the Child's Mover | Children | Original Estimate | After Child Supervision |
|---|---:|---:|---:|
| Loss | 2,178 | +0.99507 | −0.06634 |
| Draw | 433 | +0.99417 | −0.01338 |
| Win | 2,372 | +0.99437 | +0.03837 |

The revised values still underestimate the magnitude of wins and losses. They no longer call almost every position a win for the player about to move.

## Why 32 Visits Can Lose to Eight

Start a fresh graph for each decision. Use sequential halving with zero noise, one visit per tree in a batch, tracking in the interior and the standardized transform. Zero visits takes the policy choice. The table shows mean optimal moves per 128 positions. The regret at 32 is the mean difference between the best outcome and the chosen move, so choosing a loss over a win costs two. N/A marks an unmeasured budget.

| Predictions | 0 | 8 | 32 | 128 | Regret at 32 |
|---|---:|---:|---:|---:|---:|
| Original | 74.50 | 74.13 | 68.00 | 91.75 | 0.8203 |
| Children | 76.38 | 80.25 | 85.13 | 101.13 | 0.5811 |
| Original priors, new values | 74.50 | 80.38 | 85.13 | N/A | 0.5859 |
| New priors, original values | 76.38 | 75.13 | 65.75 | N/A | 0.8613 |
| Give the mover +1 | 74.50 | 74.13 | 68.00 | 91.38 | 0.8203 |
| Give player zero +1 | 74.50 | 74.50 | 74.88 | 86.00 | 0.7246 |
| Neutral | 74.50 | 74.50 | 74.75 | 86.13 | 0.7256 |
| Original, score all terminals as draws in search | 74.50 | 74.13 | 65.38 | 69.50 | 0.8545 |
| Solve only losses for the mover | 74.50 | 115.75 | 122.13 | N/A | 0.0566 |
| Solve only draws and wins for the mover | 74.50 | 74.38 | 68.88 | N/A | 0.8008 |
| Solve all interior positions | 74.50 | 118.63 | 124.00 | N/A | 0.0400 |

The interventions from the fifth row onward leave the original priors and root estimate in place. Constant and solver substitutions affect live interior positions only. The draw experiment changes only the payoff seen by search at a terminal. Every score in the table uses the unmodified game. Access to exact outcomes during an intervention is solely for diagnosis.

1. **The sign of the error alternates.** Every move, including a pass, changes the mover. A constant prediction of +1 for that mover contributes −1 at odd depths from the root and +1 at even depths. Actions whose partial trees have different mixes of depths then get different returns with no information about strength. Substituting that constant changed only 2 of 1,024 choices at eight visits and 1 at 32. A constant in a single fixed player's coordinates or zero eliminated the average decline. Solving just the losing interior positions recovered 54.13 optimal choices per 128 at 32 visits. Solving all the other live positions recovered 0.88.
2. **Additional visits reach the real payoff.** From 32 to 128 visits the original fit gained 23.75 correct choices, with paired standard error 3.65. With every terminal scored as a draw during search, the gain shrank to 4.13 with standard error 1.29. The terminal treatment changed no recommendations at eight visits, 67 at 32, and 472 at 128. A wrong interior model can hurt before the search gets enough exact outcomes to compensate.
3. **Changing training fixes the average decline.** The original 8 to 32 change was −6.13 with standard error 1.85. Seven of eight fits got worse, with 94 correct moves lost and 45 gained. With child supervision all eight fits improved, with 48 lost and 87 gained, a mean gain of 4.88 with standard error 0.97. At 32 visits the paired gain from the new training was 17.13 with standard error 2.38. Swapping only the value predictions recovered the same mean gain. Swapping only the priors lost 2.25.

Standard errors use the sample deviation of the eight paired differences divided by the square root of eight. The positions within one fit share weights. These results describe selected short endgames. They give no monotonicity guarantee for an individual position or for full games. [CartPole](budget.md) and the [lake](standard.md#distillation) expose different sources of error.

## Trace Individual Reversals

Repeat the child-supervised fit on the first split. This time use the matched Pgx terminal convention, no proof bounds or shared positions, the Gumbel range transform, zero noise, and one visit per packet. The [diagnostic](../../crates/burn/examples/othello/decisions/explain.rs) starts fresh trees at each budget. The solver grades the move under perfect subsequent play. Moving from 32 to 128 visits improved 18 of the 128 outcomes and worsened five. Optimal choices rose from 81 to 93. Improvement can mean changing a loss to a draw even when a win is available.

For each visited root action, [`value_breakdown`](../../src/search/_outcome/_breakdown.rs) replays the reached positions. Start with the solved value of the action, then account for each prediction error and the subsequent moves of each player. Weight each term by its share of the backup and the discounts along the path. For a move below the root the signed difference is `reward + discount * reference(child) - reference(parent)` in the root player's coordinates. On this deterministic panel there is no chance term and the terminal reference matches the actual result. The program checks the residual within `1e-11` on all 640 root actions at each budget. Replacing predictions in a new search can also change its visits.

| Held-Out Row | Move at 32 → 128 | Solved Result | What Changed |
| ---: | --- | --- | --- |
| 0 | 24 → 15 | Win → loss | Both finalists got 43 visits. Move 15 rose to +0.42392, above the winning move's +0.35724. The tree let the opponent miss a winning reply. |
| 4 | 56 → 16 | Draw → loss | At 43 visits each, the loss scored −0.09952 and the draw −0.12379. Uniform interior priors restored the draw. Uniform root priors alone did not. |
| 23 | 7 → 59 | Win → loss | At 52 visits each, the root player's own later choices cost 1.76923 on move 7. It fell to +0.06098 while move 59 scored +0.15716. |
| 118 | 56 → 6 | Win → draw | After eight visits per candidate, the cut kept two of five. The winner ranked third. Its final estimate still beat the returned move's Q. |
| 123 | 6 → 63 | Win → loss | After six visits each, the cut kept three of seven. Move 6 had higher Q than move 47 (+0.09553 versus +0.08211). The prior pushed its ranking score below 47's (1.64274 versus 2.39417). |

For row 0, the solved loss contributes −1, prediction errors −0.13422, the root player's moves −0.25581 and the opponent's moves +1.81395. These sum to +0.42392. This explains how a losing move can look favorable even with a negative total prediction error. For rows 118 and 123, reading the maximum Q or the mode of the final policy on the same evidence recovers a win. Those readouts still lose on the first three rows.

Rerun search with solved values at all evaluated positions while retaining the network priors. This fixes four of the five. On row 123, moves 6 and 63 now survive to 42 visits each. Their Q values are +0.07143 and −0.04762. Imperfect continuations still narrow the two-point gap in solved outcomes. The prior of 0.25185 for move 63 against 0.08811 for move 6 gives final scores 6.79884 and 6.77078. Flattening either the root or the interior priors alongside the solved values restores the win. Solved values with uniform priors everywhere give 128 optimal decisions on this panel.

### Check New Fits

Across the eight confirmation fits, 32 to 128 visits improved 165 outcomes and worsened 47. The table counts optimal moves over 1,024 held-out decisions at each budget. The first four readouts share the same visited branches. The last two rerun the allocation using the solver at prediction time.

| Readout | 8 | 32 | 128 |
| --- | ---: | ---: | ---: |
| Search recommendation | 644 | 691 | 806 |
| First maximum of the improved policy | 636 | 681 | 820 |
| Highest root Q | 614 | 674 | 815 |
| Greedy revaluation at each visited decision, then greedy root | 601 | 659 | 767 |
| Solved values with learned priors | 1,011 | 1,014 | 1,012 |
| Solved values with uniform priors | 1,018 | 1,017 | 1,017 |

The mode helped in aggregate at 128 visits and lost at both smaller budgets. Even with solved values some searches lose a winning continuation after backing up exploratory play. For decisions with reliable game bounds, also compare the [bounded search](#match-the-rules). Choose a readout on a validation set at the intended budget.

## Frozen Inference

The [Rust timer](../../crates/burn/examples/othello/bench.rs) exports all parameters and inputs. The [Python check](../../crates/bench/compare/python/burn_net.py) changes kernel layout, runs the [independent JAX network](../../crates/bench/compare/python/othello_net.py), and checks every logit, including masked moves, every value, and the best legal move. Use the first 128 boards from seed 2718 and random weights from seed 2026. Require finite, repeatable outputs, maximum absolute difference at most `0.00002` and identical legal choices. The smaller batches are prefixes.

Times are milliseconds per batch. Report the median of seven calls after the first call per shape. Inputs and weights are resident before timing Burn and JAX. Each result is copied to the host and synchronized. The packed CUDA implementation also uploads the inputs inside each call. Network initialization, packing, solving, training, encoding, action selection and JSON are outside these times. Rust runs first, then JAX on the same machine. The samples measure the complete forward call, including library dispatch.

### CPU

Use `cpu-fast` for both the Burn Flex comparison and the [packed Winograd implementation](../../crates/burn/src/_residual/cpu.rs). The latter transforms each filter once, computes 16 small matrix products per convolution and recovers two-by-two output tiles, including partial tiles at odd boundaries. See [Lavin and Gray](https://arxiv.org/abs/1509.09308) for the algorithm. A single final product computes both heads. One task handles up to eleven boards when the product of tiles and channels is at most 512. Larger grids use up to eight boards per task.

| Width | Blocks | Boards | Flex, 4 Threads | Packed, 4 Threads | Packed, 1 Thread | JAX |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 1 | 0.365 | 0.046 | 0.039 | 0.284 |
| 16 | 1 | 32 | 1.588 | 0.374 | 0.866 | 4.435 |
| 16 | 1 | 128 | 8.309 | 0.994 | 2.875 | 7.370 |
| 64 | 2 | 1 | 0.738 | 0.200 | 0.232 | 1.090 |
| 64 | 2 | 32 | 9.554 | 3.348 | 6.675 | 3.833 |
| 64 | 2 | 128 | 37.908 | 7.171 | 26.308 | 7.292 |

Only the Rust thread count changes. JAX uses its default CPU scheduling. The last row is close enough for the order to vary between machines. An earlier four-thread trial gave 6.219 and 7.591 ms respectively. The largest difference between packed output and JAX was `0.00000191`. With one Rust worker JAX led at width 64 for both larger batches. Flex with SIMD and threads alone also lagged at that width. Both the algorithm and the available parallelism matter.

#### Repeat with Both Libraries on One Core

The [narrow kernel](../../crates/burn/src/_residual/cpu/narrow.rs) reuses a row of filter weights across four transformed tiles on x86 with AVX and FMA. Widths 4, 8, and 16 take this path for the input and square convolutions of a frozen network. Training retains the original reduction order. To repeat the test, pin both processes to one logical CPU with a single Rayon worker. Run `--benchmark WIDTH BLOCKS 59` in a release build with `cpu-fast` and pass the JSON records to `burn_net.py --require-no-slower`.

On one [HW9](../../crates/bench/measurements/hardware.md) core, both the packed median and the nearest-rank 95th percentile were lower than JAX 0.12.2 for all 18 shapes. All six networks passed the accuracy and legal move checks for batches of 1, 32, and 128. Here are the results for 128 boards in milliseconds. Each pair gives the median and 95th percentile. Rust and JAX ran in separate processes in that order. These samples include host variability.

| Width | Blocks | Packed | JAX |
|---:|---:|---:|---:|
| 4 | 1 | 0.96 / 1.45 | 2.42 / 3.19 |
| 8 | 1 | 0.78 / 0.99 | 1.95 / 3.27 |
| 16 | 1 | 1.60 / 3.79 | 3.19 / 5.68 |
| 24 | 2 | 5.24 / 8.58 | 9.51 / 12.88 |
| 32 | 2 | 7.07 / 9.69 | 13.58 / 20.25 |
| 64 | 2 | 36.54 / 49.89 | 50.93 / 77.95 |

At width 16 on the same machine before the change, the packed median for 128 boards was 3.66 ms against 2.93 ms in JAX. The timing gate covers packed inference. It leaves the Flex reference visible.

The [complete decision check](../../crates/burn/examples/othello/bench.rs) trains once on CPU, freezes the resulting width-16 weights, alternates order and times five pairs after warm-up. At 8, 32 and 128 visits per root the 128-board batches took 41.10, 186.49 and 773.28 ms with Flex versus 11.93, 45.60 and 217.84 ms packed. The recommendations matched on all 384 decisions. Of these, 78, 82 and 95 per batch were optimal.

### Precision on HW6

With default CUDA matrix products the strict check fails. At width 64 with 128 boards the largest logit error relative to a separate NumPy float64 calculation was 0.000842 for Burn and 0.000836 for JAX. With [the highest matrix precision in JAX](https://docs.jax.dev/en/latest/_autosummary/jax.default_matmul_precision.html) the error fell to 0.000000924. No legal choice changed on the six batches. Other inputs can have close scores.

The diagnostic tries rounding inputs to each of four stages to ten fraction bits in all 16 combinations, with either truncation or rounding to nearest. On the first eight rows or fewer, rounding both dense heads to nearest fit Burn best at every shape. The root mean square difference from the probe was between 0.0000026 and 0.0000134. Without rounding, the difference from the full reference over each batch was between 0.000173 and 0.000216. [The matrix product in `cubek-matmul`](https://docs.rs/crate/cubek-matmul/0.3.1/source/src/multi_level/definition/blueprint.rs) can select TF32 intermediates for float32 inputs on accelerators. The probe identifies a numerical signature without inspecting the generated instructions.

- `ResidualNet::with_reduction_heads` uses explicit products and sums to avoid reduced-precision matrix products in the heads. It leaves convolutions alone. Each broadcast is divided into output columns to target at most 32 MiB per chunk, with at least one column. The operation supports training and is slower for large heads.
- Enabling Burn's `fusion` and `autotune` features together lowered the median at width 64 and 128 boards from 3.48 to 1.26 ms in separate runs with ordinary heads. The first call took 5.11 seconds in the tuned run. The rounding probe then implicated the convolutions too. Even with explicit heads five of six shapes missed the strict bound. This configuration remains outside the defaults.
- The optional [CUDA snapshot](../../crates/burn/src/_residual/cuda.rs) loads cuDNN 9 and cuBLAS. It requests float32 convolutions, applies the residual with the convolution scaling factors and uses one single-precision matrix product for the combined heads. The value activation runs on the host. It shares storage across shapes. If two historical capacity peaks no longer fit together, a failed growth releases the oversized allocation and retries once at the current shape. The adapter uses the [cuDNN 9 convolution API](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-cnn-library.html) exposed by `cudarc`. NVIDIA has deprecated this API. A future cuDNN major version will require an adapter update.

The following comparison uses explicit heads in Burn and highest precision in JAX. The first-call columns include shape-specific compilation or setup after constructing the models.

| Width | Boards | Burn | `cuDNN` | JAX | First Burn | First `cuDNN` | First JAX |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 0.757 | 0.216 | 0.852 | 752 | 1,134 | 1,284 |
| 16 | 32 | 0.705 | 0.221 | 0.802 | 120 | 58 | 1,569 |
| 16 | 128 | 0.815 | 0.275 | 1.182 | 249 | 3 | 6,169 |
| 64 | 1 | 1.034 | 0.329 | 0.871 | 358 | 392 | 410 |
| 64 | 32 | 1.904 | 0.406 | 0.935 | 85 | 19 | 1,583 |
| 64 | 128 | 5.165 | 0.744 | 0.886 | 81 | 11 | 6,691 |

All six shapes passed. The largest absolute error against JAX was 0.00000549 with explicit heads and 0.00000144 with cuDNN. These timings cover frozen snapshots. See [residual training](training.md) for fitting with Burn, Winograd, or cuDNN. JAX can also feed scores to another device operation without copying them to the host.

## Complete Decisions

The [Rust timer](../../crates/burn/examples/othello/decisions.rs) trains one width-16 network on the CPU with child supervision. Use the original seed pair, 128 held-out positions and three budgets. The [comparison](../../crates/bench/compare/python/burn_search.py) loads those exact weights in JAX, replays each history in [Pgx](https://github.com/sotetsuk/pgx/blob/main/pgx/othello.py), and checks every board plane, legal slot, root prior, and root value. Pgx can assign its player IDs differently. Compare values in the mover's coordinates.

### Match the Rules

A shared network and budget alone left 35 different moves at 128 visits after disabling transpositions and matching the terminal rule. The remaining difference came from using the [known range of outcomes](../../src/search/_bounds.rs) to tighten bounds and propagate proofs. Dropping the range in the adapter keeps terminal payoffs intact. Each cell below counts choices that change between two consecutive variants on the same 128 positions.

| Intervention | 8 Visits | 32 Visits | 128 Visits |
|---|---:|---:|---:|
| Graph to Tree, disable transpositions | 0 | 1 | 15 |
| Tree to Bounded, also stop on a full board or loss of all discs | 0 | 10 | 27 |
| Bounded to Pgx, also remove bounds | 0 | 5 | 35 |
| Pgx to JAX with the same standardized transform | 0 | 0 | 0 |
| Gumbel to JAX with the same range transform | 0 | 0 | 0 |
| Reconsider to JAX with the same delayed cuts | 0 | 0 | 0 |

Changing these rules also changes the number of network evaluations. At 128 visits Graph evaluated 13,045 live positions, Tree 14,170, Bounded 12,876 and Pgx 11,603. They scored 95, 95, 98, and 93 optimal moves respectively. A matching score can hide different choices. The comparisons against JAX verify the whole improved distribution and its value in a separate pass. Each of the three Rust backends agreed with JAX on all 1,152 choices across the three matching rule sets. Checking against CPU and [HW6](../../crates/bench/measurements/hardware.md) JAX gave maximum absolute differences of `0.00000304` in policy and `0.000000383` in value. The benchmark also checks legal moves and repeatability.

### Account for Mctx

Use the Gumbel transform on both sides and zero random noise. [Mctx 0.0.71](https://github.com/google-deepmind/mctx) differs in two ways that are visible with the trained priors.

1. Its [completion and scaling](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/qtransforms.py) include padding slots. An illegal action cannot win but its completed value can change the range. The effect appears after every legal action has a visit. Until then at least one unvisited legal slot carries the same completion. Change only this range in the Mctx callback.
2. Its [root rule](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/action_selection.py) selects among actions at the scheduled visit count. The default Rust and JAX searches fix the survivors at a cut. Under the count rule, an action can still enter the new set if the ranking changes during its first round. Set `planner.config.reconsider = true` in Rust and `reconsider=True` in the JAX reference to isolate this effect. The [three-action example](../../examples/accelerator/test_halving.py) has a first-place action whose second visit halves its Q. The new range reverses the order of the other two.

| Choices That Differ per 128 | 8 Visits | 32 Visits | 128 Visits |
|---|---:|---:|---:|
| Original Mctx and Gumbel | 6 | 9 | 11 |
| Restrict the range to legal actions | 6 | 4 | 1 |
| Also reconsider actions tied on visits | 0 | 0 | 0 |

The second comparison changed 0, 7, and 10 Mctx moves respectively. Effects can cancel. After both controls all 384 choices agreed between the Rust host, JAX, and Mctx on both CPU and HW6. The delayed cut changed the number of optimal moves from 76 to 77, 81 to 79, and 93 to 92. See [the finite comparison](planners.md) for a separate test of visit counts, Q, policy, and value in the device kernel.

### End-to-End Time

Use one container with four CPUs and HW6. Each number is the median milliseconds per batch after the first call. Run twelve more calls per Rust mode in rotating order. Alternate JAX and Mctx for seven more calls each on GPU and again in a CPU process. Keep the states and parameters resident for the compiled players. Return actions to the host. Rust starts fresh host trees with one visit per tree per round, encodes live leaves, uploads features and reads back scores on GPU, and also produces training targets. JAX and Mctx keep their trees on the selected device. These timings exclude training, solving, replaying histories, preparing the weights, and comparisons. Use highest matrix precision in JAX.

| Visits | Rust CPU | JAX CPU | Mctx CPU | Rust HW6 | Rust HW6 Fixed | JAX HW6 | Mctx HW6 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 12.00 | 26.54 | 24.54 | 4.71 | 4.86 | 5.36 | 4.89 |
| 32 | 40.01 | 124.04 | 175.81 | 21.43 | 17.88 | 23.85 | 26.90 |
| 128 | 155.20 | 637.08 | 2,245.72 | 104.74 | 75.90 | 112.52 | 172.15 |

Rust uses Winograd on CPU and cuDNN on GPU. The Rust and JAX columns use the matched Pgx rules and standardized transform, with 78, 82, and 93 optimal moves. The Mctx columns run its original policy with 77, 81, and 94. The first HW6 JAX call for each budget took 6.86, 2.21 and 2.31 seconds including compilation. All Rust measurements here follow a root inference. See the separate [cold measurements](#precision-on-hw6) for network setup.

### Vary the Number of Live Rows

The original snapshot kept only the last batch size. In the run above, that size changed 103 times in 129 calls at 128 visits. The evaluator alone took 73.37 ms. Padding to 128 with `with_batch_size(128)?` reduced this to 45.42 ms even though the network processed 16,512 rows. This implicated setup costs. We [separated descriptors and storage](../design/learning.md) so that changing shape does not require replacing all buffers.

Two further HW6 runs used the same training recipe on GPU. The fitted choices, visit workloads, and number of shape changes agreed. The following medians are milliseconds for 128 positions. Each row compares the Pgx rules and standardized transform with a fresh tree per decision. The JAX and Mctx columns come from the second run.

| Visits | Live Rows | Shape Changes | Last Shape | Cached Shapes | Fixed 128 | JAX | Mctx |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1,152 | 0 | 4.92 | 4.83 | 4.91 | 5.44 | 5.20 |
| 32 | 4,077 | 11 | 22.32 | 17.83 | 18.01 | 26.16 | 27.51 |
| 128 | 11,559 | 98 | 105.78 | 73.47 | 75.21 | 127.42 | 181.79 |

At 128 visits the exact-size evaluator dropped from 73.95 to 43.38 ms while the fixed-size evaluator took 46.55 and 45.00 ms. This is a comparison across processes. The small gap between fixed and cached shapes can vary. The larger change is concentrated in the dynamic evaluator. No padding or change to search allocation is required. The [recurrent driver](host.md#use-the-same-rust-evaluator) benefits from the same change.

On this GPU fit, Rust and JAX agreed on every move under matched transforms, with 77, 83, and 89 optimal moves under standardization. The original Mctx policy got 76, 81, and 92. At 128 visits it had lower mean regret, 0.461 versus 0.492. The timings alone do not rank policy quality. The CPU fit in the earlier table has different weights.

A separate HW6 training run compared the native Graph configuration on identical GPU-trained weights. At 128 visits ordinary Burn took 198.11 ms, explicit heads 215.26 ms and packed cuDNN 124.02 and 124.46 ms in the respective pairs. All 384 decisions in each comparison agreed. GPU training produced different weights from CPU training. Compare backends within each fit.

## Reproduce

Use the repository root. The first three commands train and evaluate in Rust. The two audits use the original tensor execution for both fits.

```sh
cargo run --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example othello -- --compare
cargo run --release --manifest-path crates/burn/Cargo.toml --example othello -- --audit
cargo run --release --manifest-path crates/burn/Cargo.toml --example othello -- --confirm
```

For the [individual reversals](#trace-individual-reversals), use the packed CPU evaluator. The first run prints the cut and signed terms for each regression. The second repeats the controls on eight additional fits. Compare rule and model drivers with the [recurrent benchmark](host.md#use-the-same-rust-evaluator).

```sh
export RAYON_NUM_THREADS=4
cargo build --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example othello
crates/burn/target/release/examples/othello --explain
crates/burn/target/release/examples/othello --explain-confirm
crates/burn/target/release/examples/othello --benchmark-recurrent
```

For a forward comparison with JAX install JAX and Pgx on the target device. Use four Rust threads, then repeat with one.

```sh
mkdir -p target
export RAYON_NUM_THREADS=4
cargo build --manifest-path crates/burn/Cargo.toml --release --features cpu-fast --example othello
crates/burn/target/release/examples/othello --benchmark 16 1 > target/small.json
crates/burn/target/release/examples/othello --benchmark 64 2 > target/large.json
python3 crates/bench/compare/python/burn_net.py target/small.json target/large.json
```

For the GPU, make cuBLAS and cuDNN 9 available to the dynamic loader. The regular `cuda` feature can run explicit heads without cuDNN.

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cargo build --manifest-path crates/burn/Cargo.toml --release --no-default-features --features cuda-fast,search --example othello
crates/burn/target/release/examples/othello --benchmark-reduce 16 1 > target/small.json
crates/burn/target/release/examples/othello --benchmark-reduce 64 2 > target/large.json
python3 crates/bench/compare/python/burn_net.py target/small.json target/large.json
```

To investigate the original GPU discrepancy use `--features cuda,search` and `--benchmark`, then pass `--diagnose` to the Python command. It prints the strict verdict and tests rounding hypotheses even on a failed comparison. Set `OPENBLAS_NUM_THREADS=1` to limit the NumPy reference. To repeat the tuning intervention, add `burn/fusion,burn/autotune` to the Cargo features in a separate build.

For complete decisions install `mctx==0.0.71` in the same environment. Build both packed backends together to use a single training run. With only a CPU, use `--features cpu-fast` and skip the CUDA invocation.

```sh
mkdir -p target
export PYTHONPATH=research/jax RAYON_NUM_THREADS=4 XLA_PYTHON_CLIENT_PREALLOCATE=false
cargo run --quiet --release --manifest-path crates/burn/Cargo.toml --features cpu-fast,cuda-fast --example othello -- --benchmark-search > target/search.json
JAX_PLATFORMS=cuda python3 crates/bench/compare/python/burn_search.py target/search.json --strict
JAX_PLATFORMS=cpu python3 crates/bench/compare/python/burn_search.py target/search.json --strict
```

Use `--strict` to require identical recommendations across Rust backends and against JAX under matched rules, with absolute target error at most `0.00002`. The same check requires agreement on moves with Mctx after matching the range and visit schedule. The comparison with unmodified Mctx reports differences. The two interventions run outside the timers. The `changed` column compares Graph against Tree, Tree against Bounded, Bounded against Pgx, Pgx against JAX, Gumbel against Mctx, and Reconsider against Mctx with legal ranges.

### Check Exports with NumPy

The same files support an independent CPU check with NumPy alone. [`burn_net.py`](../../crates/bench/compare/python/burn_net.py) applies the exported filters and heads directly. [`burn_search.py`](../../crates/bench/compare/python/burn_search.py) reconstructs the boards from the move histories, verifies the feature planes and legal slots, compares the initial predictions, and grades the exported search recommendations against the supplied solver labels. The full JAX comparison above also runs a separate search and checks its targets. The NumPy check does not supply independent search outcomes.

```sh
python3 crates/bench/compare/python/burn_net.py --backend numpy target/small.json target/large.json
python3 crates/bench/compare/python/burn_search.py --backend numpy --strict target/search.json
PYTHONPATH=crates/bench/compare/python python3 -m unittest discover -s crates/bench/compare/tests
```
