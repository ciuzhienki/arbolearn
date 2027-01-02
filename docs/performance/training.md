# Train and Replay the Same Search Policy

A narrow residual network trained on child positions found 167 optimal moves in 256 decisions at eight visits. At 128 visits it found 160. A wider network trained for longer on the same positions went from 180 to 191. Keep the weights fixed when diagnosing search. Keep the batches fixed when comparing trainers.

[Board symmetries and checkpoint averages](symmetry.md) compare the same 139 optimizer updates with different inputs or different exported weights. The measurements include policy loss on solved roots and value error on their legal children.

## Reproduce the Experiment

Use a release build from the repository root. The [generator](../../crates/bench/compare/src) solves Othello positions with 14 empty squares. The [Rust trainer](../../crates/burn/examples/othello/training.rs) checks each history and the complete list of legal actions. Reserve the last 256 positions. Reject duplicates and overlap between the two sides of the split, including their children. The remaining 744 training roots have 6,643 actions in this run.

```sh
cargo run --release --manifest-path crates/bench/compare/Cargo.toml -- positions archives/lab/othello/positions 1000
cargo build --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example othello
runner=crates/burn/target/release/examples/othello
work=$(mktemp -d archives/lab/othello/training.XXXXXXXX)
cases=archives/lab/othello/positions/endgames-14.json
export RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
"$runner" --benchmark-packed "$cases" 256 16 1 2 children 6 >"$work/fit.json"
"$runner" --replay-training "$work/fit.json"
"$runner" --audit-training "$work/fit.json"
```

After the path, supply the holdout count, width, number of residual blocks, epochs, value source, and warm repetitions. Train the policy to share probability equally among optimal moves. For `roots` the value head learns the best outcome on those same boards. For `children` it learns the outcome of a separate sample of moves, from the next player's perspective on the resulting boards. Passes occupy slot 64.

By default, initialization and shuffling each start from seed 2026. The policy and value shuffles share a random stream unless you supply `--shuffle-seed N` to [separate the streams](training/records.md#validate-the-recorded-batches). Append `--init-seed N` after the optional math setting to vary only the initial weights. The record saves `init_seed`. A replay reads the actual weights, so older records continue to work. Draw without replacement until a pool runs out, then shuffle again. A batch can cross the boundary. Each step uses 32 policy labels and 32 values. Drop the last incomplete batch once. Two epochs give 46 Adam steps, six give 139. The learning rate is 0.001 and epsilon is 0.00001.

The JSON record holds the positions, encoded rows, value labels, batch indices, initial weights, a separate one-step fit, losses before each update, final weights, and timings. Use `--benchmark-training` in place of `--benchmark-packed` to train with the standard Burn learner. Use `--profile-training` for an interleaved timing comparison. The [packed schedule](../../crates/burn/src/planning/_distillation.rs) is for independent fits. Use [the regular learner](../design/learning.md#neural-networks) to resume an optimizer or accept new batches as you play.

### Fit Once and Search in Memory

For a policy comparison without a training record, use the same corpus and binary. [`--fit-search`](../../crates/burn/examples/othello/training/search.rs) fits one teacher, freezes it and scores the same test positions at every setting.

```sh
"$runner" --fit-search cpu "$cases" 256 16 1 2 children \
  --batches 128 --budgets 8,16 --deep-budget 32 --depths 1,0 --repeat 3

python3 -S crates/bench/compare/python/neural_bench.py cpu archives/lab/othello/positions \
  --backend native --runner "$runner" --holdout 256 --width 16 --blocks 1 \
  --epochs 2 --value-source children --batches 128 --budget 8 \
  --deep-budget 32 --max-depth 1 --max-depth 0 --repeat 3
```

Each batch size must divide the holdout count. Depth zero allows the full search. The extra budget applies only at the largest batch size. The Python driver takes one regular budget. Add `--distill` immediately after `children` in the Rust command to fit students at each regular budget and depth before the test sweep. Each student starts with a fresh optimizer. The program releases the training games and batches before measuring search. It reports the time to fit separately.

For CUDA, build the example with `--no-default-features --features search,cuda-fast` and use `gpu`. On [HW5](../../crates/bench/measurements/hardware.md), the direct policy selected 165 optimal actions out of 256. At depth one, 8 and 16 visits gave 168 and 169. A separate run with `--sweep-training` on the recorded weights gave identical counts, regret, and inference workloads. Use the same record to compare implementations when exact weights matter. The JAX driver uses a separate fit.

### Refit in Rust

To repeat a fit with no Python dependencies, pass the record to [`--refit-training`](../../crates/burn/examples/othello/training/refit.rs). It rebuilds the training inputs from the recorded positions and checks both batch schedules, the optimizer settings, and the encoded features and labels. The fit starts from the supplied initial weights with fresh optimizer state. Compare the first update, every loss, and the final parameters before [testing the policy](#separate-depth-from-visits).

```sh
"$runner" --refit-training "$work/fit.json" --backend packed --require-exact >"$work/checked.json"
"$runner" --refit-training "$work/fit.json" --backend burn --repeat 2 >"$work/other.json"
"$runner" --replay-training "$work/fit.json" "$work/other.json"
```

The default follows the recorded trainer. Older records without a trainer use `burn`. A packed record uses the available fast backend, falling back to Burn when neither is built. CUDA follows the recorded math mode or uses `fma` if omitted. Override it with `--math fma`, `tf32`, `fma-auto`, or `tf32-auto`. The last warm fit supplies the output weights. `--repeat` defaults to one. Standard error reports maximum absolute differences and counts by bit pattern, including signed zero. `--require-exact` checks the separate first update and compares the loss sequence and final weights on every trial, including the cold one. It fails before printing weights if any bit differs. Use separate paths for input and output because shell redirection truncates the destination before the program starts.

The Python driver can also invoke the same binary using only the standard library.

```sh
python3 -S crates/bench/compare/training/replay.py "$work/fit.json" --device rust \
  --runner "$runner" --require-exact --export "$work/checked.json"
```

For both value sources the width 16 tests reproduced all 46 losses and all 72,480 parameters at the first and final updates. Each run used its original backend, either CPU Winograd, [HW6](../../crates/bench/measurements/hardware.md) FMA, or HW6 with TF32 enabled. Changing one recorded parameter by 0.5 produced one mismatch at `final[5]`. For comparisons across backends, omit `--require-exact` and also measure the actions. Equality on one machine does not imply equality across builds or devices.

A separate HW5 run with CUDA 13 checked the cold fit and two warm fits for each of three records. FMA covered both value sources and the `tf32` option covered child supervision. Each record reproduced all weights and losses exactly. Changing `final[5]` by 0.5 caused all three checks to fail before returning weights. The option permits reduced precision on supporting hardware. Its presence in a record does not establish which instructions ran.

### Memory for a Training Record

The [memory comparison](training/records.md#memory-for-a-training-record) measures the complete Rust process on Arm and HW5. The reader can skip unused arrays during search. A refit checks the binary features as it reads them.

### Check a Record Independently

Use the [batch checks](training/records.md#validate-the-recorded-batches) to distinguish an invalid record from differences in arithmetic. The [NumPy check and optional JAX refit](training/records.md#check-a-record-independently) also grade the held-out decisions. To solve the holdout positions and verify their labels, run `--audit-training` in Rust.

```sh
export PYTHONPATH=crates/bench/compare/python
python3 crates/bench/compare/training/replay.py "$work/fit.json" --device numpy
```

## Separate Depth from Visits

```sh
"$runner" --sweep-training "$work/fit.json" --depths 1,2,3,4,6,0 --budgets 8,32,128 --batches 64,256 --repeat 3
"$runner" --distill-training "$work/fit.json" 32 --max-depth 2
"$runner" --distill-training "$work/fit.json" 32
```

Each command also accepts an imported parameter vector before the flags. The [sweep](../../crates/burn/examples/othello/decisions/sweep.rs) uses [the same planner](../design/planning.md#use-rules-as-a-recurrent-model) at every depth. A positive limit stops after that many simulated steps and uses the model value. Zero lets the game run to termination. The batch size must divide the holdout size. For each batch size and depth the first budget compares with the direct policy. Each later budget compares with the preceding one in command order. Repetitions check both the moves and the inference workload.

These are optimal choices out of 256 on four CPU workers with the 16-channel, one-block, two-epoch fit. Changing the batch size between 64 and 256 preserved the choices. Regret sums the difference between the best outcome and the chosen one in units of one draw. A win turned into a loss costs two.

| Value Source | Depth | 8 Visits | 32 Visits | 128 Visits | Total Regret at 128 |
|---|---:|---:|---:|---:|---:|
| Children | 1 | 168 | 165 | 165 | 151 |
| Children | 2 | 167 | 161 | 166 | 151 |
| Children | 3 | 167 | 163 | 161 | 156 |
| Children | 4 | 167 | 162 | 163 | 150 |
| Children | 6 | 167 | 161 | 161 | 158 |
| Children | Full | 167 | 161 | 160 | 160 |
| Roots | 1 | 157 | 157 | 157 | 163 |
| Roots | 2 | 157 | 157 | 157 | 163 |
| Roots | 3 | 157 | 155 | 155 | 171 |
| Roots | 4 | 157 | 151 | 144 | 192 |
| Roots | 6 | 157 | 151 | 127 | 221 |
| Roots | Full | 157 | 151 | 130 | 217 |

Depth two kept the root-trained model at its direct score. That same limit lost ground on the child-trained model at 32 visits. At depth one the latter still lost three optimal choices as the budget increased. More visits can change which actions survive and how scores are normalized even when the evaluator sees no deeper states. Use a validation split to choose a limit before measuring on fresh positions.

### Trace the Lost Games

The [audit](../../crates/burn/examples/othello/decisions/explain.rs) solves the holdout moves again and checks each visited root edge against its [value decomposition](distill.md). It reruns the search from scratch with the same budget, changing just the priors, just the critic, or both. The following counts use the full game.

| Value Source | Visits | Better / Worse | Optimal | Flat Priors | Exact Values | Both |
|---|---:|---:|---:|---:|---:|---:|
| Children | 8 | n/a | 167 | 150 | 243 | 246 |
| Children | 32 | 11 / 16 | 161 | 133 | 250 | 255 |
| Children | 128 | 20 / 21 | 160 | 133 | 252 | 253 |
| Roots | 8 | n/a | 157 | 111 | 244 | 246 |
| Roots | 32 | 7 / 15 | 151 | 84 | 245 | 255 |
| Roots | 128 | 15 / 35 | 130 | 71 | 252 | 253 |

Better and worse compare solved outcomes with the preceding budget. Across the two fits and two increases there were 87 regressions. A position may contribute more than once. On every regression the exact critic with the original priors recovered at least the earlier outcome. Uniform priors with the learned critic did so 21 times. The old choice was cut before the last round in 18 regressions. Changing the critic also changes the tree. This control establishes that the errors are avoidable on these cases. It gives no general monotonicity guarantee.

For example, in holdout row 250 of the root-trained fit, action 24 wins. At 32 visits it got 13 visits and Q was +0.38839. At 128 visits it got seven visits before the cut from six moves to three. Its Q had fallen to −0.13363. Action 48 loses. Its Q rose from −0.97605 on a single visit to +0.44338 over 43 visits. Start at its solved value of −1, add +0.97827 from leaf prediction errors and +0.46512 from the opponent's suboptimal moves. Own move errors contributed zero. The planner preferred the losing move. The two budgets use different allocation schedules.

### Teach a Second Network

[Distillation](../../crates/burn/examples/othello/training/students.rs) checks the recorded Adam settings and regenerates the batch indices. Replace only the policy labels. The same tree supplies improved probabilities and visit counts. Train five students from seeds 2026 through 2030 per row. Use the same horizon for teaching and evaluation. These means use the child-trained teacher above, 32 visits, and four CPU workers.

| Policy | Direct at Depth 2 Training | Search at Depth 2 | Direct after Full Training | Full Search |
|---|---:|---:|---:|---:|
| Standardized improved | 165.4 | 171.8 | 164.6 | 168.4 |
| Standardized visits | 150.6 | 160.0 | 149.8 | 159.0 |
| Gumbel improved | 165.0 | 170.2 | 165.0 | 168.0 |
| Gumbel visits | 153.2 | 164.8 | 152.8 | 160.4 |

Improved probabilities beat visit counts in these paired fits. The two search columns also vary the evaluation depth. See the [crossed teacher and student budgets](distill.md) for an experiment that separates those effects.

## Time a Complete Fit

The table below gives median milliseconds per fit over six warm repetitions after a cold run. The packed trainers include resetting Adam, loading the initial weights and reading back the final weights and losses. They report preparation separately. The JAX 0.12.1 clock starts with synchronized inputs and a fresh optimizer already on the device. It stops at synchronization before the final host copy. The first JAX fit includes compilation. None of the times include solving or grading positions.

On a four-CPU worker, running one compiled JAX step at a time was faster than compiling the whole loop with `lax.scan`. Reading the loss after every step added little on this CPU. The Rust [Winograd implementation](../../crates/burn/src/_residual/cpu) processes small groups of boards together and reuses the transformed filters within a step.

| Width / Blocks | Labels | Preparation | Rust | JAX Scan | JAX Step | JAX with Reads |
|---|---|---:|---:|---:|---:|---:|
| 16 / 1 | Children | 3.66 | 113.49 | 399.47 | 185.49 | 189.73 |
| 16 / 1 | Roots | 2.23 | 80.98 | 251.43 | 132.62 | 141.39 |
| 32 / 2 | Children | 3.94 | 342.49 | 2267.45 | 432.64 | 437.52 |

All three runs used two epochs. At width 16 both fits chose identical moves on all 256 positions directly and with each search budget. At width 32 both direct policies found 172 optimal moves but matched on only 254 decisions. At 128 visits the Rust fit found 169 and the JAX fit 166, with 227 identical moves.

### Recheck the Short Fits on x86

The [EPYC comparison](training/cpu.md#recheck-the-short-fits-on-x86) changes the order of the trainers and the number of warm repeats. On shared CPUs a single short run gave a poor estimate of the slowest calls.

### Check Rounding and Latency on Arm

The [Arm tests](training/cpu.md#check-rounding-and-latency-on-arm) compare general and specialized matrix products on one pinned core. They check the bit pattern of every exported parameter before comparing times.

### Spend the Arm Speedup on More Training

The [longer Rust fit](training/cpu.md#spend-the-arm-speedup-on-more-training) uses alternating board views. The root and child experiments give different results for value error. Keep the same solved labels for grading both recipes.

### Repeat the Arm Comparison on New Fits

A [fresh comparison](training/cpu.md#repeat-the-arm-comparison-on-new-fits) checks the choices made on the development data. The longer fit improved the means, but individual comparisons still favored JAX. The report includes the slow runs.

### Trace Rounding across an Equal Number of Updates

With [equal schedules](training/cpu.md#trace-rounding-across-an-equal-number-of-updates), compare the two loss curves at the same update. An optimizer change that reduced the difference between the curves failed to improve the final policy consistently.

### Extend the Same Arm Schedule on New Positions

In the [extended runs](training/cpu.md#extend-the-same-arm-schedule-on-new-positions), the Rust and JAX fits share their initial batches and views. The longer fit also changes the objective. Measure the effect on independent panels as well as the original holdout.

### Skip Zero Policy Derivatives on Arm

The [sparse backward pass](training/cpu.md#skip-zero-policy-derivatives-on-arm) skips rows with zero derivative while retaining the order of the contributing terms. The dense and sparse paths produced identical losses and weights in every tested pair.

### Compare Local Policy Adjustments

The [policy adjustment](training/cpu.md#compare-local-policy-adjustments) scales the influence of nearby features at export. The paired experiment applies the same transformation to both sets of weights and checks policy loss and search regret separately.

### Compare Training Recipes on New Data

The [recipe comparison](training/cpu.md#compare-training-recipes-on-new-data) allows each trainer its own learning schedule within a time budget. The measurements include checkpoint export. They compare the combined effect of several changes.

### Score Paired Checkpoints in Rust

Use [`--paired-quality`](training/cpu.md#score-paired-checkpoints-in-rust) with a manifest of saved weights. The same Rust planner grades every checkpoint. The report averages repetitions within each panel before comparing independent fits.

## Control GPU Rounding

Build with cuDNN 9, cuBLAS, and NVRTC. Omit `cpu-fast` when selecting CUDA. Supply the convolution mode after the repeat count. The [CUDA trainer](../../crates/burn/src/_residual/cuda/training.rs) records one complete update in a graph and advances its batch index on the device.

```sh
cargo build --release --manifest-path crates/burn/Cargo.toml --no-default-features --features cuda-fast,search --example othello
"$runner" --benchmark-packed "$cases" 256 64 2 6 children 6 fma >"$work/gpu-fit.json"
"$runner" --benchmark-packed "$cases" 256 64 2 6 children 6 tf32 >"$work/fast.json"
python3 crates/bench/compare/training/replay.py "$work/gpu-fit.json" --device gpu --profile --export "$work/fitted.json"
"$runner" --replay-training "$work/gpu-fit.json" "$work/fitted.json"
```

The default `fma` uses float32 fused multiply-add. The `tf32` option allows cuDNN to select TensorFloat-32 products for convolutions. It may still choose float32. See [NVIDIA's math types](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.26.1/api/cudnn-graph-library.html). Both modes fix the backward data and filter algorithms. The `-auto` suffix allows the library to choose, including algorithms with atomic additions whose order can change. See [NVIDIA's reproducibility notes](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/developer/misc.html).

On HW6, running the whole JAX loop with `lax.scan` beat individual JAX calls, reversing the CPU ordering. The 16-channel cases have 46 updates. The 64-channel case has 139. The following baseline used cuDNN for all convolutions, including filter gradients. Times are warm medians in milliseconds. The current default uses the [tiled gradient](#keep-a-fixed-reduction-order) for these FMA shapes.

| Width / Blocks | Labels | FMA | FMA Auto | TF32 | TF32 Auto | JAX Scan | JAX Step | JAX with Reads |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16 / 1 | Children | 14.57 | 6.94 | 14.53 | 6.94 | 14.43 | 31.38 | 51.03 |
| 16 / 1 | Roots | 8.84 | 5.89 | 8.37 | 6.07 | 6.47 | 24.93 | 43.86 |
| 64 / 2 | Children | 206.68 | 142.60 | 90.46 | 90.28 | 116.37 | 185.25 | 249.12 |

Preparing the fixed FMA graph took 609, 610, and 785 ms respectively. The first subsequent fits took 15.05, 9.94 and 210.09 ms. The first JAX fits took 2372, 2221, and 2691 ms. A separate comparison using automatic FMA kernels put the child fits at 22.67 and 141.44 ms without graph capture, 6.93 and 139.91 ms with it. Graph replay mattered most for the smaller network.

For each mode, `repeat_weights_max_spread` compares every final parameter with the same parameter on the cold run. On this device the fixed algorithms gave zero spread across all three shapes. The 64-channel automatic FMA mode reached 0.054. JAX with default precision reached 0.000281 and 0.00117 on the two narrow shapes and zero on the wide one. A seed alone cannot fix the order of parallel sums.

At width 64, the original fixed cuDNN FMA fit chose 171 optimal moves directly and 191 after 128 visits. Allowing TF32 gave 164 and 196. The default JAX fit gave 161 and 194. Only 200 of its 256 search choices matched the fixed FMA fit. Raising JAX precision reduced the largest difference from FMA on the first update from 0.00196 to 0.000000555. The final difference was still 0.0449, and repeated high-precision JAX fits differed by up to 0.0490. The results describe this board size, software stack, and device. They do not establish an ordering across tasks or hardware.

### Keep a Fixed Reduction Order

To separate the two backward passes, vary only the algorithm for the input gradient or only the algorithm for the filter gradient. For the 16-channel child fit the fixed baseline took 14.67 ms. Allowing the library to select the input gradient took 14.74 ms, the filter gradient 6.94 ms, and both 6.96 ms. At width 64 the times were 206.53, 206.47, 145.10 and 145.20 ms. The library kept backward data algorithm 1. It replaced filter algorithm 1 with algorithm 0, which can accumulate products in different orders.

The [tiled kernel](../../crates/burn/src/_residual/cuda/training/filter.cu) sums one filter tap on one grid at a time. A second pass sums these partials in a fixed order across the batch. Read `filter_gradient` in the record or `CudaDistillation::uses_tiled_gradients` in Rust. Other shapes, automatic selection, and TF32 use cuDNN. These results use six warm fits with the same starting weights and zero initial optimizer moments. All timings are in milliseconds.

| Width / Blocks | Labels | Preparation | First Fit | Tiled FMA | Auto FMA | Largest Auto Spread |
|---|---|---:|---:|---:|---:|---:|
| 16 / 1 | Children | 706 | 8.72 | 6.76 | 6.96 | 1.19e-7 |
| 16 / 1 | Roots | 835 | 6.73 | 5.67 | 5.86 | 6.71e-8 |
| 32 / 2 | Children | 861 | 20.15 | 18.14 | 18.28 | 0.00103 |
| 64 / 2 | Children | 868 | 139.84 | 143.87 | 144.36 | 0.05558 |

For fixed FMA the dispatch covers boards with 4 to 12 rows and 4 to 12 columns, 1 to 8 input planes, widths of 16, 32, or 64, and 8 to 128 encoded boards per step. Separate value boards count toward the limit. In a second HW6 run we alternated the tiled and fixed cuDNN filter gradients across 13 synthetic shapes with one block and 24 steps. On a 6 by 7 board with two planes, width 32, and 64 boards, the tiled fit took 4.49 ms and the library took 9.50 ms. With 8 boards of size 4 by 4, one plane and width 16, the gap narrowed to 2.03 versus 2.07 ms.

Every tiled run reproduced its own final weights exactly on this HW6. Changing the reduction order can still change the learned policy. The 64-channel fit made 167, 180, 188 and 193 optimal choices at budgets 0, 8, 32, and 128. TF32 took 90.34 ms in the same comparison. Choose precision and validate the resulting decisions before choosing a backend.

In a separate paired run at width 64, JAX with `--precision highest` took 122.51 ms, ahead of tiled FMA at 141.11 ms. JAX took 154.09 ms when stepping from Python and 238.42 ms with a loss read per step. The maximum difference between backends after one update was 0.000000656. Repeating JAX alone changed final weights by up to 0.0561. At 128 visits one JAX fit found 199 optimal moves, agreeing with the tiled fit on 203 of 256 actions. Keep the independent JAX comparison when studying longer fits or different accelerator kernels.

### Measure the Convolution Algorithm on HW5

For new 8×8 experiments start with [the board plan](training/board.md). It combines the width 16 hidden layers into fewer kernels and uses [row reductions](training/rows.md) for the stem at widths 32 and 64. The following measurements explain why the choice depends on width.

On HW5, profiling the 64-channel fit with Nsight Systems put about 31% of CUDA kernel time in the hidden filter gradient, 9% in merging partial sums, and 28% in the input gradient. The JAX run used non-fused Winograd kernels in all three convolution passes. Two interventions let us check these costs separately.

1. Keep the default FMA reduction order. At width 64, a warp now computes eight output channels for a tap. Each of eight partial sums visits boards `i, i + 8, …` in the old order. For 64 boards, the hidden gradient scratch drops from 9 MiB to 1.125 MiB. The allocator uses the larger of the stem and hidden requirements. Refitting the old record took 222.93 and 222.89 ms in two runs, down from 274.42 ms. `--require-exact` found no changes among the 139 losses or the 418,944 parameters after the first and last updates.
2. Choose `Distillation::prepare_cuda_winograd(ordinal)` explicitly. The [convolution schedule](../../crates/burn/src/_residual/cuda/training/convolution.rs) uses [cuDNN Winograd transforms](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.21.0/api/cudnn-cnn-library.html) on the residual layers. It keeps channels contiguous in NCHW order and uses OIHW filters. The [input and readout conversion](../../crates/burn/src/_residual/cuda/training/data.rs) preserves the external parameter order. This mode uses single precision, can change rounding, and can require more cuDNN workspace. Unsupported setups return an error during preparation.

Build the CUDA example as above. Use the same 1,000 solved positions and 256 held-out decisions. The Rust commands require no Python. The last two compare a second fit using JAX 0.12.2 with high precision.

```sh
"$runner" --benchmark-packed "$cases" 256 64 2 6 children 8 winograd >"$work/winograd.json"
"$runner" --refit-training "$work/winograd.json" --math winograd --require-exact --repeat 8
"$runner" --refit-training "$work/winograd.json" --math fma --repeat 8
python3 crates/bench/compare/training/replay.py "$work/winograd.json" --device gpu --precision highest --export "$work/jax.json"
"$runner" --replay-training "$work/winograd.json" "$work/jax.json"
```

Warm medians in milliseconds on HW5 with two residual blocks. For the first two columns we refit a fixed record with eight timed repetitions, then repeated the comparison in reverse order. The last two columns are a separate paired run. The JAX trainer imports the Winograd record's weights, labels, batch indices, and optimizer settings. All fits include Adam and reporting the losses and final weights. Preparation and compilation are separate.

| Width | Value Labels | Updates | FMA Runs | Winograd Runs | Winograd Paired | JAX Paired |
|---:|---|---:|---:|---:|---:|---:|
| 16 | Children | 69 | 29.05 / 29.13 | 46.16 / 47.14 | 45.83 | 34.41 |
| 32 | Children | 69 | 43.37 / 43.67 | 41.29 / 40.14 | 42.89 | 48.22 |
| 64 | Roots | 69 | 62.90 / 64.50 | 47.51 / 47.70 | 47.39 | 47.93 |
| 64 | Children | 139 | 226.33 / 228.33 | 150.01 / 149.75 | 148.25 | 167.79 |

The 69-update cases used three epochs. The 139-update case used six. At width 16 the simpler FMA schedule won. At width 64 with child labels, Winograd took 11.6% less time than JAX in the paired run. Repeated Winograd fits on this machine gave identical weights. Repeated JAX fits changed a final weight by up to 0.05862. For seed 2026 both fits made 169 optimal direct choices but agreed on only 236 actions. At 8, 32, and 128 visits the Winograd fit made 180, 192, and 194 optimal choices. The JAX fit made 182, 188, and 198. Measure action quality across initializations before selecting a backend.

### Reuse the Gradient Storage

The [packed trainer](../../crates/burn/src/_residual/cuda/training.rs) traverses the layers in reverse order. Once every consumer has read an activation, the ReLU derivative can replace it. The skip connection reads that derivative two layers later. One separate grid now carries the input gradient across all convolutions. The number of such grids fell from five to one for two blocks. At 64 channels on an 8 × 8 board this saves 2 MiB per 32 boards or 4 MiB with a separate batch for value labels. The cuDNN workspace and optimizer moments are unchanged.

The [gradient test](../../crates/burn/src/_residual/cuda/training/tests.rs) compares every filter and the combined head with Burn automatic differentiation before Adam rescales them. It covers two skip connections, masked actions, nonuniform features, and both memory layouts. On HW5 all four 64-channel Winograd records below reproduced every recorded loss and all 418,944 final weights exactly. The changes in time were small. Each cell gives two warm medians in milliseconds, with the two versions run in opposite orders for 13 trials including warmup.

| Value Labels | Epochs | Separate Grids | Shared Grid |
|---|---:|---:|---:|
| Roots | 3 | 46.64 / 46.81 | 46.58 / 46.42 |
| Roots | 6 | 94.44 / 93.13 | 95.12 / 94.55 |
| Children | 3 | 74.61 / 74.90 | 74.68 / 74.96 |
| Children | 6 | 148.16 / 150.70 | 148.66 / 150.27 |

For fixed FMA, extending the eight partial sums to narrower layers also reproduced the recorded weights. At width 32 the original schedule took 43.62 and 43.23 ms around the candidate trials, which took 44.75 to 45.13 ms. At width 16 the best candidate took 28.47 ms against 28.93 and 28.94 ms. Grouping the stem too increased this to 30.36 ms. Only the wide hidden layers use the grouped reduction.

### Separate the Value Samples from Training Time

A comparison of root labels at three epochs and child labels at six changes two things at once. Cross both factors, keeping the same policy schedule, two blocks, 64 channels, holdout, and initial weights within each pair. The [training schedule](../../crates/burn/examples/othello/training.rs) gives 69 updates for three epochs and 139 for six. With child labels, one update uses a second batch of boards for the value loss. Equal update counts still involve different work.

```sh
for seed in 2026 2027 2028 2029 2030 2031; do
  for epochs in 3 6; do
    for source in roots children; do
      file="fit-$source-$epochs-$seed"
      "$runner" --benchmark-packed "$cases" 256 64 2 "$epochs" "$source" \
        5 winograd --init-seed "$seed" >"$file.json"
      "$runner" --replay-training "$file.json"
    done
  done
done
```

Use the optional replay command above to supply a second fit. Each cell gives the Rust result followed by the JAX result. Times are medians in milliseconds over six warm medians on HW5. Scores are mean optimal choices out of 256, with the same Rust inference and search for both sets of weights. Regret is the mean loss per position in units of one draw.

| Value Labels | Epochs | Fit Time | Direct | 8 Visits | 32 Visits | 128 Visits | Regret at 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Roots | 3 | 50.8 / 51.2 | 156.7 / 157.0 | 156.7 / 156.8 | 149.0 / 149.8 | 131.5 / 130.5 | 0.854 / 0.862 |
| Roots | 6 | 93.4 / 89.9 | 161.3 / 161.2 | 161.2 / 161.2 | 155.5 / 153.7 | 141.2 / 138.8 | 0.788 / 0.805 |
| Children | 3 | 75.0 / 81.6 | 159.3 / 158.7 | 179.5 / 179.8 | 184.2 / 183.5 | 188.0 / 189.2 | 0.439 / 0.433 |
| Children | 6 | 149.3 / 166.0 | 160.0 / 160.8 | 175.5 / 173.5 | 183.8 / 182.8 | 191.8 / 191.5 | 0.418 / 0.415 |

**The source of the value labels changed the direction of the budget effect.** At 128 visits every root-trained fit lost 9 to 31 optimal choices relative to its own direct policy. Every child-trained fit gained 20 to 44. More epochs helped the root-trained fits on average but did not reverse their loss. A root here must have at least two distinct solved outcomes. Its best action can draw or win, so the mover never sees a losing root label. A search soon visits positions where the mover loses even with optimal play. Training on those children changes both the label distribution and the positions being evaluated.

Across the 24 pairs Rust took less than 95% of the JAX time on 15, and JAX took less than 95% of the Rust time on two. Seven were within the threshold. For optimal choices at 128 visits JAX led 11 times, Rust 10 times, and three pairs tied. Changing a training backend can change move quality in either direction. These tests vary initialization on one fixed split. They do not establish an advantage on new game distributions.

### Check Which Leaves Change the Move

The 744 training roots had 691 winning labels, 53 draws, and no losses for the mover. The 6,643 child positions had 3,309 winning labels, 430 draws, and 2,904 losses. Use initialization 2026 from the grid to separate coverage from search depth.

```sh
for fit in fit-{roots,children}-{3,6}-2026.json; do
  "$runner" --sweep-training "$fit" --depths 1,2,3,0 \
    --budgets 8,32,128 --batches 256 --repeat 1
  "$runner" --audit-training "$fit"
done
```

Optimal actions out of 256 at 128 visits, with the original weights and priors.

| Value Labels | Epochs | Depth 1 | Depth 2 | Depth 3 | Unlimited |
|---|---:|---:|---:|---:|---:|
| Roots | 3 | 160 | 160 | 152 | 138 |
| Roots | 6 | 167 | 167 | 160 | 136 |
| Children | 3 | 181 | 187 | 177 | 180 |
| Children | 6 | 182 | 185 | 189 | 194 |

A depth limit of two protected both root-trained policies. It also cost the six-epoch child-trained model nine optimal moves. The three-epoch child-trained model beat its direct policy at 128 visits but dropped from 186 to 180 between 32 and 128. In that last interval 16 choices gained and 23 lost outcome value. Gains and losses include changes between two suboptimal moves.

The [audit](../../crates/burn/examples/othello/decisions/explain.rs) checks the held-out outcomes by solving the game again. For the six-epoch root fit, replacing the priors by uniform weights at 128 visits reduced the score from 136 to 66. Replacing the leaf predictions by exact game values with the original priors raised it to 245. The same intervention raised the three-epoch child fit from 180 to 252. These runs change the tree. Even with uniform priors and perfect leaf values, halving picked 255 optimal moves at 32 visits and 253 at 128.

### Isolate Two Losses with Exact Leaves

Use the [frontier check](../../crates/burn/examples/othello/decisions/explain/frontier.rs) in the audit above. It treats the exact score as an ordinary estimate. A solver proof would stop the search early. The experiment uses the standardized transform, uniform priors, zero noise and one completed visit at a time. The two budgets start independent trees.

At 32 and 128 visits every root had a visit to at least one optimal action. Two draws became losses.

| Holdout Row | Draw | Loss | At 128 Visits |
|---|---:|---:|---|
| 146 | 58 | 14 | After nine visits per candidate, two of five survived. Action 14 had Q = 0. Actions 6 and 58 tied at −1/9 and action 6 came first. Action 14 finished with Q = −23/43, below the eliminated draw. |
| 223 | 24 | 15 | Both finalists had 43 visits. The loss scored 9/43 and the draw 4/43. At the losing move, mistakes by the opponent added 65/43 and mistakes by the mover cost 13/43 on top of −1. |

Taking the highest final mean over every visited move can avoid the cut in the first case. It cannot fix the ordering of the finalists in the second. All the leaf prediction errors were zero. A visit mean includes the exploratory decisions of both players.

Read the same trees again with greedy interior decisions. With just the visited replies this selected 202 optimal moves at each budget. Let each player keep a better prediction at an incomplete decision, then select the best visited root action. This recovered all 2,235 solved root action values and all 256 optimal choices at both budgets. For deterministic two-player zero-sum games this follows by induction. At a complete node the best reply gives the exact value. At an incomplete node the best visited reply cannot improve on the true optimum, which the exact prediction supplies. A root with no optimal move visited still lacks that option.

The argument needs accurate predictions. At 128 visits this second read reduced optimal moves from 136 to 116 for the six-epoch root fit. For the six-epoch child fit it reduced them from 194 to 182. With three epochs of child labels the same change improved the count from 180 to 188. Keep the default recommendation when there is no evidence for changing it. The two histories run as a small Rust regression test without model weights or a GPU.

```sh
cargo test --release --manifest-path crates/burn/Cargo.toml --features cpu-fast \
  --example othello solved_leaves
```

## Compare Readouts on the Same Tree

Replay the 48 fits above. Use the optional second weights argument for each JAX fit. The search code, legal actions, solved labels and seeds are the same for both trainers. The [comparison](../../crates/burn/examples/othello/decisions/explain/readouts.rs) searches once per position and budget, then reads each tree eight ways. Each choice is fixed before looking up its outcome.

```sh
cargo run --release --manifest-path crates/bench/compare/Cargo.toml -- positions "$work/independent" 1024 98371
fit=fit-children-6-2026.json
"$runner" --sweep-training "$fit" --readouts --budgets 8,16,32,64,128,256
"$runner" --sweep-training "$fit" --positions "$work/independent/endgames-14.json" \
  --readouts --budgets 8,16,32,64,128,256
```

- **Played** uses the original recommendation. **Prior** chooses by prior among available visited actions.
- **Keep** uses `TreePolicy::PREDICTED`. At a partially covered decision, the mover may keep the prediction when it exceeds the best backed-up estimate.
- **Keep + prior** uses the same interior values but selects by [prior times exponential Q](../design/equivalence.md#use-the-prior-after-search), with inverse temperature 10. **Half + prior** uses an interior visit average and trace decay 0.5 with inverse temperature 20. These parameters were explored on the original 256 holdout positions.

Each cell is the mean count of optimal actions over 24 fits, pooling both epoch counts and both trainers. Regret is the mean difference between the best and selected outcomes at 256 visits. The original holdout was used to explore the rules. The second set uses a new seed and excludes observations shared with either split of the record, including one-step successors, rotations, and reflections.

| Positions | Value Labels | Readout | 8 | 16 | 32 | 64 | 128 | 256 | Regret |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 256 | Roots | Played | 159.0 | 159.0 | 152.0 | 141.6 | 135.5 | 129.9 | 0.865 |
| 256 | Roots | Keep + Prior | 159.2 | 159.6 | 162.7 | 163.0 | 161.0 | 159.0 | 0.647 |
| 256 | Children | Played | 177.1 | 178.7 | 183.6 | 186.8 | 190.1 | 192.0 | 0.414 |
| 256 | Children | Keep + Prior | 179.8 | 171.1 | 179.0 | 184.8 | 186.3 | 191.0 | 0.416 |
| 1,024 | Roots | Played | 687.9 | 681.0 | 643.2 | 614.8 | 585.4 | 569.8 | 0.786 |
| 1,024 | Roots | Prior | 687.7 | 687.7 | 687.7 | 687.7 | 687.7 | 687.7 | 0.566 |
| 1,024 | Roots | Keep + Prior | 687.8 | 691.3 | 692.7 | 684.3 | 679.1 | 672.2 | 0.595 |
| 1,024 | Roots | Half + prior | 688.1 | 653.0 | 515.0 | 479.5 | 463.5 | 495.8 | 0.926 |
| 1,024 | Children | Played | 747.6 | 762.3 | 771.0 | 777.5 | 786.4 | 789.8 | 0.382 |
| 1,024 | Children | Prior | 697.4 | 697.4 | 697.4 | 697.4 | 697.4 | 697.4 | 0.547 |
| 1,024 | Children | Keep + Prior | 734.5 | 709.9 | 740.1 | 753.7 | 772.7 | 781.0 | 0.396 |
| 1,024 | Children | Half + prior | 735.8 | 736.5 | 751.9 | 761.1 | 777.1 | 780.0 | 0.398 |

At 256 visits the original recommendation lost 54 to 173 optimal moves relative to eight visits in **every** root-trained fit on the new positions. Keeping the prior helped but left 18 of the 24 fits below their own eight-visit result. The prior alone beat the combined rule at 256. Even the direction of the effect of a shorter trace depends on the value samples.

All 24 child-trained fits gained 26 to 65 optimal moves under the original recommendation. From 128 to 256 visits the average gain of 3.4 came from 36.1 recoveries and 32.7 new mistakes. At 256 the 12 Rust fits averaged 789.2 optimal actions and the matched JAX fits 790.3. Eight pairs favored JAX, two favored Rust, and two tied. These are repeated fits on shared positions. The sign counts are descriptive. They give no guarantee of equivalent training or monotonic improvement.

## Change the Order of Value Examples

With `rounds`, shuffle each parent's unvisited children, then take one per active parent in random order. Start another sweep only after drawing every child. [The Rust schedule](../../crates/burn/examples/othello/training/order.rs) preserves the policy batches. The optional replay checks the same order. This keeps parents with many actions from dominating the first batches. It leaves the distribution over a complete sweep unchanged.

Repeat the 64-channel, two-block Winograd comparison at six epochs with seeds 2032 through 2037. Use `roots`, `children`, and `rounds`, with five repetitions and the highest JAX product precision. Each time below is the average of six per-fit warm medians in milliseconds on HW5. The loss is the last batch loss. The examples differ between rows, so compare losses **within** a row.

| Value Labels | Rust Time | JAX Time | Rust Loss | JAX Loss | Same Choice (256) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Roots | 95.68 | 122.78 | 1.3671 | 1.3672 | 246.3 |
| Children | 153.50 | 204.22 | 1.9872 | 1.9793 | 229.7 |
| Children in rounds | 152.07 | 194.43 | 2.1129 | 2.1101 | 232.7 |

Rust took less than 95% of the JAX median for 17 pairs. On the remaining pair, root seed 2035, the medians were 97.6 ms and 92.9 ms. Across repeated runs of one fit, the maximum absolute spread of final weights was zero for all 18 Rust fits and ranged from 0.0210 to 0.0697 for JAX. Compare the [held-out decision results](validation.md#compare-both-gates-on-solved-positions) too. In particular, rounds did not consistently improve the decisions.

### Track the Outcome Mix in Each Batch

Repeat the child experiment with `stratified`. Group by the new mover's result. At each batch boundary the [chance allocator](../../crates/burn/examples/othello/training/order.rs) tracks the number of examples still owed to each group at its observed frequency. Draw without replacement, reshuffling each group after a full pass. This preserves the labels and their frequencies. It can change which boards appear together and which examples fall in a partial final pass.

The six Rust fits took 151.77 ms on average, against 216.31 ms for JAX. Each Rust median was lower by more than 5%. The average last loss was 2.1879 in Rust and 2.1795 in JAX. Each trainer had the lower loss three times. The trainers agreed on 223.8 of the 256 direct decisions. The [independent panel](validation.md#compare-both-gates-on-solved-positions) favored a plain shuffle of all children at 256 visits. Retain `stratified` as an experiment.

### Limit Relative Entropy

On the same 1,024 positions from seed 62117, replay the 36 fits at 256 visits. The [limit](../design/equivalence.md#use-the-prior-after-search) is 0.05 with natural logarithms and the initial inverse temperature is 10. The table pools both trainers. Each cell shows optimal actions followed by mean regret. The same trees produced all six columns. Repeating the original eight readouts across six budgets reproduced all 1,728 pairs of counts and regret sums.

| Value Labels | Played | Prior | Keep + Prior | Keep Limited | Half + Prior (10) | Half Limited |
| --- | --- | --- | --- | --- | --- | --- |
| Roots | 565.5 / 0.798 | 634.5 / 0.667 | 643.3 / 0.651 | 641.8 / 0.655 | 577.4 / 0.772 | 629.3 / 0.678 |
| Children | 756.8 / 0.441 | 638.3 / 0.662 | 743.5 / 0.464 | 694.0 / 0.554 | 738.7 / 0.473 | 692.6 / 0.557 |
| Children in rounds | 752.8 / 0.444 | 644.8 / 0.647 | 752.8 / 0.455 | 697.8 / 0.547 | 745.3 / 0.469 | 694.6 / 0.551 |

A tight limit rescued many of the half-trace mistakes on root labels. It also suppressed useful corrections on child labels. These comparisons used a previously inspected test panel. Keep the limit optional and validate the deployed rule on fresh data.

## Keep Forced Losses

The decision panel keeps positions where the legal moves have different solved outcomes. In a game scored −1, 0 or +1 that excludes **every forced loss**. Training a mover value on those roots can teach the network to return nearly +1 for either player to move. Each additional ply then changes the player receiving that estimate. A search can lose useful action rankings even when its transitions and backups are correct.

To isolate the sampling effect, hold the policy cases, batch indices, optimizer, network, and initial weights fixed. Replace only the 744 value positions. Draw two pools from the same stream of random games. Apply the decision filter to the first pool only. Both require at least two legal moves. The filtered pool contained 694 wins, 50 draws, and zero losses. The unfiltered pool contained 419 wins, 20 draws, and 305 losses. Filtering also changes which boards are sampled. This comparison tests the filter as a whole.

```sh
work=$(mktemp -d archives/lab/othello/roots.XXXXXXXX)
cargo build --release --locked --manifest-path crates/bench/compare/Cargo.toml
compare=crates/bench/compare/target/release/arbolearn-compare
"$compare" positions "$work/filtered" 744 241341
"$compare" value-roots 744 241341 > "$work/all.json"
"$compare" positions "$work/select" 1024 88453
"$compare" positions "$work/report" 1024 91079
"$runner" --benchmark-packed "$cases" 256 64 2 6 roots 5 winograd \
  --value-roots "$work/all.json" --init-seed 2032 > "$work/fit.json"
"$runner" --replay-training "$work/fit.json"
"$runner" --sweep-training "$work/fit.json" --positions "$work/report/endgames-14.json" --value-errors
"$runner" --sweep-training "$work/fit.json" --calibrate "$work/select/endgames-14.json" \
  --positions "$work/report/endgames-14.json" --readouts --budgets 8,16,32,64,128,256
```

Repeat with `$work/filtered/endgames-14.json` and seeds 2032 through 2037. The [loader](../../crates/burn/examples/othello/training/value_roots.rs) rejects repeated value roots and overlap with policy or evaluation roots and their children up to board rotation and reflection. `--value-roots` records the extra histories as `value_positions`. Rust can [rebuild the complete fit](#refit-in-rust) without Python. Use the optional JAX replay with `--precision highest` for the paired comparison.

On HW5, the following numbers average six fits of 139 updates. Rust used Winograd. Each time is the mean of the warm medians in milliseconds. The last loss is the loss on the last training batch. The last three columns count optimal decisions out of the same 256 held-out positions.

| Value Pool | Trainer | Time | Last Loss | Direct | 32 Visits | 128 Visits |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Filtered | Rust | 155.9 | 1.3336 | 164.0 | 155.8 | 139.8 |
| Filtered | JAX | 219.6 | 1.3328 | 164.0 | 156.3 | 143.2 |
| All outcomes | Rust | 155.9 | 1.4904 | 163.2 | 181.5 | 184.3 |
| All outcomes | JAX | 197.9 | 1.4863 | 163.2 | 182.7 | 186.8 |

Rust ran faster in all 12 pairs and repeated the same weights. The maximum repeated weight spread per JAX fit ranged from 0.0242 to 0.0616. JAX had lower last loss in eight pairs. Comparing training losses across pools is misleading because the filtered labels are easier to predict.

### Inspect the First Ply

[`--value-errors`](../../crates/burn/examples/othello/training/errors.rs) predicts every legal child with the frozen model. Group errors by the **child** mover's solved value. To grade the decision, convert predictions and solver labels to the **parent** frame. Pick the first maximum prediction and score that slot using `Rule::Argmax.write_targets_with`. Terminal children use their known payoff and are excluded from the value error.

The independent report panel had 1,024 roots and 9,082 children, including 4,397 losses, 604 draws and 4,081 wins for the next mover. None were terminal. Each row averages six fits. The first three numeric columns give the mean prediction within each class. MSE covers all children. One ply counts optimal moves.

| Value Pool | Trainer | Loss | Draw | Win | MSE | One Ply |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Filtered | Rust | 0.9998 | 0.9998 | 0.9998 | 2.0028 | 441.3 |
| Filtered | JAX | 0.9998 | 0.9998 | 0.9998 | 2.0027 | 443.5 |
| All outcomes | Rust | −0.1842 | −0.0425 | 0.1736 | 0.9628 | 695.7 |
| All outcomes | JAX | −0.1923 | −0.0513 | 0.1662 | 0.9594 | 694.5 |
| Policy roots | Rust | 0.9996 | 0.9996 | 0.9996 | 2.0022 | 451.0 |
| Policy roots | JAX | 0.9996 | 0.9996 | 0.9996 | 2.0023 | 450.8 |
| Children | Rust | −0.3504 | −0.2275 | −0.0300 | 0.8797 | 729.7 |
| Children | JAX | −0.3494 | −0.2287 | −0.0305 | 0.8801 | 732.5 |
| Children in rounds | Rust | 0.0502 | 0.1639 | 0.3260 | 0.9009 | 708.0 |
| Children in rounds | JAX | 0.0463 | 0.1633 | 0.3255 | 0.8986 | 714.2 |
| Stratified children | Rust | −0.0081 | 0.1347 | 0.2925 | 0.9045 | 721.7 |
| Stratified children | JAX | −0.0150 | 0.1312 | 0.2912 | 0.8989 | 716.7 |

Across all 24 fits using filtered value roots, the lowest mean prediction on losses exceeded +0.9986. The [budget test](validation.md#test-the-outcome-filter) checks whether the effect persists under search. These seeds vary initialization. They share the training corpus and batch order.
