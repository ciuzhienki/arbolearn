# Wider Bias Correction in Accelerated Adam

Enable `adam-bias-f64` together with `cpu-fast`, `cuda-fast`, or `cube-adam` in [`arbolearn-burn`](../../../../../burn/Cargo.toml) when the specialized update is in use and accuracy of the intermediate scalar coefficients matters. The feature is off by default. It selects no backend. An ordinary Burn optimizer, including a fallback within an accelerated build, keeps its own implementation. Keep it off when reproducing earlier runs. The saved moments and step format are unchanged. A continued trajectory can differ if the feature changes.

## Which Arithmetic Changes

The [calculation](../../../../../burn/src/_adam.rs) multiplies the first moment by `sqrt(1−β₂^t)/(1−β₁^t)` and adds `ε sqrt(1−β₂^t)` to the square root of the second moment. This follows the rearrangement after Algorithm 1 in [the original Adam paper](https://arxiv.org/pdf/1412.6980). Here the implementation also rescales epsilon to preserve the denominator in Algorithm 1. The betas and epsilon are the **same f32 values** as in the optimizer. The new path widens them to f64 before the powers, subtraction, and square root, and rounds the two coefficients back to f32. Moment accumulation, tensors, batch order, and learning rate are unchanged. This does not require a device with fast double-precision matrix operations.

Two external implementations informed the numerical checks. The [`optax` implementation](https://github.com/google-deepmind/optax/blob/main/optax/tree_utils/_tree_math.py#L451-L461) evaluates the power before converting the correction to the data type of the moment. The [PyTorch scalar path](https://github.com/pytorch/pytorch/blob/main/torch/optim/adam.py#L529-L548) retains the two correction factors separately and applies epsilon after normalizing the root. Neither guarantees our exact rounding. The isolated coefficient checks use the actual Rust function and the reference trajectory uses the direct two-factor formula.

[Decimal checks](../powers.py) covered 17,800 steps including the largest supported integer. The old scale and epsilon terms differed by up to 94 and 81 units in the last place for f32, respectively. An [integer interval calculation](../rounding.py) certified the reference rounding at every step 1 through 32,768. The older path agreed on 22,992 scales and 23,497 epsilon terms. The new path agreed on all 32,768 of each in the tested build. Monotonicity certifies the limiting *reference* rounding beyond that point. This finite check cannot certify every compiler or math library.

### Confirmations on HW4

Follow the [CPU plan](accuracy.md) and the [CUDA plan](graphics.md). Use the final legal Q and online parameter RMSE against the configured [float64 replay](../reference.py), and warm whole-fit time. Each figure is the median of seed-level geometric mean ratios, widened over old. Brackets use the prescribed seed ranks. Each seed contains the same twelve task and shape combinations. The two CPU panels use 24 seeds each. The two GPU panels use 12 each. These are fresh replays on known tasks. The CPU and GPU letters refer to different seed sets.

| Path and Panel | Q Error | Online Error | Warm Time |
| --- | --- | --- | --- |
| CPU eager A | 0.063 [0.047, 0.067] | 0.153 [0.089, 0.163] | 0.995 [0.987, 1.027] |
| CPU eager B | 0.063 [0.046, 0.069] | 0.139 [0.087, 0.165] | 0.979 [0.956, 1.003] |
| CPU schedule A | 0.060 [0.051, 0.065] | 0.149 [0.087, 0.160] | 0.993 [0.922, 1.009] |
| CPU schedule B | 0.060 [0.045, 0.065] | 0.153 [0.084, 0.159] | 1.016 [0.936, 1.077] |
| CUDA Lt graph A | 0.043 [0.032, 0.049] | 0.150 [0.092, 0.153] | 0.999 [0.924, 1.049] |
| CUDA Lt graph B | 0.046 [0.036, 0.062] | 0.151 [0.093, 0.179] | 0.990 [0.916, 1.071] |

All upper limits meet the thresholds set in advance, 0.85 for error and 1.10 for time. The timing intervals allow modest slowdowns. The CPU control without acceleration had Q RMSE medians of 9.10e−6 and 7.21e−6 on A and B, close to the original eager path. Widening gave 1.30e−7 and 1.49e−7. Changing the reference to nominal decimal hyperparameters kept all median Q error ratios under 0.08.

| Path | Fits with Maximum Q Error above 0.001, A | B | Worst Absolute Q Error on B |
| --- | ---: | ---: | ---: |
| CPU eager | 7 → 0 | 8 → 2 | 0.02572 → 0.003043 |
| CPU schedule | 7 → 0 | 7 → 1 | 0.02572 → 0.001683 |
| CUDA Lt graph | 4 → 0 | 6 → 1 | 0.005010 → 0.003422 |

One greedy slot changed in the same Cliff replay on both CPU paths. The widened choice agreed with the float64 reference. No GPU choice changed. Mean and initial policy return were unchanged on the confirmations. [Branch interventions](branch_results.md) explain why errors can still be large on individual fits. Numerical accuracy and decision quality remain separate endpoints.

### Costs and Decision

The B medians for setup, first fit, and warm fit in ms were 2.19, 111.34, and 8.85 on eager CPU before widening, then 2.23, 110.72, and 8.79. On the schedule they were 1.76, 103.65, and 2.06, then 1.79, 103.99, and 2.06. On CUDA the medians were 1,270, 4.20, and 3.94, then 1,261, 4.20, and 3.95. Both GPU workers reported 30 MiB median reserved allocator memory. Fresh-process wall medians including repeated calls were 197 and 193 ms for CPU eager, 147 and 149 ms for the schedule, and 1.68 and 1.66 s for CUDA.

[Production comparisons](option.md) matched 60 CPU and 30 GPU traces and snapshots to the respective old and widened study workers. The only intended header difference is the `adam_bias_f64` flag. Keep this as an optional numerical improvement. There is no demonstrated general speedup or policy advantage. See [reproduction](../reproduce.md) for independent verification, resources, and the exact study snapshots.
