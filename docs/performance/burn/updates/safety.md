# Can a Finite Loss Hide a Broken Adam Step?

A two-step example produced two losses of 0.5 and an infinite bias. A second example has finite weights and an infinite second moment. Reading the loss or exporting the model alone misses at least one failure.

## Preserve the Last Valid Update

The [regression](../../../../crates/burn/src/dqn/_tests/_overflow.rs) starts with a zero network, two actions, and a target of 1. It takes one step for each action at a rate of 3 × 2¹²⁶. After the first step the first output bias is about 2.55 × 10³⁸. Its second gradient is zero, but momentum still increases the bias past the largest finite single-precision value. The selected action on that second step uses the other output.

The test first accepts a legal update at this rate. It then checks rollback of the failed step, rollback of an entire prepared fit, resumption on two logical replicas, and retry at a lower rate. Both replicas run on the same physical device. The CUDA recording test replays twice and requires both weight exports to stay closed after each error.

The [guard](../../../../crates/burn/src/_adam/parameters.rs) uses the default Adam constants, finite starting parameters, bounded first moments, and no decay. For gradients below 2⁶⁴ in magnitude the first moment stays below 2⁶⁵. Even the conservative bounds on bias correction and epsilon keep the normalized update below 2⁹¹. At rates up to 2¹⁰ the update is smaller than the half unit in the last place needed to overflow the largest finite f32. This bound avoids another reduction in the normal f32 path.

Higher rates remain legal. For those rates and other parameter types, the learner validates the staged parameters before it commits the optimizer. A series of additive Adam steps cannot turn an infinite or NaN coordinate back into a finite one. A prepared fit can therefore check the final state once. During capture the learner folds failure into the existing loss vector. Replay needs no additional host read.

## Resume Safely

The [checkpoint loader](../../../../crates/burn/src/_checkpoint.rs) rejects NaN and infinite parameters in the online network or frozen target. It checks the serialized moments before creating optimizer tensors on the device. An infinite second moment can keep every future update to a coordinate at zero. Negative second moments and first moments outside the f32 bound also invalidate a record. DQN also rejects a trained model with no Adam state or a parameter clock ahead of the learner's update count. Unused heads can have a smaller count or no state. A failed restore leaves the previous learner available. Load records from a trusted source with matching feature meanings and model structure.

Burn 0.22 increments each Adam clock before converting it to a signed 32-bit exponent. Past the signed limit, that exponent can wrap below zero. Both default beta powers have long since rounded to zero. The [adapter](../../../../crates/burn/src/_adam/fused.rs) bounds the exponent passed to Burn while preserving the actual count up to the maximum representable clock. The test sets the saved clock directly at the boundary and checks a nonzero momentum update with zero gradient.

## Measure the Common Path

The [paired CPU runs](../../../../crates/bench/measurements/samples.md) (`../ab.csv`) compare the version with parameter checks against the previous version on one Arm CPU. The benchmark keeps the same model, replay, Double DQN rule and release features (`cpu-fast,mlp-plan`). Each task uses 12 fresh process pairs with order seed 8220, 101 ms of extra warmup, 33 training repeats, and 311 prediction repeats. The fit uses 12 updates of 17 rows with 31 hidden units. The step boundary uses 35 one-row updates with seven hidden units. These runs exercise ordinary rates, with no checkpoint I/O in the timer.

| Run | Lake Median / P95 | Cliff Median / P95 | Inventory Median / P95 |
| --- | ---: | ---: | ---: |
| `adam-arm-fit` | 1.018 / 1.027 | 1.005 / 1.012 | 1.009 / 1.006 |
| `adam-arm-one` | 0.989 / 0.991 | 1.018 / 1.023 | 1.014 / 1.018 |

The ratios divide elapsed time with checks by elapsed time before the change. No regression passed the one-sided Holm check. These results allow small differences. The two builds returned identical Q values, losses, and weights on each task.
