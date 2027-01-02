# Regularize the Policy Matrix

A search teacher can give better supervision than any single action. A policy trained on a small set of such targets can still become too confident. Try [`Distillation::set_policy_decay`](../../../crates/burn/src/planning/_distillation.rs) when the policy fits the training set much better than unseen positions. Keep zero to reproduce the original updates.

For a learning rate `r`, coefficient `c` and policy matrix `W`, each update subtracts `r c W` from the Adam result using the **old** matrix. The optimizer moments still see only the loss gradient. The average samples the result after subtraction. Tied coefficients change once. Other parameters can change indirectly through subsequent gradients. The trunk and the value head receive no direct penalty.

The coefficient must be nonnegative and representable in single precision. Check `r c ≤ 1` for every rate. A rejected change leaves the schedule intact. An uploaded schedule keeps its settings. Use the same coefficient for the independent [JAX updates](../../../crates/bench/compare/training/replay_jax.py) when comparing trainers.

## Choose on the Development Set

Use the [six fits](holdout.md#reproduce) with initial seeds 6600 through 6605 and the [mixed targets](mixed.md). Keep the original validation positions and compare the legal policy to the solved teacher. Each row gives the mean across six fitted networks. Lower KL divergence, squared error, and regret are better. A hit means any optimal move.

| Decay | Train KL | Test KL | Direct Hits of 2,048 | Total Regret | Root MSE | Hits at 32 | Hits at 128 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.54101 | 0.84909 | 1,549.17 | 839.00 | 0.47968 | 1,682.00 | 1,712.33 |
| 0.3 | 0.56145 | 0.84583 | 1,554.83 | 830.00 | 0.47949 | 1,675.50 | 1,715.33 |
| 1 | 0.59753 | 0.84093 | 1,561.50 | 808.33 | 0.48195 | 1,680.00 | 1,718.83 |
| 3 | 0.70341 | 0.85294 | 1,559.00 | 810.33 | 0.48638 | 1,661.50 | 1,719.67 |
| 10 | 0.83157 | 0.89083 | 1,518.67 | 879.67 | 0.48530 | 1,655.83 | 1,698.00 |

Multiplying the original logits by 0.95 gave the lowest validation KL among eleven positive scales between 0.55 and 1.3. KL fell only to 0.84852 and direct play was unchanged. Decay during fitting changed the order of the moves. Its effect went beyond reducing confidence.

Carry coefficient one forward to the independent test. It improved direct decisions and search at 128 visits. On 8,192 unfiltered roots, the successor MSE fell from 0.52407 to 0.52246. Direct decisions and one-ply decisions measure different things. One-ply hits on those roots fell from 2,767 to 2,762. On the decision set, root error rose and search at 32 visits also lost two hits on average.

## Compare on New Positions

For index `i` from 0 through 15, initialize with `6800 + i` and draw 1,000 training roots using seed `61590751 + 78367 i`. Each record keeps 256 roots aside. Over 20 passes the other 744 give 465 updates. Each update uses 32 policy roots and 32 value examples from successors. Use the same record for both trainers at coefficients zero and one. Rotate the order of these four fits across seeds.

Generate four decision sets of 1,024 roots with seeds 83421973, 83522052, 83622131, and 83722210. Join the first two into one panel and the last two into another. Assign panel `floor(i / 2) mod 2` before scoring. This gives each panel eight fits and every checkpoint of the same fit the same 2,048 decisions. Use 4,096 unfiltered roots from seed 55789601 and a separate set of 2,048 calibration roots from seed 49051427. Measure ordinary search and the [draw guard](mixed.md#hold-the-draw-limit-fixed) at the same budgets.

Retain all seven warm JAX checkpoints per seed and coefficient. Compare their mean to the repeatable Rust fit within that seed before averaging differences across seeds. Multiple checkpoints from one seed share both training data and initial parameters.

### Time the Complete Fit

Use [HW5](../../../crates/bench/measurements/hardware.md) with Winograd in Rust and combined batches at the highest matrix precision in JAX 0.12.2. Start with the arrays on the device and wait for the fit to finish. Exclude the first fit for each combination. Times are in milliseconds. Each row pools 112 warm times, seven per seed. The spread is the largest difference in the same final weight across repeats within a seed. Recent loss covers the last 23 updates.

| Decay | Trainer | Median | P95 | Max Spread | Recent Loss |
|---:|---|---:|---:|---:|---:|
| 0 | Rust | 514.95 | 521.31 | 0 | 2.46791 |
| 0 | JAX | 524.18 | 532.93 | 0.32304 | 2.46641 |
| 1 | Rust | 514.74 | 520.43 | 0 | 2.51940 |
| 1 | JAX | 525.33 | 533.34 | 0.35485 | 2.51982 |

Within each of the 32 seed and decay pairs Rust had lower median and p95. With seven runs the nearest-rank p95 within a pair is the maximum. The smallest ratio of JAX to Rust median was 1.012. The first losses agreed within `5.1e-7` across all four settings per seed. Without decay JAX had a lower recent loss by 0.00150 ± 0.00217. With decay Rust had a lower recent loss by 0.00042 ± 0.00219. The loss differences are small relative to their standard errors.

See [the row reduction](rows.md) for another fixed-order filter gradient and a paired timing command.

### Score Every Warm Checkpoint

First average the seven JAX measurements within a seed. Rust produced the same weights in every repeat. Compare the resulting 16 pairs. Standard errors here measure variation across fitted models on the assigned panels. The same positions recur in several fits.

| Decay | Trainer | Train KL | Test KL | Root MSE | Direct Hits of 2,048 | Total Regret |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Rust | 0.55817 | 0.84575 | 0.48108 | 1,542.44 | 847.75 |
| 0 | JAX | 0.55607 | 0.84591 | 0.48337 | 1,544.97 | 841.90 |
| 1 | Rust | 0.61518 | 0.83854 | 0.47843 | 1,563.75 | 806.63 |
| 1 | JAX | 0.61273 | 0.83772 | 0.48134 | 1,563.76 | 806.71 |

The Rust policy gained 21.31 ± 2.26 hits under decay and total regret fell by 41.13 ± 3.93. JAX gained 18.79 ± 1.71 hits. With decay the Rust hit count minus the JAX count was −0.01 ± 1.72. The corresponding difference in total regret was −0.09 ± 3.02. JAX achieved lower policy KL for 14 of 16 fits with decay, a mean advantage of 0.00082 ± 0.00033. The difference without decay favored Rust by 0.00015 ± 0.00073. Counting optimal moves alone misses this difference in probability calibration.

### Separate Estimate Quality from Action Choice

On the 4,096 unfiltered roots score all 33,797 child estimates and all root estimates. Only 1,842 roots have moves with different outcomes. Count one-ply hits among these.

| Decay | Trainer | Policy KL | Root MSE | Child MSE | One Ply |
|---:|---|---:|---:|---:|---:|
| 0 | Rust | 0.85331 | 0.54847 | 0.54914 | 1,406.31 |
| 0 | JAX | 0.85347 | 0.54688 | 0.54738 | 1,409.90 |
| 1 | Rust | 0.84780 | 0.54435 | 0.54437 | 1,407.75 |
| 1 | JAX | 0.84722 | 0.54429 | 0.54514 | 1,408.45 |

Decay reduced child MSE by 0.00477 ± 0.00094 for Rust and 0.00224 ± 0.00039 for JAX. The changes in one-ply hits were +1.44 ± 2.82 and −1.46 ± 1.11. A better estimate averaged across all successors can leave the best two moves in the wrong order.

### Follow the Same Decisions into the Tree

Search the assigned 2,048 decisions again, starting a fresh tree for each budget. Report the played move. The last two columns count changes in optimality between 32 and 128 visits.

| Calibration | Decay | Trainer | One Ply | 8 | 32 | 128 | Recovered | Dropped |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| None | 0 | Rust | 1,580.94 | 1,618.56 | 1,659.12 | 1,685.69 | 90.56 | 64.00 |
| None | 0 | JAX | 1,584.41 | 1,622.02 | 1,661.34 | 1,685.02 | 90.26 | 66.58 |
| None | 1 | Rust | 1,589.06 | 1,624.25 | 1,659.06 | 1,682.06 | 90.31 | 67.31 |
| None | 1 | JAX | 1,584.66 | 1,622.87 | 1,659.62 | 1,683.73 | 89.88 | 65.77 |
| Draw guard | 0 | Rust | 1,779.06 | 1,795.62 | 1,851.44 | 1,876.94 | 66.50 | 41.00 |
| Draw guard | 0 | JAX | 1,778.62 | 1,795.55 | 1,848.54 | 1,878.20 | 69.69 | 40.03 |
| Draw guard | 1 | Rust | 1,779.44 | 1,796.38 | 1,849.38 | 1,878.62 | 69.56 | 40.31 |
| Draw guard | 1 | JAX | 1,779.45 | 1,795.96 | 1,849.38 | 1,878.20 | 68.76 | 39.94 |

Every row improved on average when the budget rose. The effect of the training change depended on the budget. In ordinary Rust search, decay gained 5.69 ± 2.10 hits at eight visits, was down 0.06 at 32 and lost 3.63 ± 2.46 at 128. From 32 to 128 it recovered 0.25 fewer positions and dropped 3.31 more. With the draw guard it recovered 3.06 more and dropped 0.69 fewer. The paired effect at 128 then rose to +1.69 ± 1.84.

With decay and ordinary search at 128, Rust trailed JAX by 1.67 ± 2.50 hits. Total regret was 584.13 against 583.60. After calibration the paired difference favored Rust by 0.43 ± 1.11 hits, with total regret 241.63 against 242.60. The Rust minus JAX difference in policy KL fell to 0.00004 ± 0.00023. These differences leave the order uncertain. The calibration requires a separate solved sample and both trainers receive the same information.

### Which Prediction Changed the Search?

Keep the same 16 pairs of Rust fits. Each sends four predictions to MCTS. The root and interior each have a policy and a value. For each budget run [all 16 combinations](../../../crates/burn/examples/othello/decisions/crossover.rs) on the same decisions. Each combination starts with an empty tree. Repeated states can reuse predictions from the same network in the same role. Both endpoints reproduced every hit count and regret total from the original runs.

Take one prediction at a time from the fit with decay and keep the others from the fit without it. Average the marginal changes over all 24 orders so the four contributions sum to the whole change, including interactions. Report the mean change in hits out of 2,048 and its standard error over fits.

| Prediction Replaced | 8 Visits | 32 Visits | 128 Visits |
|---|---:|---:|---:|
| Root policy | +0.57 ± 1.36 | −3.53 ± 1.29 | −3.21 ± 1.09 |
| Root value | −0.01 ± 0.54 | +0.08 ± 0.72 | −0.67 ± 0.54 |
| Interior policy | +0.22 ± 0.34 | +0.92 ± 1.43 | −0.70 ± 1.63 |
| Interior value | +4.91 ± 1.74 | +2.47 ± 2.06 | +0.96 ± 2.95 |

The gain at eight visits came mostly through the interior value, even though only the policy matrix received the direct penalty. The contribution of the root policy was negative in 14 of 16 pairs at 32 visits and 12 of 16 at 128. Its contributions to total regret were +6.32 ± 2.27 and +5.68 ± 1.85 respectively.

For a direct intervention at 128 visits, keep the regularized network everywhere except its root policy. Restoring that one prediction from the fit without decay recovered 4.63 ± 1.68 hits and reduced regret by 7.38 ± 2.98. At eight visits the same switch lost 0.94 ± 1.57 hits. This experiment identifies the input that changes decisions. The two networks can differ in action ordering as well as confidence.

### Calibrate Just the Initial Prior

[Raise each root prior to a power](../../../crates/burn/examples/othello/symmetry.rs) and normalize over legal actions after averaging the views. Keep all interior calls and the value head unchanged. A unit power skips the transform. This intervention tests whether the loss at higher budgets can be reduced without changing training.

Use the first eight Rust fits at decay one to compare powers 0.5, 0.75, 0.875, 0.9375, 1, 1.0625, 1.125, 1.25, 1.5 and 2. The smallest mean policy KL was 0.837320 at 1.125 against 0.839874 at one. At 1.25 the mean rose to 0.838868. Keep 1.125 fixed on seeds 6808 through 6815. These are separate trained models. They reuse the same two panels of positions.

Train seven fresh warm JAX fits per seed from the recorded inputs and average their scores within each seed. Use the same checkpoints at both powers and the same search code for both trainers. On HW5 the average scores on 2,048 decisions were

| Trainer | Power | Test KL | Root MSE | Direct Hits | 8 | 32 | 128 | Regret at 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rust | 1 | 0.837211 | 0.478858 | 1,566.75 | 1,623.38 | 1,662.25 | 1,689.75 | 571.13 |
| JAX | 1 | 0.837110 | 0.476817 | 1,564.23 | 1,625.75 | 1,661.25 | 1,690.50 | 570.68 |
| Rust | 1.125 | 0.835349 | 0.478858 | 1,566.75 | 1,624.25 | 1,662.63 | 1,691.75 | 568.25 |
| JAX | 1.125 | 0.835396 | 0.476817 | 1,564.23 | 1,626.16 | 1,661.59 | 1,691.34 | 569.30 |

The KL improvement was 0.00186 ± 0.00086 for Rust and 0.00171 ± 0.00084 for JAX. The action ordering is unchanged by this positive power. Search still changes because allocation depends on prior ratios. With both priors adjusted, Rust minus JAX in optimal moves was −1.91 ± 3.44 at eight visits, +1.04 ± 2.93 at 32 and +0.41 ± 2.78 at 128. The gap in value MSE was +0.00204 ± 0.00327. These uncertainties prevent a conclusion about the better trainer. The power is an optional control for this experiment.

## Find Which Derivatives Differ

Use the [first update audit](mixed.md#reproduce) on the same 16 initializations without policy decay. There are 418,944 weights per fit. Three seeds had a maximum difference above `1e-5` between the JAX gradient and the scalar double precision reference. For each, try reversing the derivative of a ReLU with an input close to zero and a nonzero upstream derivative. [The audit](../../../crates/burn/examples/othello/training/refit/audit.rs) changes only the reference backward pass. It leaves every prediction, loss, Rust fit, and JAX export intact.

Each cell shows the **maximum absolute difference** to the reference before and after this diagnostic. The first update uses Adam. The last column lists each switch as sample, layer, cell, and channel.

| Seed | JAX Gradient | Rust First Weights | JAX First Weights | Switches |
|---:|---:|---:|---:|---|
| 6801 | 3.24e-4 → 1.32e-6 | 1.23e-3 → 2.72e-6 | 1.22e-3 → 7.11e-6 | `43 4 44 7` |
| 6806 | 1.94e-5 → 5.52e-7 | 6.87e-5 → 1.04e-5 | 6.84e-5 → 1.42e-5 | `46 2 57 42` |
| 6811 | 9.34e-5 → 7.44e-7 | 1.32e-3 → 3.09e-6 | 1.32e-3 → 2.49e-6 | `47 3 2 62` and `12 3 32 21` |

For 6801 and 6806 the nearest eligible inputs were `4.28e-7` and `4.61e-8`. For 6811 the nearest input, `-1.20e-7`, alone left the largest discrepancy unchanged. The largest gradient error was at weight 110,625 in output channel 62. The third closest input, `-2.69e-7`, was in that channel. Reversing it moved the worst error to weight 87,011 in channel 21. Reversing the nearest and third closest together gave the last row. As a negative control, adding the second closest input in channel 21 **increased** the gradient error to `6.32e-4`.

The paired switches explain most of the observed first-step difference for both trainers. The experiment does not prove the sign of every intermediate activation or account for differences after hundreds of updates. Keep the original numerical checks and evaluate learned policies separately.

## Reproduce

Use the [packed training commands](holdout.md#reproduce) to generate the records, changing the seeds as above. For each record set `decisions` to its assigned panel. Run from the repository root. The independent JAX comparison needs the optional benchmark dependencies.

```sh
"$compare" value-roots 4096 55789601 > out/unfiltered.json
"$compare" value-roots 2048 49051427 > out/calibration.json
set -- --warmup 24 --peak-rate 0.0027 --cosine 96 0.0015 --average 32 4 \
  --target-temperature 0.55 --root-value-weight 0.25 --root-value-epsilon 0.6
for c in 0 1
do
  "$runner" --refit-training "$record" --repeat 7 --math winograd \
    "$@" --policy-decay "$c" > "out/rust-$init-$c.json"
  PYTHONPATH=crates/bench/compare/python python3 crates/bench/compare/training/replay.py "$record" \
    --device gpu --combine --precision highest "$@" --policy-decay "$c" \
    --export-warm "out/jax-$init-$c"
done
"$runner" --sweep-training "$record" --checkpoints "out/rust-$init-0.json" \
  "out/rust-$init-1.json" --positions "$decisions" --cross-heads --budgets 8,32,128
set -- --sweep-training "$record" --checkpoints \
  "out/rust-$init-1.json" "out/jax-$init-1"/*.json \
  "out/rust-$init-0.json" "out/jax-$init-0"/*.json
"$runner" "$@" --positions "$decisions" --split-loss
"$runner" "$@" --positions out/unfiltered.json --value-errors
for power in 1 1.125
do
  "$runner" "$@" --positions "$decisions" --root-power "$power" \
    --readouts --value-errors --budgets 8,32,128
done
"$runner" "$@" --positions "$decisions" --calibrate out/calibration.json \
  --fit-replies --draw-rms 0.5 --interior-prior 1 --readouts --value-errors --budgets 8,32,128
```

For the reference derivative experiment, export `out/first.json` and `out/gradient.json` as in the [mixed fit](mixed.md#reproduce) for each record. For seed 6811 run the following commands with the same exports each time.

```sh
set -- --audit-gradient "$record" --target-temperature 0.55 --root-value-weight 0.25 \
  --root-value-epsilon 0.6 --first out/first.json --gradient out/gradient.json \
  --packed --math winograd
"$runner" "$@" --near-gates 5
"$runner" "$@" --flip 12 3 32 21
set -- "$@" --flip 47 3 2 62
"$runner" "$@"
"$runner" "$@" --flip 12 3 32 21
"$runner" "$@" --flip 12 3 32 21 --flip 54 3 45 21
```
