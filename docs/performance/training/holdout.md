# Check a Second Set of Training Schedules

A lower training loss did not consistently improve the move chosen by search. The largest repeatable gain at 128 visits came from [scoring actions on the existing tree](../ranking.md#fit-the-effect-of-partial-coverage), with both trainers.

## Separate Selection from Evaluation

Start from [schedule S](../smoothing.md). Screen eight alternatives on six fits with initial seeds 6500 through 6505. Carry two forward. T did well on deep searches and U did well on loss and shorter searches. Keep S as the reference. Use fresh training positions, initial weights, and decision positions for the following comparisons. The results below did not determine the three schedules.

Use the same temperature of 0.55, a four-update interval between samples, and 465 updates for all fits. Average weights at the end of training. Each pair shares input arrays, initial weights, labels, and batch order.

| Schedule | Warmup | Peak Rate | Cosine Steps | Final Rate | Samples |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 24 | 0.0027 | 96 | 0.00150 | 32 |
| T | 24 | 0.0031 | 160 | 0.00025 | 24 |
| U | 48 | 0.0032 | 192 | 0.00025 | 32 |

## Time a Fit

Use [HW5](../../../crates/bench/measurements/hardware.md), Winograd convolution in Rust, and the combined JAX fit with the highest matrix multiplication precision. Alternate which trainer goes first across seeds and rotate the schedules. Exclude the first fit, then measure seven repetitions. The device times in milliseconds below are the mean of six medians and the nearest-rank p95 of the 42 warm fits. The loss is the mean over the last 23 updates of the final fit, averaged over seeds.

| Schedule | Trainer | Median | P95 | Loss |
| --- | --- | ---: | ---: | ---: |
| S | Rust | 506.16 | 525.39 | 2.64712 |
| S | JAX | 508.87 | 528.62 | 2.65161 |
| T | Rust | 505.73 | 523.64 | 2.61184 |
| T | JAX | 508.78 | 524.48 | 2.59939 |
| U | Rust | 505.95 | 527.18 | 2.59018 |
| U | JAX | 508.51 | 530.38 | 2.59195 |

The Rust median was lower in 17 of 18 pairs. The Rust loss was lower in three, one, and five pairs respectively. The largest absolute difference in first-batch loss was below 1.73e-7. Repeated Rust fits had identical exported weights. With the default XLA settings, the largest absolute difference from the final JAX fit reached 0.3771. See [the deterministic comparison](../smoothing.md#timing-and-repeatability) for a separate run with fixed reductions. This experiment leaves host transfer time outside the device comparison.

## Score the Same Decisions

For each training seed, test 2,048 solved decisions with more than one outcome. Report the number of optimal moves and the sum of regret, averaged over six seeds. A win changed to a draw adds one to regret. A win changed to a loss adds two. Use the same 8,192 separate calibration roots for the [reply model](../outcomes.md#use-reply-information-in-the-root-prior). The Rust [replay checks](../../../crates/burn/examples/othello/training/replay.rs) include child positions and account for rotations and reflections.

| Schedule | Trainer | Raw at 128 | Calibrated at 8 | At 32 | At 128 | Regret at 128 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| S | Rust | 1689.00 | 1793.83 | 1839.83 | 1864.83 | 270.83 |
| S | JAX | 1688.50 | 1792.67 | 1840.83 | 1866.00 | 270.00 |
| T | Rust | 1688.50 | 1792.50 | 1839.00 | 1864.83 | 269.17 |
| T | JAX | 1683.00 | 1792.33 | 1842.67 | 1862.83 | 274.33 |
| U | Rust | 1681.83 | 1792.00 | 1842.17 | 1863.33 | 272.00 |
| U | JAX | 1683.50 | 1792.17 | 1838.00 | 1868.50 | 265.33 |

At 128 visits, subtract the calibrated JAX count from the corresponding Rust count. For S, T, and U the mean differences were −1.17 ± 2.47, +2.00 ± 2.80, and −5.17 ± 3.20. Each ± gives one standard error of the paired differences over six training seeds. All fits share the same decision set. This check leaves both the variation across other decision sets and the effect of choosing another JAX repetition open.

## Account for Budget Reversals

Separate moves that became optimal from moves that stopped being optimal as the budget increased. Record the original calibrated choice before fitting a separate preference model on [coverage features](../../../src/learning/linear/tree.rs). The last three columns show the change in optimal decisions from scoring the same trees again at each budget. The scorer uses action comparisons on separate calibration positions at that budget.

| Schedule | Trainer | Recovered from 32 to 128 | Dropped | Change at 8 | At 32 | At 128 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| S | Rust | 65.83 | 40.83 | −0.83 | +0.33 | +3.67 |
| S | JAX | 63.83 | 38.67 | −0.83 | +1.17 | +3.67 |
| T | Rust | 66.17 | 40.33 | 0.00 | −0.67 | +4.17 |
| T | JAX | 64.00 | 43.83 | −1.00 | 0.00 | +4.33 |
| U | Rust | 62.33 | 41.17 | −0.67 | +0.50 | +5.83 |
| U | JAX | 66.00 | 35.50 | −1.00 | 0.00 | +2.17 |

At 128 visits the preference score improved 32 counts, tied three, and lost one. The six changes in mean regret were −5.33, −5.50, −6.00, −7.83, −8.67, and −4.00 in table order. These 36 comparisons share seeds and decisions. At eight visits no group improved on average. Keep the readout optional and [validate any change](../validation.md) at its intended budget.

## Keep Every Warm Checkpoint

On the six fits above, T had lower test cross entropy for JAX on all six final checkpoints, 1.99806 against 2.00123. One final checkpoint samples both initialization and reduction order. To separate them, repeat the three fixed schedules on eight new training sets with new initial weights and another 2,048 decisions. Use the same two-block, 64-channel network, 32 roots plus 32 value examples per step and seven warm fits after one cold fit. Rotate schedule order and alternate the first trainer by seed. The first losses agreed within 0.0000005.

For each seed, average **all seven** JAX warm scores before comparing trainers. Rust produced identical losses and parameters on repeated fits, so evaluate that one vector once. Use the same Rust evaluator and the original solved policy for every exported checkpoint. The final 23 training losses use smoothed policy labels and separate value positions. They measure an objective during optimization. The root errors in the following table evaluate the exported, averaged weights.

The time column averages the eight warm medians. P95 uses all 56 warm timings in a row. Both timers start from prepared device state and wait for the complete fit. Times are milliseconds on HW5.

| Schedule | Trainer | Time | P95 | Last 23 | Train CE | Test CE | Test Value MSE | Optimal | Regret |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S | Rust | 506.85 | 520.27 | 2.62550 | 1.70643 | 1.96742 | 0.52836 | 1,547.50 | 849.38 |
| S | JAX | 509.32 | 526.05 | 2.61919 | 1.70690 | 1.96794 | 0.52686 | 1,551.18 | 841.96 |
| T | Rust | 505.59 | 519.13 | 2.57381 | 1.70052 | 1.97174 | 0.52196 | 1,539.63 | 861.00 |
| T | JAX | 508.80 | 522.47 | 2.58146 | 1.70277 | 1.97272 | 0.52183 | 1,539.04 | 863.66 |
| U | Rust | 508.12 | 522.46 | 2.56333 | 1.70548 | 1.96866 | 0.51770 | 1,546.00 | 849.88 |
| U | JAX | 510.56 | 526.49 | 2.56475 | 1.70793 | 1.96827 | 0.51874 | 1,544.27 | 854.68 |

Rust had the lower median in 23 of 24 pairs. These timings share a GPU and drifted upward over the run. For T the paired test CE difference (Rust minus JAX) was −0.00097 with a standard error of 0.00075 across seeds. The mean within-seed population standard deviation among JAX fits was 0.00226. The earlier direction did not replicate. For S, JAX led on the training window by 0.00632 ± 0.00242 and by 3.68 ± 4.33 optimal test moves. The test roots are shared, so these errors describe variation across fits on this panel. They cannot establish equivalence on new positions.

### Does the Direct Deficit Survive Search?

For S, rotate the eight checkpoints within each seed and run ordinary search on all of them without calibration. Search uses the same model layout and readout in both cases. Each change is Rust minus the mean of the seven JAX results, with one paired standard error across eight seeds.

| Visits | Rust Optimal | JAX Optimal | Change | Rust Regret | JAX Regret |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1,605.13 | 1,602.45 | +2.68 ± 2.36 | 743.13 | 747.07 |
| 32 | 1,635.13 | 1,633.73 | +1.39 ± 3.41 | 685.25 | 687.50 |
| 128 | 1,657.38 | 1,658.04 | −0.66 ± 3.99 | 642.63 | 643.46 |

From 32 to 128 visits Rust fixed 91.00 decisions and lost 68.75 on average. JAX fixed 94.66 and lost 70.36. The mean squared errors on the 18,165 child observations were 0.76515 and 0.76492. These raw search results use different positions and a different evaluator from the calibrated comparison above.

[An additional experiment](mixed.md) changes which search positions teach the value head. It uses the same evaluation positions and the same seven JAX checkpoints per seed for schedule S.

## Reproduce

Use the [Rust binaries](../symmetry.md#reproduce) and `jq` to join the two decision arrays. The original data collection used two warm repetitions to obtain the archive and then seven for every refit. Using seven to create the archive below also sets the repetition count for the optional JAX command. The batch sequence is unchanged.

```sh
mkdir -p out
"$compare" positions out/a 1024 638813
"$compare" positions out/b 1024 3049853
jq -s add out/a/endgames-14.json out/b/endgames-14.json > out/decisions.json
"$compare" value-roots 8192 731923 > out/calibration.json
init=6600
for seed in 1292449 5518927 643817 995537 2399411 302311
do
  record="out/record-$init.json"
  "$compare" positions "out/train-$init" 1000 "$seed"
  "$runner" --benchmark-packed "out/train-$init/endgames-14.json" \
    256 64 2 20 children 7 winograd --d4-cycle --init-seed "$init" \
    --shuffle-seed 1070451 > "$record"
  init=$((init + 1))
done
```

For each record, set the flags from the first table. For example, use S and seed 6600 below. To compare with JAX, include the optional replay and add its exported weights to `--checkpoints`. The reported run rotated the six checkpoints by one place per seed.

```sh
record=out/record-6600.json
set -- --warmup 24 --peak-rate 0.0027 --cosine 96 0.0015 \
  --average 32 4 --target-temperature 0.55
"$runner" --refit-training "$record" --repeat 7 --math winograd "$@" > out/R.json
# Optional reference
PYTHONPATH=crates/bench/compare/python python3 crates/bench/compare/training/replay.py "$record" \
  --device gpu --precision highest --combine "$@" --export out/J.json
set -- --sweep-training "$record" --checkpoints out/R.json --positions out/decisions.json
"$runner" "$@" --readouts --value-errors --budgets 8,32,128
"$runner" "$@" --calibrate out/calibration.json --fit-replies 0.85 \
  --interior-prior 1 --fit-readout --value-errors --budgets 8,32,128
```

For the repeated comparison, use the same record loop with `init=6700` and position seeds `4673449 7962221 2098873 2120029 1958263 5912221 9291529 6661111`. Generate two decision files with 1,024 positions each, using seeds 16715423 and 7621709 in that order. Join them as before. Give each trainer and seed its own output location. Set `record`, `runner`, and the schedule flags as above.

```sh
"$runner" --refit-training "$record" --repeat 7 --math winograd "$@" > out/R.json
PYTHONPATH=crates/bench/compare/python python3 crates/bench/compare/training/replay.py "$record" \
  --device gpu --precision highest --combine "$@" --export-warm out/warm
set -- --sweep-training "$record" --checkpoints out/R.json out/warm/*.json \
  --positions out/decisions.json
"$runner" "$@" --split-loss
"$runner" "$@" --readouts --value-errors --budgets 8,32,128
```

`--export-warm` requires a new directory. Its indices match the logged fit times and window losses. The cold result stays out of the directory. The reference replay is optional. Both evaluation commands also work with just the Rust checkpoint.
