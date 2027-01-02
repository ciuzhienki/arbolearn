# Teach the Value Head at Both Ends of a Move

A search can visit a training position as a root or as a successor. Training only on the children leaves a gap at the first decision. Training only on roots with distinct move outcomes omits positions where every action loses. Both matter when backing up the value of a move.

## Reuse the Root Prediction

[Mixed distillation](../../../crates/burn/src/planning/_mixed.rs) takes a policy target and a value target at each root, plus a value at a second position. With a fraction `w` strictly between zero and one the loss is

```text
policy CE + w × root MSE + (1 − w) × additional MSE
```

Use `prepare_mixed_indexed` or `prepare_mixed_targets` on `PolicyValue`. For a sequence of batches use `push_mixed_indexed` or `push_mixed_targets` on `Distillation`. The root prediction already exists in the paired batch. Both value terms contribute to a single optimizer step. The number of evaluated positions stays fixed. The CPU and CUDA implementations use the same objective as the generic Burn path.

For Othello the root value can be the solved optimum, the mean under the training policy, a uniform mean or the expectation under another root rule. The [label builder](../../../crates/burn/examples/othello/training/refit/targets.rs) uses the search branch scores and keeps the player's coordinates fixed across passes. Smoothing the root value leaves the solved decision and child labels intact.

Optionally use `--root-value-balance A` to adjust the mix of child positions. Let `R` and `V` be the empirical proportions of losses, draws and wins in the root targets and the original child schedule. Count a stochastic target by its probability mass. To move a fraction `A` of the way back to the original proportions after mixing, request the child proportions

```text
V + A × w / (1 − w) × (V − R)
```

The [sampler](../../../crates/burn/examples/othello/training/refit/balance.rs) rejects impossible proportions. It rounds the requested counts, preserves the total, and replaces only excess samples. A category repeats its additional draws only after using every available example in that category.

## Choose on Six Training Seeds

Use [schedule S](holdout.md#separate-selection-from-evaluation) and initial seeds 6600 through 6605. Compare the following choices on 2,048 decisions and 8,192 unfiltered positions. Screen root weights of 0.10, 0.25 and 0.50, with multiple choices of root label and child allocation. These rows illustrate the tradeoffs. All hits count optimal direct moves before search. The three value errors condition on the solved root outcome in the unfiltered set.

| Root Weight | Label | Balance | Hits | Regret | Policy CE | Loss MSE | Draw MSE | Win MSE |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Children only | 0 | 1,544.83 | 844.50 | 1.99472 | 0.71126 | 0.17112 | 0.46172 |
| 0.25 | Optimal | 1 | 1,545.00 | 845.50 | 1.99513 | 0.59304 | 0.23060 | 0.40407 |
| 0.25 | Epsilon 0.6 | 0 | 1,549.17 | 839.00 | 1.99177 | 0.70672 | 0.15975 | 0.40947 |
| 0.50 | Epsilon 0.8 | 0 | 1,548.50 | 840.17 | 1.98967 | 0.60292 | 0.10882 | 0.52682 |

Carry forward the third row. Each reported mean improved relative to training on children alone. An epsilon of 0.6 assigns 60% of the mass uniformly to legal actions and shares the rest among optimal moves. The policy head still uses a temperature of 0.55. The lower policy CE in the last row came with worse predictions on wins.

After replacing child rows, assign their cyclic views using the new row identities. Repeating that comparison changed direct hits for the balanced row from 1,533.50 to 1,545.00. The selected run keeps every recorded child row.

### Rank by Outcome or by Optimality

For a solved action with payoff `v`, let `hit` be 1 for any optimal action and −1 otherwise. Pass `--target-temperature T --target-optimality A` to use the score `v + A × (hit − v)` inside the Boltzmann policy. The [branch readout](../../../crates/burn/examples/othello/training/refit/targets.rs) still evaluates the policy on the original payoffs. In particular a draw remains worth zero even if it was the best possible move.

Keep the root value mixture fixed at weight 0.25 and epsilon 0.6. Screen 16 pairs of temperature and optimality weight on the six development seeds. The final column counts optimal one-ply moves among the 3,574 informative decisions in the unfiltered panel.

| Weight | Temperature | Direct Hits | Regret | Policy CE | Child MSE | One-Ply Hits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.55 | 1,549.17 | 839.00 | 1.99177 | 0.52407 | 2,767.00 |
| 0.25 | 0.60 | 1,549.67 | 840.17 | 1.99298 | 0.52806 | 2,758.83 |
| 0.50 | 0.55 | 1,551.33 | 833.00 | 1.99609 | 0.52891 | 2,750.50 |
| 1 | 0.65 | 1,541.00 | 850.33 | 1.99553 | 0.52537 | 2,758.00 |

The largest direct count came with higher cross entropy, worse child estimates, and 16.5 fewer optimal one-ply choices. Keep weight zero and temperature 0.55. At weight zero all six fits reproduced the earlier checkpoint files byte for byte.

## Evaluate Eight Other Training Seeds

Use the [eight repeated fits](holdout.md#keep-every-warm-checkpoint) with seeds 6700 through 6707. Compare the selected objective against the original Rust and JAX fits on the same training records. All seven warm mixed fits for each seed produced identical weights. Average the seven warm JAX scores within each seed. Apply the same Rust evaluator and the same original labels to every checkpoint. The raw training losses are on different targets and cannot be compared directly.

| Measurement | Rust Mixed | Rust Original | JAX Original |
| --- | ---: | ---: | ---: |
| Training root CE | 1.68614 | 1.70643 | 1.70690 |
| Training root MSE | 0.46373 | 0.51445 | 0.51294 |
| Decision CE | 1.96640 | 1.96742 | 1.96794 |
| Decision MSE | 0.48696 | 0.52836 | 0.52686 |
| Direct hits out of 2,048 | 1,549.63 | 1,547.50 | 1,551.18 |
| Direct regret | 844.88 | 849.38 | 841.96 |
| MSE on 18,165 children of decisions | 0.74527 | 0.76515 | 0.76492 |
| MSE on 4,096 unfiltered roots | 0.53974 | 0.56426 | 0.56445 |
| MSE on 33,716 children of those roots | 0.55059 | 0.57800 | 0.57691 |
| One-ply hits on 1,866 decisions in that set | 1,433.75 | 1,420.13 | 1,416.95 |

The direct policy still trails JAX by 1.55 hits with a standard error of 5.41 across training seeds. The change in MSE on unfiltered losing roots was −0.00096 ± 0.00631. Neither comparison resolves a small difference. The two panels have different outcome distributions.

### Give Both Trainers the Same Objective

Repeat the mixed fit with the optional [JAX reference](../../../crates/bench/compare/python/othello_fit/__init__.py). Use the same records, root and child batches, views, labels, optimizer schedule, and tail average. Alternate trainer order across seeds on the same [HW5](../../../crates/bench/measurements/hardware.md). Compare Rust Winograd with combined JAX batches at the highest matrix precision. Start with prepared device state and wait for the complete fit. Exclude one cold fit per trainer per seed. Each timing row uses seven warm fits per seed.

| Measurement | Rust Mixed | JAX Mixed | Paired Difference ± SE |
| --- | ---: | ---: | ---: |
| Mean of eight median times in ms | 489.59 | 500.85 | −11.26 ± 0.39 |
| P95 of 56 times in ms | 496.68 | 508.63 | Pooled |
| Recent training loss | 2.44570 | 2.44697 | −0.00127 ± 0.00319 |
| Decision CE | 1.96640 | 1.96618 | +0.00022 ± 0.00050 |
| Decision MSE | 0.48696 | 0.48463 | +0.00233 ± 0.00357 |
| Direct hits out of 2,048 | 1,549.63 | 1,550.11 | −0.48 ± 5.44 |
| Direct regret | 844.88 | 844.30 | +0.57 ± 9.85 |

Rust had the lower median at every seed and identical weights on repeated fits. Average the seven warm JAX outcomes within each seed before subtracting. The small differences in playing quality remain unresolved. Treat the eight paired training seeds as the independent units.

The [double-precision audit](../../../crates/burn/examples/othello/training/gradient.rs) differentiates the first batch one board at a time. Across eight seeds and 418,944 coefficients per fit, the maximum absolute error after one Adam step was 0.00000835 or less in Rust and 0.00000650 or less in JAX. The largest relative L2 error in the JAX gradient before Adam was below 0.00000159. These bounds apply to one update at the original learning rate. They cannot establish agreement after 465 updates.

#### Search after Matching the Training Loss

Keep all 56 warm JAX fits in this comparison. At each training seed subtract the mean over its seven fits from the deterministic Rust result. Report the mean and standard error of the eight differences. Use the same Rust search for both sets of weights. The ordinary search rows use the played action. The last three rows use [Keep + prior](../training.md#compare-readouts-on-the-same-tree). This can keep the initial prediction at incomplete interior decisions. The root selects by prior times exp(10 Q).

| Decision on 2,048 Roots | Rust Hits | JAX Hits | Difference ± SE | Rust Regret | JAX Regret | Difference ± SE |
|---|---:|---:|---:|---:|---:|---:|
| One ply | 1,572.13 | 1,569.96 | +2.16 ± 4.36 | 803.75 | 804.43 | −0.68 ± 7.82 |
| 8 visits | 1,615.63 | 1,614.79 | +0.84 ± 2.84 | 721.25 | 724.29 | −3.04 ± 5.75 |
| 32 visits | 1,657.25 | 1,655.52 | +1.73 ± 4.38 | 645.88 | 647.18 | −1.30 ± 7.54 |
| 128 visits | 1,688.00 | 1,683.98 | +4.02 ± 2.39 | 592.75 | 597.41 | −4.66 ± 4.55 |
| Keep + prior, 8 | 1,602.88 | 1,595.34 | +7.54 ± 1.78 | 745.63 | 758.77 | −13.14 ± 2.73 |
| Keep + prior, 32 | 1,641.50 | 1,636.04 | +5.46 ± 3.67 | 675.38 | 683.79 | −8.41 ± 6.15 |
| Keep + prior, 128 | 1,672.25 | 1,666.93 | +5.32 ± 4.04 | 617.88 | 627.43 | −9.55 ± 7.77 |

The average difference in ordinary search favors Rust at all three budgets. The uncertainty at 128 still allows a small reversal. Keep + prior makes the gap larger at eight visits while lowering the scores of **both** models. These estimates share positions and training seeds across comparisons.

Test separately on 4,096 unfiltered roots including 1,625 forced losses and 114 draws. Count one-ply hits only on the 1,866 informative positions. Evaluate the child prediction at each of 33,716 successors.

| Measurement | Rust Mixed | JAX Mixed | Difference ± SE |
|---|---:|---:|---:|
| Policy CE | 1.96482 | 1.96438 | +0.00044 ± 0.00095 |
| Root MSE | 0.53974 | 0.53972 | +0.00002 ± 0.00117 |
| Loss MSE | 0.73681 | 0.73760 | −0.00080 ± 0.00527 |
| Draw MSE | 0.15461 | 0.15399 | +0.00062 ± 0.00144 |
| Win MSE | 0.42250 | 0.42194 | +0.00056 ± 0.00319 |
| Child MSE | 0.55059 | 0.54908 | +0.00151 ± 0.00136 |
| One-ply hits | 1,433.75 | 1,434.68 | −0.93 ± 4.64 |
| One-ply regret | 733.38 | 733.07 | +0.30 ± 8.80 |

The unfiltered errors and direct decisions prevent a claim of dominance on every measurement.

#### Calibrate Both Mixed Fits

Fit the [reply model](../outcomes.md#use-reply-information-in-the-root-prior) separately to each checkpoint on 2,048 independent positions. Set the draw RMS bound to 0.5 and apply the fitted prior in the interior with weight 1. Repeat the comparison on the same 2,048 decisions. This uses the same rule and training data on both sides.

| Decision | Rust Hits | JAX Hits | Difference ± SE | Rust Regret | JAX Regret | Difference ± SE |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 1,745.63 | 1,749.02 | −3.39 ± 2.42 | 483.38 | 477.30 | +6.07 ± 3.87 |
| One ply | 1,776.00 | 1,775.71 | +0.29 ± 1.77 | 432.25 | 432.43 | −0.18 ± 2.51 |
| 8 visits | 1,794.50 | 1,794.18 | +0.32 ± 1.42 | 393.75 | 395.36 | −1.61 ± 2.93 |
| 32 visits | 1,864.38 | 1,863.25 | +1.13 ± 0.80 | 264.63 | 266.77 | −2.14 ± 1.49 |
| 128 visits | 1,902.38 | 1,904.55 | −2.18 ± 1.88 | 204.25 | 201.23 | +3.02 ± 2.63 |

Calibration improved both series. At 128 visits the change in the difference between trainers is larger than either individual gap. A comparison of the uncalibrated policies alone would miss that reversal. Rust had lower mean root MSE (0.34777 against 0.34837) and higher child MSE (0.54542 against 0.54520). The eight pairs leave substantial uncertainty in small differences. The comparisons below use the earlier JAX fits trained on children alone.

### Use Ordinary Search

Use the visit winner without fitting any correction. Keep all 2,048 test decisions fixed. Report differences from the original JAX fits as paired means and standard errors across seeds. The same test positions appear at each budget.

| Visits | Mixed Hits | Original Rust Hits | Original JAX Hits | Hit Difference | Mixed Regret | Regret Difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1,615.63 | 1,605.13 | 1,602.45 | +13.18 ± 4.22 | 721.25 | −25.82 ± 8.52 |
| 32 | 1,657.25 | 1,635.13 | 1,633.73 | +23.52 ± 5.09 | 645.88 | −41.63 ± 8.62 |
| 128 | 1,688.00 | 1,657.38 | 1,658.04 | +29.96 ± 4.96 | 592.75 | −50.71 ± 8.52 |

At 128 visits the mixed fit improved both hits and regret in every seed relative to both controls. Changing the objective helped tree search more than the direct move. The improvement relative to the original Rust control shows why the change cannot be attributed solely to replacing the training backend.

The mean of the eight warm medians was 494.07 ms on HW5. The nearest-rank P95 of 56 times was 504.71 ms. The original timing panel ran separately. Clock drift between those runs precludes a paired speed claim.

### Compare the Same Calibration

Apply [the reply model](../outcomes.md#use-reply-information-in-the-root-prior) to all 72 checkpoints. Fit on the same 2,048 additional unfiltered positions from seed 19479955 and retain the original 2,048 test decisions. Each JAX column averages the seven warm fits within a seed first. The search uses the same priors at root and interior with `--interior-prior 1`. The table reports mixed Rust and original JAX in that order. The one-ply difference is paired across eight seeds.

| Draw Guard | Draw MSE | Win MSE | All Child MSE | One-Ply Hits | Difference ± SE |
|---|---:|---:|---:|---:|---:|
| No second fit | 0.34856 / 0.35158 | 0.33360 / 0.33398 | 0.55030 / 0.55047 | 1,777.88 / 1,777.75 | +0.13 ± 1.82 |
| Ratio 1 | 0.19192 / 0.20223 | 0.39561 / 0.38995 | 0.55573 / 0.55136 | 1,773.88 / 1,775.68 | −1.80 ± 1.45 |
| Ratio 0.85 | 0.15669 / 0.16438 | 0.42424 / 0.41828 | 0.57273 / 0.56586 | 1,771.00 / 1,775.61 | −4.61 ± 1.51 |

At ratio 0.85 the mixed model improved policy cross entropy on all eight seeds. The mean was 1.82074 against 1.82249. Draw error also fell on every seed, while win error and child error increased on seven. The mixed model lost 4.07 ± 1.29 hits at eight visits. It gained 2.00 ± 0.98 at 32 visits and 0.09 ± 1.47 at 128. The policy adjustment is identical across the three guard settings. The change in one-ply ranking tracks the value fit.

The root and interior fits each apply the ratio to their own original draw errors. A model with smaller original error faces a tighter limit. Changing the ratio also changes the reference for the regularization penalty. [An absolute limit](../outcomes.md#compare-networks-under-one-absolute-limit) keeps the allowance and the penalty reference fixed across models.

### Hold the Draw Limit Fixed

Repeat the comparison with the same eight seeds, all 72 checkpoints and the same data for the linear fit. Give every fit the same upper bound on the root mean square prediction on calibration draws. Apply it separately at the root and on successors. The draw and win columns below are errors on child positions. Each pair shows mixed Rust followed by original JAX.

| Limit | Draw MSE | Win MSE | All Child MSE | One-Ply Hits |
|---|---:|---:|---:|---:|
| 0.50 | 0.28377 / 0.28502 | 0.51444 / 0.51574 | 0.54542 / 0.54587 | 1,776.00 / 1,775.91 |
| 0.35 | 0.15615 / 0.15731 | 0.54681 / 0.54736 | 0.56014 / 0.56043 | 1,772.88 / 1,774.93 |

The tighter limit reduces draw error, while the much more frequent wins account for most of the increase in overall error. At 0.50 the mixed model reduces child MSE on seven seeds. The difference in means was −0.00045 ± 0.00031. Its loss error is still higher by 0.00053 ± 0.00034. The neural network weights and policy fit stay fixed as the limit changes.

| Limit | Difference at 8 | At 32 | At 128 | Mixed Recoveries | Mixed Drops |
|---|---:|---:|---:|---:|---:|
| Unconstrained | −0.41 ± 1.63 | +1.27 ± 1.30 | −2.23 ± 1.26 | 66.88 | 28.25 |
| 0.50 | +0.61 ± 1.62 | +1.82 ± 1.24 | −0.45 ± 1.78 | 65.75 | 27.75 |
| 0.35 | −1.43 ± 1.47 | +2.05 ± 1.23 | +0.71 ± 1.61 | 66.50 | 30.75 |

These are differences in played optimal moves with paired standard errors across training seeds. Recoveries and drops compare 32 and 128 visits on the same decisions. At 0.50 search gained 38.00 hits overall while losing 27.75 previously correct choices. The calibrated direct policy got 1,745.63 moves right against 1,749.71 from JAX. The paired difference of −4.09 ± 2.60 remains unresolved.

## Regularize the Policy Separately

The [policy decay experiment](decay.md) keeps this value target and changes just the policy update. It compares the result with rescaling the final logits and includes a second test with the same update in both trainers.

## Reproduce

Use the records and decision positions in [the repeated comparison](holdout.md#reproduce). Keep the policy schedule fixed. Give each seed its own output directory. The JAX checkpoints are optional references.

```sh
"$compare" value-roots 4096 42321249 > out/unfiltered.json
"$runner" --refit-training "$record" --repeat 7 --math winograd \
  --warmup 24 --peak-rate 0.0027 --cosine 96 0.0015 --average 32 4 \
  --target-temperature 0.55 --root-value-weight 0.25 --root-value-epsilon 0.6 \
  > out/mixed.json
set -- --sweep-training "$record" --checkpoints out/mixed.json out/R.json
"$runner" "$@" --positions out/decisions.json --split-loss
"$runner" "$@" --positions out/unfiltered.json --value-errors
"$runner" "$@" --positions out/decisions.json --readouts --value-errors --budgets 8,32,128
```

To compare the guard settings, include every warm checkpoint after `--checkpoints`. Repeat with `0.85` replaced by `1`, omitted, or replaced by `--draw-rms 0.5` and then `--draw-rms 0.35`. Keep the evaluation file separate from the calibration file.

```sh
"$compare" value-roots 2048 19479955 > out/calibration.json
"$runner" "$@" --positions out/decisions.json --calibrate out/calibration.json \
  --fit-replies 0.85 --interior-prior 1 --readouts --value-errors --budgets 8,32,128
```

To check the changed objective directly, run the following from the repository root with the [optional comparison dependencies](holdout.md#reproduce). Supply a different export directory for each training seed. The gradient and the first update use the mixed objective, with no warmup, decay, or averaging. The whole-fit comparison below applies the same schedule to both trainers.

```sh
set -- --target-temperature 0.55 --root-value-weight 0.25 --root-value-epsilon 0.6
PYTHONPATH=crates/bench/compare/python python3 crates/bench/compare/training/replay.py "$record" \
  --device gpu --combine --precision highest "$@" \
  --warmup 24 --peak-rate 0.0027 --cosine 96 0.0015 --average 32 4 \
  --export-first out/first.json --export-gradient out/gradient.json \
  --export-warm out/jax-mixed
"$runner" --audit-gradient "$record" "$@" --packed --math winograd \
  --first out/first.json --gradient out/gradient.json
"$runner" --sweep-training "$record" --positions out/decisions.json \
  --checkpoints out/mixed.json out/jax-mixed/*.json --split-loss
set -- --sweep-training "$record" --checkpoints out/mixed.json out/jax-mixed/*.json
"$runner" "$@" --positions out/unfiltered.json --value-errors
set -- "$@" --positions out/decisions.json --readouts --value-errors --budgets 8,32,128
"$runner" "$@"
"$runner" "$@" --calibrate out/calibration.json --fit-replies --draw-rms 0.5 --interior-prior 1
```
