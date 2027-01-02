# Train from Scores at the Root

An optimal-move mask discards the difference between drawing and losing when a win is available. A solver that returns a score for each legal action can teach that distinction. In the [Othello replay](../../crates/burn/examples/othello/training/refit.rs), the student gets a new policy from the same [root rule](../../src/root.rs) used at decision time.

- With no flag the optimal actions share all mass.
- `--target-epsilon E` gives every legal action `E / n` and shares the remaining probability among the best actions.
- `--target-temperature T` assigns weights proportional to `exp((q − max(q)) / T)`. When a win, a draw and a loss are all available, `T = 0.55` gives the draw about 16% of the weight of a winning action, and the loss about 2.6%.

Only the training policy changes. State and child values, action order, legal support, sample order and the original record are preserved. The solver still grades the test policy against the optimal moves. The Rust runner trains, calibrates, and searches without a Python interpreter. The optional JAX control recomputes the targets independently.

See [the follow-up on six new training sets](training/holdout.md) for paired timing, loss, and decisions at three search budgets.

## Compare Two Training Schedules

C uses the [earlier schedule](ranking.md#paired-training-and-search-on-new-panels). S changes the policy target, horizon, and averaging window together. A comparison between C and S measures the combined effect. To compare trainers, keep the schedule constant. Both warm up for 24 updates to 0.0027 and end with a 96-step cosine decay to 0.0015.

| Schedule | Training Policy | Epochs | Updates | Checkpoints Averaged | Interval |
| --- | --- | ---: | ---: | ---: | ---: |
| C | Optimal mask | 16 | 372 | 24 | 4 |
| S | Boltzmann at 0.55 | 20 | 465 | 32 | 4 |

Select the schedules before scoring the following runs. Use 12 initializations `6500 + i`, with `i` from 0 through 11. Cycle twice through six training seeds in order, 100987, 150217, 734901, 628703, 953023, and 130673. Use shuffle seed 931293 on the first pass and 931294 on the second. Keep 256 of 1,000 positions aside in each training record. For the two original records check that the starting weights, positions, features and labels agree and the first 372 updates have identical batch indices and losses. This check precedes any change of the student objective.

The [reproduction instructions](symmetry.md#reproduce) define `compare` and `runner`. Here is run zero with schedule S. For C set the epoch count to 16, use `--average 24 4` and omit `--target-temperature`. The reference replay uses the repeat count in the record. For paired measurements alternate which trainer runs first.

```sh
mkdir -p out
"$compare" positions out/s-train 1000 100987
"$compare" value-roots 2048 560091 > out/s-fit.json
record=out/s-record.json
"$runner" --benchmark-packed out/s-train/endgames-14.json 256 64 2 20 children 9 \
  winograd --d4-cycle --init-seed 6500 --shuffle-seed 931293 > "$record"
set -- --warmup 24 --peak-rate 0.0027 --average 32 4 --cosine 96 0.0015 \
  --target-temperature 0.55
"$runner" --refit-training "$record" --repeat 9 --math winograd "$@" > out/s-rust.json

# The remaining commands compare with JAX. For a Rust-only run omit
# the reference replay and leave out/s-jax.json off the checkpoint list.
PYTHONPATH=crates/bench/compare/python python3 crates/bench/compare/training/replay.py "$record" \
  --device gpu --precision highest "$@" --export out/s-jax.json
set -- --sweep-training "$record" --checkpoints out/s-rust.json out/s-jax.json
for seed in 600721 307307; do
  "$compare" value-roots 2048 "$seed" > "out/values-$seed.json"
  "$runner" "$@" --positions "out/values-$seed.json" --value-errors
  "$runner" "$@" --positions "out/values-$seed.json" \
    --calibrate out/s-fit.json --fit-heads --value-errors
done
for seed in 483941 799169; do
  "$compare" positions "out/play-$seed" 1024 "$seed"
  file="out/play-$seed/endgames-14.json"
  "$runner" "$@" --positions "$file" --readouts --value-errors --budgets 8,32,128
  "$runner" "$@" --positions "$file" --calibrate out/s-fit.json \
    --fit-heads --fit-readout --value-errors --budgets 8,32,128
done
```

## Timing and Repeatability

Use [HW5](../../crates/bench/measurements/hardware.md) for both packed Winograd and JAX 0.12.2 with highest matrix multiplication precision. The training arrays are on the device before each timer starts. Rust includes uploading the initial parameters, resetting Adam, and returning weights and losses to the host. The original JAX timer starts after Adam initialization and waits for the result on the device. It excludes weight transfers. Use `--time-host` on the JAX replay to include them and Adam initialization. By default JAX makes separate forward passes for independent policy and value batches. Add `--combine` to share a convolution batch as the packed Rust fit does. Reuse the same initial state on every repetition. For each run time the first fit and nine more. The first call in a shared process can reuse compiled code. Report the mean of the 12 warm medians and the nearest-rank P95 over 108 warm times, in milliseconds. Spread is the mean over seeds of the largest absolute weight difference at that seed. Rust compares with the first fit. The historical JAX metric compares with the last fit. The replay also prints `jax_spread_from_first` for a common reference. Use the last fit for evaluation.

| Trainer | Schedule | Mean of Medians | P95 | Spread | Mean Loss over 23 Steps |
| --- | --- | ---: | ---: | ---: | ---: |
| Rust | C | 428.50 | 437.70 | 0 | 2.59868 |
| JAX | C | 560.67 | 616.52 | 0.27257 | 2.59641 |
| Rust | S | 539.30 | 553.95 | 0 | 2.62948 |
| JAX | S | 726.74 | 787.91 | 0.29602 | 2.62758 |

At matched schedules the largest absolute difference in first loss across trainers was below 0.0000011. Rust repeated its final weights exactly in this test. JAX produced several different final weights from identical inputs. The final loss alone can favor a noisier fit. Across schedules the policy entropy also changes. To compare training residuals read `recent_kl_plus_mse`, which subtracts `target_entropy` for the very same sampled batches. A different training objective invalidates direct loss differences against the original record.

The [first update audit](symmetry.md#audit-the-first-update) uses the original policy and the rate in the record, including when the refit uses warmup. The independent first loss check uses the actual refit targets and precedes any optimizer step.

## Check the Strongest Replay

The timing above used separate convolutions in JAX for the policy and child batches. Rust concatenates the inputs and computes both heads on the larger batch. The [reference trainer](../../crates/bench/compare/python/othello_fit/__init__.py) can now follow the same plan. It uses the policy logits from the first half and the values from the second half. The [gradient test](../../crates/bench/compare/tests/test_average.py) compares the two layouts on the same small network.

Repeat schedule S on HW5 with JAX 0.12.2 and the first three pairs of initialization and shuffle seeds above. Use seven warm fits in each case and keep one cold fit outside the timing summary. Rotate the four reference configurations across the three seeds, then run the Rust control. Repeat the experiment in a fresh Python process with [deterministic XLA operations](https://openxla.org/xla/determinism) requested. Compare the bytes of every Rust control export with the earlier Rust checkpoint of that seed.

- The device timer starts after preparing the initial parameters and optimizer state. It waits for all fitted arrays, including the losses.
- The host timer includes upload of the initial parameters, initialization of the optimizer and transfer of the result to the host. The fixed dataset is already on the device in both cases. Neither timer includes text serialization.
- The Rust control uses the host timer. It also checks weights and losses and converts the layout for export. The XLA option only affects JAX.

Use `--repeat 7` for the Rust refit. In the recording command set the count after `children` to 7 as well, so the reference can read it. With the same schedule arguments in `"$@"` as above, run the following commands. Leave out `--combine` to measure separate convolutions.

```sh
export PYTHONPATH=crates/bench/compare/python
replay=crates/bench/compare/training/replay.py
python3 "$replay" "$record" --device gpu --precision highest "$@" --combine
python3 "$replay" "$record" --device gpu --precision highest "$@" --combine --time-host
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_exclude_nondeterministic_ops"
python3 "$replay" "$record" --device gpu --precision highest "$@" --combine
python3 "$replay" "$record" --device gpu --precision highest "$@" --combine --time-host
```

Mean of the three warm medians in milliseconds, p95 of all 21 warm times, and mean maximum absolute parameter difference from the **first** fit in each run. The last column averages the last 23 losses of each final fit. The reference also reports spread from the **last** fit to reproduce the earlier comparison.

| Trainer | Inputs | XLA Option | Timer | Median | P95 | Spread | Loss |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| JAX | Separate | Default | Device | 569.93 | 579.93 | 0.30029 | 2.62245 |
| JAX | Combined | Default | Device | 492.60 | 503.41 | 0.30626 | 2.61039 |
| JAX | Separate | Default | Host | 712.09 | 755.76 | 0.27910 | 2.61531 |
| JAX | Combined | Default | Host | 519.36 | 526.68 | 0.30222 | 2.60875 |
| Rust | Combined | First control | Host | 499.14 | 506.49 | 0 | 2.60994 |
| JAX | Separate | Deterministic | Device | 592.30 | 597.74 | 0 | 2.61176 |
| JAX | Combined | Deterministic | Device | 525.12 | 533.63 | 0 | 2.61406 |
| JAX | Separate | Deterministic | Host | 607.63 | 669.32 | 0 | 2.61176 |
| JAX | Combined | Deterministic | Host | 552.27 | 558.08 | 0 | 2.61406 |
| Rust | Combined | Second control | Host | 512.48 | 516.79 | 0 | 2.60994 |

Combining the inputs cut the default JAX device median by 13.6%. It beat the first Rust host control by 6.54 ms. The host comparison favored Rust by 20.22 ms. The two Rust controls themselves differed by 13.34 ms. All six Rust exports matched. The deterministic reference reproduced its own weights, with a different trajectory for each input layout. Treat small timing differences and any loss ranking from three seeds as preliminary. The first [calibration comparison](calibration.md) uses the older separate layout.

### Keep Fitted Weights on the GPU

[Prepare a run](../../crates/burn/src/_residual/cuda/training/checkpoint.rs) with `trainer.prepare_run(&initial, average)?`. Calling `run()?` consumes the prepared run and yields a `CudaCheckpoint`. This checks all parameters on the device and transfers the loss history. Pass a reference to `Prediction::with_cuda_checkpoint` to predict on the training stream. The borrow prevents the next fit from overwriting the model while a prediction uses it. Call `export()?` on the checkpoint to retrieve parameters in the public layout. A channels-last encoder also works with Winograd.

Repeat the combined comparison on the same HW5 with **all twelve seeds** from S. Use the original record and `--repeat 9`. The packed Rust runner now reports `device_ms` between preparation and export as well as the enclosing host time. The reference device time includes a wait for the loss array but leaves it on the GPU. For seed index `i` rotate the order [JAX device, JAX host, Rust] left by `i mod 3` and reverse it for indices 3 through 5 and 9 through 11. Start a new process for deterministic XLA. Report the mean warm median in milliseconds, pooled p95 over 108 warm samples, spread from the **first** fit and mean loss over the last 23 steps of the **last** fit.

| XLA Setting | Trainer | Timer | Median | P95 | Spread | Loss |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Default | Rust | Device | 525.52 | 545.12 | 0 | 2.629481 |
| Default | JAX | Device | 529.99 | 548.90 | 0.297021 | 2.627303 |
| Default | Rust | Host | 530.60 | 550.59 | 0 | 2.629481 |
| Default | JAX | Host | 550.30 | 571.99 | 0.306029 | 2.629170 |
| Deterministic | Rust | Device | 538.51 | 546.67 | 0 | 2.629481 |
| Deterministic | JAX | Device | 559.79 | 573.03 | 0 | 2.629774 |
| Deterministic | Rust | Host | 543.93 | 550.96 | 0 | 2.629481 |
| Deterministic | JAX | Host | 578.58 | 587.57 | 0 | 2.629774 |

Rust had the lower device median for 11 of 12 default pairs and the lower host median in all 12. It had the lower median in all deterministic pairs. The first loss differed by at most 0.00000064 across trainers. All Rust exports matched the earlier Rust files byte for byte. The default reference had lower mean training loss. The Rust device control itself moved by 12.99 ms between runs, more than the lead over default JAX. The spread of the default reference also warrants multiple fits per seed. Compare [the resulting decisions](calibration.md#compare-combined-training-on-fresh-panels) separately.

### Repeat on Another HW5

Repeat the combined schedule after changing CUDA propagation of invalid activations and checking optimizer overflow. Keep the same seed rotation, nine warm fits per entry, JAX 0.12.2, and the same definitions for timing and loss. Use the nearest rank for the pooled p95. The number of Rust wins compares paired medians with the same timer.

| XLA Setting | Timer | Rust Median | JAX Median | Rust P95 | JAX P95 | Rust Wins | JAX Spread | JAX Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | Device | 511.35 | 514.54 | 525.87 | 532.24 | 11/12 | 0.310393 | 2.634196 |
| Default | Host | 515.86 | 533.96 | 530.07 | 555.71 | 12/12 | 0.290190 | 2.624991 |
| Deterministic | Device | 526.30 | 545.43 | 533.43 | 556.52 | 12/12 | 0 | 2.629774 |
| Deterministic | Host | 531.01 | 565.56 | 538.13 | 579.89 | 12/12 | 0 | 2.629774 |

Rust reproduced the original twelve weight files exactly in both processes, with zero spread and mean loss 2.629481. The largest initial loss discrepancy was below `6.4e-7`. At seed 6500 the default device median favored JAX by 0.076 ms. The two default JAX runs train the same objective. Their losses bracket the Rust result, and the order changes between runs. Comparing the best loss of one repeated fit to a deterministic checkpoint would confound training quality with run-to-run variation.

## Evaluate Predictions before Selecting Positions

Each test panel contains 2,048 roots drawn before filtering on the solved outcomes. The first has 792 losses, 77 draws and 1,179 wins for the mover. The second has 842 losses, 54 draws and 1,152 wins. The policy comparison uses the 932 and 885 decisions with unequal outcomes. Average each panel separately, then average the two reports for each seed. CE is policy cross entropy. All other columns are mean squared error. The last three columns condition the root error on the mover's outcome.

| Trainer | Schedule | CE | Root | Child | Loss | Draw | Win |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | C | 1.98739 | 0.57270 | 0.58697 | 0.73116 | 0.12842 | 0.48665 |
| JAX | C | 1.98843 | 0.57097 | 0.58540 | 0.73325 | 0.13550 | 0.48175 |
| Rust | S | 1.98299 | 0.54775 | 0.56060 | 0.73290 | 0.13922 | 0.44088 |
| JAX | S | 1.98298 | 0.54759 | 0.55935 | 0.74115 | 0.14091 | 0.43474 |

Relative to JAX C, Rust S reduces CE by 0.00544 ± 0.00212, root MSE by 0.02322 ± 0.00216 and child MSE by 0.02480 ± 0.00262. Draw MSE rises by 0.00372 ± 0.00310. The mean draw prediction shifts from 0.09530 to 0.11387. The variance within panels changes by just 0.00023. The sign and magnitude of the bias matter for this small subset.

Relative to JAX S, Rust S has higher CE by 0.00001 ± 0.00082, root MSE by 0.00015 ± 0.00135 and child MSE by 0.00125 ± 0.00173. The point estimates favor JAX here. Each ± is one standard error of the 12 paired differences, conditional on the two panels. The training sets recur. These numbers do not establish equivalence.

## Count Moves Recovered and Dropped

Use two further decision panels with 1,024 roots each. Each entry is a mean per panel. One ply chooses by child value. The next three columns count optimal moves with 8, 32, and 128 visits. Regret sums the difference between the best and chosen solver outcome at 128. The last two columns count decisions corrected or spoiled between 32 and 128 visits. All use one view.

| Trainer | Schedule | One Ply | 8 | 32 | 128 | Regret | Recovered | Dropped |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | C | 783.42 | 812.46 | 823.50 | 836.21 | 315.54 | 45.46 | 32.75 |
| JAX | C | 784.21 | 814.75 | 823.67 | 835.33 | 317.54 | 45.67 | 34.00 |
| Rust | S | 791.33 | 818.71 | 829.29 | 842.38 | 304.38 | 46.75 | 33.67 |
| JAX | S | 789.08 | 817.63 | 829.79 | 841.17 | 306.58 | 45.54 | 34.17 |

At 128 visits Rust S gains 7.04 ± 2.69 optimal decisions over JAX C and 1.21 ± 1.57 over JAX S. With 32 visits it trails JAX S by 0.50 ± 2.75. Extra search can still undo more than 30 correct decisions per panel.

## Change the Heads and Read the Same Search Again

Fit on a separate unfiltered panel of 2,048 positions. The [affine calibration](ranking.md#calibrate-the-model-before-search) changes the evaluations used inside search. The [two action rankings](ranking.md#train-on-differences-within-each-root) read the same resulting search at each budget. Report their optimal counts at 128 visits alongside the move played by search.

| Trainer | Schedule | CE | Root MSE | Child MSE | Draw MSE | Played | Outcome | Optimal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | C | 1.98428 | 0.54769 | 0.56054 | 0.20186 | 831.71 | 837.29 | 836.79 |
| JAX | C | 1.98460 | 0.54749 | 0.56054 | 0.20914 | 829.13 | 837.17 | 836.04 |
| Rust | S | 1.98381 | 0.52573 | 0.53902 | 0.20682 | 840.17 | 843.71 | 844.17 |
| JAX | S | 1.98362 | 0.52602 | 0.53861 | 0.20766 | 838.67 | 844.46 | 843.46 |

Fitting the heads lowers root and child error on average yet raises draw error for all four combinations. It also costs Rust S 2.21 optimal moves at 128 visits. The outcome ranking recovers 3.54 and the optimal-move ranking recovers 4.00 compared with the calibrated move. JAX S still leads Rust S on the outcome ranking by 0.75 ± 2.28.

The [larger calibration experiment](calibration.md) measures how the value error changes when the fit can use the shape of the policy or has to protect draws.
