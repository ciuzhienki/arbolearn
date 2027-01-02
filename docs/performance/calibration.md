# Correct Value Predictions before Search

[Training on solved action scores](smoothing.md) improved the mean error of a value head. A later affine correction raised the error on draws. A network that predicts larger margins can separate wins from losses while moving a drawn position further from zero. Measure both effects before using the prediction as a leaf value.

## Fit on a Separate Panel

Use `--sweep-training` with a calibration file and one of these [estimators](../../crates/burn/examples/othello/calibration.rs).

| Option | Regression Target | Features | Prediction |
| --- | --- | --- | --- |
| `--fit-heads` | Solved value | Network value and a constant | Fitted value |
| `--fit-context` | Solved value minus network value | Value, constant, log action count, concentration, and two interactions | Network value plus fitted correction |
| `--guard-draws` | Same residual | Same six features | Constrain the total squared error on calibration draws |
| `--fit-board` | Same residual | Context and board features | Optionally constrain the error on draws |
| `--fit-moves` | Same residual | Same board features | Also fit the probabilities of the legal moves |
| [`--fit-win-loss`](outcomes.md) | Signed outcome | Board features and a two-outcome policy | Bounded mean, with an optional second fit to protect draws |

Write `v` for the network value in the mover's coordinates, `n` for the number of legal actions, and `p` for their prior weights. The concentration `c = 1 − (Σ p)² / (n Σ p²)` is zero on a uniform policy. Multiplying all weights by a positive constant leaves it unchanged. Compute it after combining any symmetric views and before fitting the prior temperature. The last two features are `v ln(n)` and `v c`.

Each checkpoint gets a separate fit for roots and for child states where play continues. The ridge penalty is 0.25. Training on residuals lets the penalty favor keeping the network prediction. The [constraint](../design/learning.md#constrain-the-error-of-a-value-correction) applies separately in each fit. The solver checks the aggregate error on the marked rows. New positions can behave differently. Clamp the corrected value to the game's range and convert back to fixed player coordinates before backing it up.

For the policy, roots with distinct solved action values supervise a [single inverse temperature](../design/root.md#fit-an-update-to-held-out-roots) bounded by eight. The label is uniform on the optimal actions. Keep the original interior policy. The first four methods apply the same policy fit. Thus their cross entropy and direct policy recommendation agree. Recomputing the tree can still give a different action.

### Leave a Margin for Draws

The optional ratio `r` in `--guard-draws 0.9` changes the reference to `r v` for every position. Fit `target − r v`, then add the correction to `r v` at inference. Use the original value in the features. A draw has target zero, so the constraint on calibration draws becomes `Σ prediction² ≤ r² Σ v²`. The ratio lies in `[0, 1]`. Omitting it gives one and preserves the original objective. At zero the fit must predict exactly zero on the span of the protected features up to numerical precision. This is a calibration constraint. It gives no guarantee for unseen positions.

## Reproduce

Use the [two training schedules](smoothing.md#compare-two-training-schedules) and the same 12 pairs of initializations and shuffles. Run these commands after creating `record` and `out/s-rust.json`. To compare checkpoints on exactly the same rows, add the weight files together after `--checkpoints`. A reference checkpoint needs the same architecture and parameter layout. The runner itself needs only Rust.

```sh
"$compare" value-roots 8192 731923 > out/calibration.json
for seed in 530713 956791; do
  "$compare" value-roots 8192 "$seed" > "out/values-$seed.json"
done
for seed in 35977 586387; do
  "$compare" positions "out/moves-$seed" 1024 "$seed"
done

measure_calibrated_heads() {
  for seed in 530713 956791; do
    "$runner" --sweep-training "$record" --checkpoints out/s-rust.json \
      --calibrate out/calibration.json --positions "out/values-$seed.json" \
      "$@" --value-errors
  done
  for seed in 35977 586387; do
    "$runner" --sweep-training "$record" --checkpoints out/s-rust.json \
      --calibrate out/calibration.json --positions "out/moves-$seed/endgames-14.json" \
      "$@" --readouts --value-errors --budgets 8,32,128
  done
}
measure_calibrated_heads --fit-heads
measure_calibrated_heads --fit-context
measure_calibrated_heads --guard-draws
```

The raw comparison omits the calibration file and fitting option. The [runner](../../crates/burn/examples/othello/training/replay.rs) checks each test panel against the training record and calibration rows, including children and symmetric observations. For a paired comparison, first average the two test reports at the same initialization. There are two fits for each of six training sets. Average each pair of fits before computing a standard error across the six training sets. This measures variation across those sets, conditional on the fixed evaluation panels.

The two unfiltered panels contain 215 and 248 draws among 8,192 positions each. The fitted panel contains 255 draws. Mean squared errors use the full populations or the specified outcome subset. Policy cross entropy uses only the 3,670 and 3,638 informative roots. For actual play use two separate sets of 1,024 informative positions.

## Check Value Error and Play Separately

Use the deterministic Rust Winograd trainer and the separate-input JAX replay on [HW5](../../crates/bench/measurements/hardware.md). C uses 16 epochs and S uses 20 with the smoother teacher. The [schedule comparison](smoothing.md#compare-two-training-schedules) also changes the averaging window. These results compare the full recipes. The JAX runs can produce different final weights on repeated fits. The [combined-input reference](smoothing.md#check-the-strongest-replay) changes that computation and has its own timing comparison.

The columns through Win give mean squared errors. Draw, Loss and Win refer to the true outcome for the root player. Child draw uses drawn child positions. CE is the cross entropy of the policy at a decision with alternatives of different quality. Guarded uses the default ratio of one.

| Trainer | Fit | Root | Child | Draw | Child Draw | Loss | Win | CE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust C | Raw | 0.58378 | 0.59406 | 0.13181 | 0.14168 | 0.75032 | 0.48971 | 1.99274 |
| JAX C | Raw | 0.58032 | 0.59117 | 0.13282 | 0.14340 | 0.74713 | 0.48582 | 1.99273 |
| Rust S | Raw | 0.56040 | 0.56844 | 0.14442 | 0.15120 | 0.75511 | 0.44482 | 1.98806 |
| JAX S | Raw | 0.55953 | 0.56871 | 0.14380 | 0.15191 | 0.75107 | 0.44616 | 1.98726 |
| Rust C | Affine | 0.56114 | 0.56884 | 0.21133 | 0.22147 | 0.72333 | 0.46505 | 1.98778 |
| JAX C | Affine | 0.55857 | 0.56704 | 0.21236 | 0.22300 | 0.72117 | 0.46201 | 1.98798 |
| Rust S | Affine | 0.54089 | 0.54801 | 0.21909 | 0.22856 | 0.70328 | 0.44326 | 1.98751 |
| JAX S | Affine | 0.53982 | 0.54823 | 0.21791 | 0.22839 | 0.70097 | 0.44306 | 1.98699 |
| Rust C | Context | 0.53623 | 0.53779 | 0.19844 | 0.20195 | 0.69174 | 0.44426 | 1.98778 |
| JAX C | Context | 0.53408 | 0.53661 | 0.19880 | 0.20369 | 0.69008 | 0.44163 | 1.98798 |
| Rust S | Context | 0.52068 | 0.52220 | 0.20544 | 0.20869 | 0.67441 | 0.42882 | 1.98751 |
| JAX S | Context | 0.51956 | 0.52227 | 0.20511 | 0.20853 | 0.67284 | 0.42797 | 1.98699 |
| Rust C | Guarded | 0.55129 | 0.55624 | 0.14241 | 0.13824 | 0.69190 | 0.47324 | 1.98778 |
| JAX C | Guarded | 0.54870 | 0.55439 | 0.14298 | 0.14015 | 0.68981 | 0.47014 | 1.98798 |
| Rust S | Guarded | 0.53237 | 0.53752 | 0.15417 | 0.14928 | 0.67402 | 0.45207 | 1.98751 |
| JAX S | Guarded | 0.53177 | 0.53763 | 0.15357 | 0.14942 | 0.67186 | 0.45254 | 1.98699 |

For Rust S, context reduces overall root error by 0.03971 ± 0.00333 but raises draw error by 0.06102 ± 0.00377 relative to the raw network. Protecting draws retains a reduction of 0.02802 ± 0.00230 overall. Draw error still rises by 0.00975 ± 0.00150 at roots and falls by 0.00192 ± 0.00073 at children. JAX S has the same issue at roots, an increase of 0.00977 ± 0.00105. This motivates testing a smaller reference on fresh panels.

The next table counts optimal moves per 1,024 decisions. One ply evaluates the children. The other three columns report the move played after search. Regret sums the difference between the best and played returns at 128 visits. Recovered and dropped count transitions into and out of the optimal set as the budget rises from 32 to 128.

| Trainer | Fit | One Ply | 8 | 32 | 128 | Regret | Recovered | Dropped |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust C | Raw | 776.38 | 800.25 | 822.33 | 833.42 | 315.42 | 46.13 | 35.04 |
| JAX C | Raw | 777.17 | 799.88 | 822.08 | 833.58 | 315.38 | 47.13 | 35.63 |
| Rust S | Raw | 785.38 | 807.21 | 826.88 | 837.63 | 306.54 | 46.17 | 35.42 |
| JAX S | Raw | 786.71 | 806.54 | 827.96 | 841.29 | 301.25 | 48.13 | 34.79 |
| Rust C | Affine | 776.08 | 800.04 | 819.08 | 828.46 | 325.17 | 47.67 | 38.29 |
| JAX C | Affine | 776.88 | 799.25 | 818.88 | 829.54 | 322.54 | 47.17 | 36.50 |
| Rust S | Affine | 785.17 | 807.92 | 825.71 | 835.79 | 310.04 | 46.00 | 35.92 |
| JAX S | Affine | 786.58 | 807.21 | 826.21 | 839.38 | 305.04 | 47.13 | 33.96 |
| Rust C | Context | 819.25 | 826.42 | 850.83 | 863.42 | 257.71 | 46.25 | 33.67 |
| JAX C | Context | 820.79 | 826.54 | 849.63 | 865.25 | 255.08 | 48.92 | 33.29 |
| Rust S | Context | 822.17 | 830.33 | 854.04 | 868.83 | 247.67 | 47.04 | 32.25 |
| JAX S | Context | 827.13 | 830.33 | 855.17 | 870.21 | 246.25 | 45.96 | 30.92 |
| Rust C | Guarded | 821.17 | 827.33 | 853.79 | 867.83 | 248.75 | 46.08 | 32.04 |
| JAX C | Guarded | 822.63 | 826.92 | 851.21 | 866.92 | 251.75 | 48.50 | 32.79 |
| Rust S | Guarded | 825.79 | 830.79 | 854.83 | 870.42 | 244.38 | 47.92 | 32.33 |
| JAX S | Guarded | 829.29 | 831.50 | 856.92 | 871.33 | 243.88 | 45.79 | 31.38 |

On Rust S the guarded fit gains 32.79 ± 1.68 optimal moves at 128 visits. It improves play more than the unconstrained context fit despite having a higher overall prediction error. Even here the larger budget drops 32.33 previously correct moves and recovers 47.92. Judge a change in the backup on the paired move outcomes as well as on the value error.

At the same guarded S settings, Rust trails JAX by 3.50 ± 1.14 moves at one ply, 0.71 ± 0.63 at 8 visits, 2.08 ± 0.95 at 32 and 0.92 ± 2.58 at 128. The last comparison is too imprecise to establish equivalence. Relative to the shorter JAX C schedule, Rust S gains 3.50 ± 2.39 at 128. Each uncertainty above is one paired standard error across six training sets.

## Compare Combined Training on Fresh Panels

Use all 12 checkpoints from the [combined timing run](smoothing.md#keep-fitted-weights-on-the-gpu). For JAX take the last export from the device timer with default (J) or deterministic (D) operations. For each seed use one Rust checkpoint (R). All use schedule S.

Choose the guard before this comparison. The selection run uses the first six initializations, a separate concatenation of two 2,048-root panels and the same 8,192 calibration examples as above. For R, unconstrained context correction moves root MSE from 0.5644 to 0.5260 but raises draw MSE from 0.1659 to 0.2347. At ratios 1, 0.9 and 0.8 the pairs of root and draw errors are (0.5382, 0.1755), (0.5518, 0.1434) and (0.5713, 0.1144). Use 0.9 for all three trainers, aiming to improve both errors.

For testing, replace the two `value-roots` seeds above with 4017541 and 3427483. Each panel contains 8,192 positions, including 267 and 239 draws respectively. Use independent `positions` seeds 327857 and 4572149 for the two panels of 1,024 solved decisions. Use `--guard-draws 0.9` with the original calibration file. Omit both that flag and `--calibrate` for the raw control. Average each metric across panels, then across both initializations for each training set. Report means over the six training sets and one standard error of **paired** differences across those sets.

| Fit | Guard | Policy CE | Root MSE | Child MSE | Draw MSE | Child Draw MSE | Win MSE | Loss MSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | Off | 1.98729 | 0.56031 | 0.56901 | 0.15661 | 0.14695 | 0.44671 | 0.75302 |
| J | Off | 1.98698 | 0.56015 | 0.56854 | 0.15720 | 0.14700 | 0.44336 | 0.75734 |
| D | Off | 1.98688 | 0.56120 | 0.56811 | 0.15809 | 0.14715 | 0.43834 | 0.76703 |
| R | 0.9 | 1.98676 | 0.54480 | 0.55241 | 0.13674 | 0.11867 | 0.47553 | 0.67481 |
| J | 0.9 | 1.98651 | 0.54458 | 0.55193 | 0.13556 | 0.11871 | 0.47605 | 0.67361 |
| D | 0.9 | 1.98656 | 0.54524 | 0.55242 | 0.13685 | 0.11804 | 0.47621 | 0.67493 |

The guard reduces average error and draw error for all three. All three also have larger error on wins. On guarded models the R minus J differences are 0.00024 ± 0.00041 in CE, 0.00022 ± 0.00177 at roots and 0.00048 ± 0.00170 at children.

| Fit | Guard | One Ply | 8 | 32 | 128 | Regret | Recovered | Dropped |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | Off | 766.75 | 787.63 | 806.75 | 821.92 | 328.46 | 51.08 | 35.92 |
| J | Off | 763.50 | 787.88 | 806.58 | 823.92 | 323.08 | 51.54 | 34.21 |
| D | Off | 765.17 | 787.21 | 804.08 | 821.46 | 329.92 | 52.21 | 34.83 |
| R | 0.9 | 803.58 | 809.88 | 837.25 | 861.13 | 258.54 | 53.83 | 29.96 |
| J | 0.9 | 804.00 | 811.67 | 838.92 | 862.29 | 256.50 | 53.38 | 30.00 |
| D | 0.9 | 805.83 | 810.29 | 840.33 | 860.96 | 258.75 | 52.29 | 31.67 |

At 128 visits R gains 39.21 correct moves per panel after calibration. Its guarded difference is −1.17 ± 2.68 relative to J and +0.17 ± 2.49 relative to D. At 32 visits R trails D by 3.08 ± 1.22. Even at 128 visits the search spoils roughly 30 previously correct moves. The experiment leaves room for both a better evaluation and a better way to choose from the search evidence.

## Fit Features of the Board and Moves

Use the same network and solved labels. The [board adapter](../../crates/burn/examples/othello/calibration/board.rs) adds powers of the network value, disc and frontier counts, anchored edges, empty corners and the moves available to each side. All 23 features are invariant under the eight rotations and reflections. Compute them directly from the two bit planes. Fit the interior and root separately as before.

With `--fit-moves`, replace temperature scaling at the root with [a linear policy](../../src/learning/linear/_policy.rs). A move gets its original probability times an exponential score, normalized across the legal moves. Features include the log prior relative to its peak, the location, neighbors, and number of discs that flip. Excluded actions keep zero mass. Use the same uniform label over optimal actions and a ridge penalty of 2. No successor evaluation or solver call occurs in the correction. The board features belong to this example. Both fits use general Rust estimators.

Both options accept a draw RMSE ratio. Omitting the ratio leaves the fit unconstrained. Use the same calibration file as above. Compare the first six initializations, two 2,048-root `value-roots` samples combined, and one 1,024-decision `positions` sample per checkpoint. Both generators use seeds 161803 and 974873. Alternate decision panels by initialization, starting with 161803. These are selection data.

| Rust S | Root MSE | Child MSE | Draw MSE | Child Draw MSE | Policy CE | One Ply | 8 | 32 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `--guard-draws 0.9` | 0.55179 | 0.54904 | 0.14342 | 0.11065 | 1.98748 | 815.67 | 813.00 | 842.83 | 865.67 |
| `--fit-board 0.9` | 0.37393 | 0.38142 | 0.11753 | 0.11048 | 1.98748 | 870.67 | 857.17 | 894.00 | 913.33 |
| `--fit-moves 0.9` | 0.37393 | 0.38142 | 0.11753 | 0.11048 | 1.94109 | 870.67 | 866.17 | 902.67 | 918.67 |
| `--fit-moves` | 0.37157 | 0.37330 | 0.12638 | 0.13559 | 1.94109 | 863.33 | 863.33 | 899.17 | 913.67 |

The board accounts for 47.67 more correct moves at 128 visits. Correcting the prior adds 5.33 more. Fitting freely gives lower overall error yet costs five moves and raises child draw error.

Fix `--fit-moves 0.9` and evaluate R, J and D from the combined run on two new panels each. In `measure_calibrated_heads` and its generation commands replace the value seeds with 8022739 and 1753279 and the decision seeds with 1907533 and 6090527. Run `measure_calibrated_heads --fit-moves 0.9` with the corresponding weights for each of the 12 initializations. The two 8,192-root panels contain 233 and 235 draws. Use both 1,024-decision panels for every model. Each trainer uses the same Rust calibration and search.

| Trainer | Policy CE | Root MSE | Child MSE | Draw MSE | Child Draw MSE | Win MSE | Loss MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 1.94443 | 0.36891 | 0.37936 | 0.13047 | 0.10987 | 0.32398 | 0.45006 |
| J | 1.94445 | 0.36893 | 0.37912 | 0.12944 | 0.11041 | 0.32387 | 0.45036 |
| D | 1.94458 | 0.36864 | 0.37916 | 0.12915 | 0.10943 | 0.32348 | 0.45022 |

| Trainer | Direct | One Ply | 8 | 32 | 128 | Regret | Recovered | Dropped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 816.63 | 878.96 | 879.83 | 907.75 | 923.83 | 153.17 | 37.08 | 21.00 |
| J | 815.79 | 881.00 | 879.42 | 908.79 | 923.33 | 154.67 | 37.04 | 22.50 |
| D | 817.25 | 879.79 | 878.88 | 907.17 | 920.67 | 159.00 | 36.58 | 23.08 |

The paired differences R minus J at 8, 32 and 128 visits are +0.42 ± 0.73, −1.04 ± 0.69 and +0.50 ± 1.49. Relative to D they are +0.96 ± 0.92, +0.58 ± 1.06 and +3.17 ± 1.59. Use one paired standard error over six training sets. The tests leave the sign uncertain for several metrics. Compare corrections within the selection table. The earlier test panels used other positions.
