# Fit a Decision Rule from Search Results

More visits can turn a correct recommendation into a mistake. A rule that almost never changes its move will also miss opportunities to repair mistakes. Compare the two directions separately on the same positions. The [earlier comparison](symmetry.md#count-both-kinds-of-reversal) changes how the tree is read at a fixed temperature. This experiment also learns which evidence to trust.

## Train on Differences within Each Root

[`Linear::fit_advantages`](../../src/learning/linear/_advantages.rs) fits relative action scores. For each root, center features and labels at their means and minimize the mean squared residual over actions. Add the resulting losses across roots and a squared weight penalty. Adding a different constant to the labels of every action in a root leaves the fit unchanged. The resulting scores can rank actions of the same decision. To predict the state value, supply a separate baseline.

The identity behind the fit is that the mean squared deviation from a mean equals the sum of all unordered squared differences divided by the square of the group size. The implementation updates the mean as it reads each group. When `k` actions have been read out of `n`, multiply the difference between the next action and the running mean by `sqrt(k / ((k+1) × n))`. Feed that contrast to the same triangular solve as [`Linear::fit`](../../src/learning/linear.rs). A forced decision contributes no contrast.

In [Othello](../../crates/burn/examples/othello/decisions/explain/ranking.rs), fit two outputs together. One label is the solved outcome from the mover's perspective. The other is one for each optimal move and zero for every other move. A fit can see two losses at a root whose winning move was never visited. All fitted scores can then tie even though the position has a unique optimal move. The [decision rule](../../src/root/_selection.rs) keeps the search recommendation when it ties for first. This applies to each output independently. If the recommended action falls below the maximum, the first highest-scoring action wins. A one-unit change in the last bit of a score can break the tie.

Each visited action supplies seven features from the retained tree.

1. Log prior, with a floor of 10⁻¹² for this feature.
2. Log visit count.
3. Backed-up branch value.
4. Value using the first prediction on each continuation.
5. Value mixing predictions and continuation values equally.
6. Value under `TreePolicy::PREDICTED`.
7. Whether search recommended the action.

Use a penalty of 0.25 and a separate fit per budget and network. If no calibration root contains an alternative, keep the played move. Read all recommendations for a report before grading them against the solver. The three methods share a search. The teacher labels and fitting costs belong to calibration.

### Bound Calibration Work

A training root with the same outcome for every legal action contributes no contrast to the ranking fits used here. It was already excluded from all four objectives. Skip the search on that root, retaining the original seed of every remaining position. On the evaluation panel search **all** positions before reading their labels. Process at most 512 trees at a time and retain only the feature rows. Keep inference at a fixed batch size of 128 even for the tail. A final batch with just one row can switch a CPU matrix product to a matrix-vector product with different rounding.

On one AArch64 rerun with Rust initialization 6500, [reply features](outcomes.md), a 0.85 draw ratio and the 1,024 positions of selection panel 4, 3,574 of 8,192 calibration roots needed searches. All 27 decision lines over three budgets and eight prediction diagnostics matched the original run exactly. User CPU time fell from 610.8 to 328.9 seconds. Concurrent jobs differed, so treat this as a single comparison.

## Read Several Rules in One Pass

For a set of fitted scores, [`root::preferred_maxima`](../../src/root/_selection.rs) accepts an iterator of actions and fixed-size score arrays. It returns one action per column and takes no policy storage. Pass the search recommendation as the preferred action to preserve a tie at the maximum. The [experiment](../../crates/burn/examples/othello/decisions/explain/ranking.rs) uses this to select four decisions per feature set, including a constant column when a fit had no preference pairs.

[`Outcome::revalue_many`](../../src/search/_outcome/_revalue/_many.rs) visits the retained tree once, starting from the available root actions with completed visits. Each row includes the original statistics and one value per rule. Excluding a previously visited action removes the entire row. Each rule handles incomplete decisions, chance outcomes, and trace decay independently. An invalid column fails the entire read.

```rust
let visits = TreeRule::from(Rule::Visits);
let rows = tree.revalue_many([
    TreePolicy::PREDICTED.interior,
    visits.with_trace_decay(0.5),
    visits.with_trace_decay(0.),
])?;
for row in rows {
    let [deep, mixed, shallow] = row.values;
    println!("{:?} {deep:?} {mixed:?} {shallow:?}", row.action);
}
```

The [ranking example](../../crates/burn/examples/othello/decisions/explain/ranking.rs) uses these three columns. For complete labels, [the policy comparison](../../crates/burn/examples/othello/decisions/explain/readouts.rs) passes 17 policies to `tree_targets_many`. The eight distinct interior rules share a traversal. Each root choice receives its own copy of the original prior, including any uniform fallback after masking. Results follow the input order.

```sh
cargo test --release --locked -p arbolearn --lib -- profile_shared_traversal \
  --ignored --nocapture --test-threads=1
```

On one Arm worker, read the same Othello tree with uniform predictions and zero root noise. Compare each column to a separate read before timing. Rotate the call order, discard three rounds, and report the median of 31 rounds in microseconds per tree. Each round reads `16384 / visits` trees per method.

| Visits | Three Reads and Action Statistics | Three Reads | One Shared Read |
| ---: | ---: | ---: | ---: |
| 8 | 2.212 | 1.842 | 0.975 |
| 32 | 8.525 | 8.166 | 3.725 |
| 128 | 32.151 | 31.794 | 15.741 |
| 1,024 | 257.821 | 257.761 | 123.056 |

These times cover extraction only. They exclude search, prediction, the linear fit, and action selection. The earlier ranking experiments below used separate traversals and resolved exact score ties in stored order. The current version preserves the search recommendation on a tie.

## Check on a Second Selection Set

Use the [same trainer and runner](symmetry.md#reproduce). The following example uses one of four initializations on [HW5](../../crates/bench/measurements/hardware.md). The Rust fit needs no Python runtime. The JAX controls use the separate [replay script](../../crates/bench/compare/training/replay.py).

```sh
"$compare" positions out/train-rank 1000 100987
"$compare" positions out/calibration 1024 560091
"$compare" positions out/select-rank 1024 974873
record=out/rank-16.json
"$runner" --benchmark-packed out/train-rank/endgames-14.json 256 64 2 16 children 3 \
  winograd --d4-cycle --init-seed 3700 --shuffle-seed 203501 > "$record"
"$runner" --refit-training "$record" --repeat 3 --math winograd \
  --warmup 24 --peak-rate 0.0024 --average 32 4 > out/rank-model.json
"$runner" --sweep-training "$record" out/rank-model.json \
  --calibrate out/calibration/endgames-14.json --positions out/select-rank/endgames-14.json \
  --fit-readout --value-errors --budgets 8,32,128
```

Use training seeds 100987 and 150217. On the first set use initializations 3700 and 3702 with shuffle seeds 203501 and 203503. On the second set use 3704 and 3706 with the same two shuffles. The 14-epoch Rust model averages 32 checkpoints and the 14-epoch JAX model averages 12. Keep the same peak rate and averaging interval for all three models.

Each entry averages four runs on 1,024 selection positions. The budget columns count optimal moves. Regret sums the loss in outcome at 128 visits. Recovered and dropped count transitions between 32 and 128 visits.

| Fit | Decision | 8 | 32 | 128 | Regret | Recovered | Dropped |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust 14 | Played | 779.25 | 807.25 | 819.25 | 323.50 | 48.00 | 36.00 |
| Rust 14 | Outcome | 780.50 | 803.75 | 822.00 | 319.00 | 47.25 | 29.00 |
| Rust 14 | Optimal | 779.25 | 805.00 | 822.25 | 317.50 | 47.50 | 30.25 |
| JAX 14 | Played | 778.25 | 800.75 | 821.25 | 322.75 | 50.75 | 30.25 |
| JAX 14 | Outcome | 780.25 | 802.50 | 822.25 | 320.25 | 48.00 | 28.25 |
| JAX 14 | Optimal | 780.25 | 803.00 | 824.75 | 317.00 | 49.00 | 27.25 |
| Rust 16 | Played | 785.75 | 813.50 | 834.00 | 298.25 | 48.50 | 28.00 |
| Rust 16 | Outcome | 786.75 | 811.00 | 831.75 | 304.25 | 48.75 | 28.00 |
| Rust 16 | Optimal | 786.25 | 812.00 | 833.75 | 300.00 | 47.75 | 26.00 |

Fitting to optimality recovered about three extra moves at 128 visits for the two shorter fits. On the longer fit it prevented two drops but also lost 0.75 recoveries and started from 1.5 fewer optimal moves at 32 visits. The net difference at 128 was −0.25. Keep the learned decisions optional and report the original move as the primary comparison.

## Calibrate the Model before Search

The [head experiment](../../crates/burn/examples/othello/calibration.rs) can change which branches receive visits. Use a separate calibration panel. Fit [one policy coefficient](priors.md) in the interval from zero through eight using log probabilities on the model's positive support. Give equal target weight to all optimal moves. Fit one linear map for the mover's value at the root and another for the mover at each child where play continues. Each has a slope, an intercept, and a ridge penalty of 0.25. Bound the adjusted values between −1 and 1. Apply the child map below the root and retain the original policy there. This extrapolates the child fit to deeper positions.

```sh
"$runner" --sweep-training "$record" out/rank-model.json \
  --calibrate out/calibration/endgames-14.json --positions out/select-rank/endgames-14.json \
  --fit-heads --readouts --value-errors --budgets 8,32,128
```

Apply the adjustment after averaging any requested symmetry views. The fit uses only its own panel. Omit `--calibrate` and `--fit-heads` for the control. To fit a ranking on searches with adjusted heads, pass `--fit-heads --fit-readout`. Both fits use the same calibration positions. This can make scores on those positions optimistic. Evaluate the entire procedure on a separate test panel. With `--fit-heads --readouts` the search decisions use fixed rules.

## Paired Training and Search on New Panels

Lock the schedules on the [first selection panel](symmetry.md#compare-a-longer-fit-with-a-faster-one) before opening two more panels of 1,024 positions each (922377 and 453811). The second selection set above uses a different 16-epoch fit. Here use the following three settings with *both* trainers. Each warms up for 24 updates and averages the last checkpoints at intervals of four. A cosine tail ends at 0.0015.

| Schedule | Epochs | Updates | Peak Rate | Averaged | Tail Steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 14 | 325 | 0.0024 | 32 | 0 |
| B | 14 | 325 | 0.0024 | 24 | 48 |
| C | 16 | 372 | 0.0027 | 24 | 96 |

For run `i` from 0 through 11, use initialization `5200 + i`. Cycle through training seeds 100987, 150217, 734901, and 628703. Use shuffle seed `726311 + floor(i / 4)`. Each archive contains 1,000 positions with 256 held out. The two horizons share starting weights, inputs, labels, positions and the first 325 updates, including both lists of batch indices and the original training losses. The replay schedule then changes the update rates. The Rust runner checks calibration and evaluation splits against the record and one another, including symmetries and child positions.

This reproduces run 0 of schedule C. Use the two 14-epoch settings for the controls, omitting `--cosine` for A. For the timing comparison use [the JAX replay](../../crates/bench/compare/training/replay_jax.py) at highest precision, starting with the same weights for every fit.

```sh
for seed in 922377 453811; do
  "$compare" positions "out/test-$seed" 1024 "$seed"
done
record=out/c-5200.json
"$runner" --benchmark-packed out/train-rank/endgames-14.json 256 64 2 16 children 7 \
  winograd --d4-cycle --init-seed 5200 --shuffle-seed 726311 > "$record"
set -- --warmup 24 --peak-rate 0.0027 --average 24 4 --cosine 96 0.0015
"$runner" --refit-training "$record" --repeat 7 --math winograd "$@" > out/c-rust.json
PYTHONPATH=crates/bench/compare/python python3 crates/bench/compare/training/replay.py "$record" \
  --device gpu --precision highest "$@" --export out/c-jax.json
for seed in 922377 453811; do
  set -- --sweep-training "$record" --checkpoints out/c-rust.json out/c-jax.json \
    --positions "out/test-$seed/endgames-14.json"
  "$runner" "$@" --readouts --value-errors --budgets 8,32,128
  "$runner" "$@" --calibrate out/calibration/endgames-14.json \
    --fit-readout --value-errors --budgets 8,32,128
done
```

The HW5 runs used JAX 0.12.2. Rotate the schedules and alternate the trainer order. Drop the first fit. Time is the mean of twelve medians in milliseconds. P95 is the nearest rank over 84 warm measurements. Preparation and scoring are separate. Use the last export and the mean of its final 23 training losses. Spread is the mean maximum absolute weight difference across repeated fits relative to the last export, including the cold run. All repeated Rust exports matched exactly.

| Fit | Time | P95 | Last Loss | Mean Loss | Spread | Policy CE | Root MSE | Child MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust A | 365.36 | 382.16 | 2.58779 | 2.63903 | 0 | 1.97107 | 0.56316 | 0.76267 |
| JAX A | 474.50 | 514.06 | 2.59356 | 2.63341 | 0.18520 | 1.97150 | 0.56599 | 0.76229 |
| Rust B | 364.79 | 385.42 | 2.57117 | 2.62481 | 0 | 1.97250 | 0.56073 | 0.76330 |
| JAX B | 462.74 | 499.81 | 2.57337 | 2.62246 | 0.20626 | 1.97293 | 0.55758 | 0.76350 |
| Rust C | 415.79 | 436.55 | 2.56012 | 2.57819 | 0 | 1.97515 | 0.53028 | 0.75624 |
| JAX C | 549.45 | 584.58 | 2.57952 | 2.57688 | 0.24782 | 1.97374 | 0.53753 | 0.75500 |

Search uses one view. Each reported count is the mean per panel over the 12 fits and two panels. Direct selects from the policy. One ply evaluates each child. The remaining columns use the move that search played.

| Fit | Direct | One Ply | 8 | 32 | 128 | Regret at 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust A | 780.67 | 778.38 | 797.17 | 812.63 | 819.13 | 337.25 |
| JAX A | 779.17 | 779.54 | 797.63 | 815.00 | 821.25 | 332.58 |
| Rust B | 778.29 | 777.58 | 797.50 | 814.13 | 819.00 | 336.13 |
| JAX B | 780.71 | 776.96 | 798.13 | 813.21 | 820.54 | 333.71 |
| Rust C | 779.50 | 781.63 | 803.29 | 822.92 | 830.29 | 315.83 |
| JAX C | 778.79 | 781.42 | 802.92 | 821.29 | 830.04 | 316.88 |

Rust C saved 46.95 ± 9.77 ms against JAX B and gained 9.75 ± 2.37 optimal moves at 128 visits. Its policy cross entropy increased by 0.00223 ± 0.00111. Against JAX C the saving was 133.67 ± 8.67 ms. The move difference fell to +0.25 ± 2.32. The changes in cross entropy, root MSE and child MSE were +0.00142 ± 0.00086, −0.00725 ± 0.00391 and +0.00124 ± 0.00123. These are paired standard errors across the twelve runs after averaging both panels within each run. The runs reuse four training sets and both report panels. The differences do not establish equivalence.

### Separate Recovery from Regression

For C only, refit the two rankings on 1,024 positions at seed 560091 for every network and budget. As a control, the raw move, prediction errors and one-ply recommendation counts matched the earlier run without a ranking.

| Trainer | Decision | 8 | 32 | 128 | Regret | Recovered | Dropped |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | Played | 803.29 | 822.92 | 830.29 | 315.83 | 45.21 | 37.83 |
| Rust | Outcome | 803.75 | 823.46 | 833.00 | 311.67 | 43.71 | 34.17 |
| Rust | Optimal | 803.83 | 823.33 | 832.58 | 312.63 | 44.21 | 34.96 |
| JAX | Played | 802.92 | 821.29 | 830.04 | 316.88 | 45.75 | 37.00 |
| JAX | Outcome | 804.08 | 822.42 | 833.21 | 311.33 | 42.42 | 31.63 |
| JAX | Optimal | 804.42 | 821.25 | 833.46 | 310.71 | 44.75 | 32.54 |

For Rust the outcome ranking prevented 3.66 drops from 32 to 128 visits, at the cost of 1.50 fewer recoveries. It also started from 0.54 more correct choices at 32. Its net gain at 128 was 2.71 ± 1.37 moves. For JAX the same gain was 3.17 ± 1.09. The ranking still drops more than 30 correct decisions on average. Applications with a safety constraint should measure this separately from average reward and consider [validation against a baseline](validation.md).

### Fit Both Heads on the Decision Panel

Use the same fits and the ranking command above with `--fit-heads` immediately before `--fit-readout`. Run A and B as well. The table measures the effect of calibrating the same network after training. Played gives the original search choice at 128 visits with the adjusted predictions. Outcome and Optimal change only the final ranking. Regret uses Played.

| Fit | Policy CE | Root MSE | Child MSE | Played | Outcome | Optimal | Regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust A | 1.97036 | 0.06280 | 0.76042 | 819.42 | 823.71 | 823.17 | 336.33 |
| JAX A | 1.97083 | 0.06274 | 0.75928 | 820.96 | 822.96 | 823.13 | 334.29 |
| Rust B | 1.97163 | 0.06281 | 0.76101 | 821.54 | 823.42 | 823.79 | 332.33 |
| JAX B | 1.97216 | 0.06279 | 0.76102 | 821.58 | 822.79 | 823.42 | 332.58 |
| Rust C | 1.97135 | 0.06275 | 0.75420 | 832.33 | 833.88 | 833.54 | 313.67 |
| JAX C | 1.97046 | 0.06263 | 0.75341 | 831.54 | 832.96 | 832.88 | 314.54 |

For Rust C the mean coefficient on log policy was 0.779. The mean root map was `0.132 x + 0.896` and the interior map was `1.004 x − 0.033`. Cross entropy fell by 0.00381 ± 0.00141, child MSE by 0.00204 ± 0.00042. Search gained 2.04 ± 1.70 optimal moves at 128 visits. Both trainers benefited. JAX C retained a small lead in cross entropy and child MSE.

The root error here measures a selected population. The decision generator requires two moves with different outcomes. A forced loss can never enter the panel. An intercept near 0.9 therefore predicts a high fraction of the root labels even without looking at a board. Keep the root and interior maps separate, and check calibration on the distribution in which the model will play.

### Check Predictions before Filtering on Outcomes

For a standalone `--value-errors` report, pass a [panel that keeps forced losses](training.md#keep-forced-losses). Both `--positions` and `--calibrate` with `--fit-heads` accept these positions. Checks on histories, label order, and separation of panels still apply. A row needs at least two legal actions. Every root contributes to the value fit and error. All children that continue play contribute to the interior fit and error. Only roots with different action outcomes contribute to policy fitting, cross entropy, ranking examples, and one-ply accuracy. Search benchmarks still require decision positions for evaluation.

```sh
"$compare" value-roots 2048 560091 > out/all-fit.json
"$compare" value-roots 2048 418993 > out/all-test.json
set -- --sweep-training "$record" --checkpoints out/c-rust.json out/c-jax.json \
  --positions out/all-test.json
"$runner" "$@" --value-errors
"$runner" "$@" --calibrate out/calibration/endgames-14.json --fit-heads --value-errors
"$runner" "$@" --calibrate out/all-fit.json --fit-heads --value-errors
```

### What Happens to the Forced Losses

Repeat the last three commands for value panels 922377, 453811, and 418993. The first two seeds share games with the decision tests above. Treat them as different samples from those streams, with overlap. The third uses a new stream. For each of the same twelve initializations, average the three panels equally. Each has 2,048 roots, with 802, 823, and 806 losses respectively. There are 890, 910, and 936 decisions with at least two different outcomes. Only those decisions enter the policy cross entropy (CE). The value error at children includes every continuing child.

Compare raw predictions with two separate fits. The decision fit uses 1,024 positions with differing outcomes. The full fit uses 2,048 positions from the same seed, including 836 losses and 900 decisions. Use each trainer's own predictions to fit the maps. This measures how well each model responds to the same procedure.

| Training | Calibration | Root MSE | Child MSE | Policy CE | Loss MSE | Draw MSE | Win MSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust A | Raw | 0.60196 | 0.61001 | 1.97523 | 0.78783 | 0.12435 | 0.49930 |
| JAX A | Raw | 0.60291 | 0.61076 | 1.97531 | 0.78505 | 0.12310 | 0.50295 |
| Rust A | Full | 0.57501 | 0.58029 | 1.97487 | 0.75324 | 0.21070 | 0.47151 |
| JAX A | Full | 0.57486 | 0.57966 | 1.97502 | 0.75370 | 0.21177 | 0.47104 |
| Rust C | Raw | 0.58557 | 0.59076 | 1.97866 | 0.79568 | 0.13983 | 0.46450 |
| JAX C | Raw | 0.58182 | 0.58903 | 1.97778 | 0.77890 | 0.13839 | 0.46961 |
| Rust C | Decision | 1.41226 | 0.59428 | 1.97511 | 3.49881 | 0.83204 | 0.00453 |
| JAX C | Decision | 1.41079 | 0.59233 | 1.97471 | 3.49522 | 0.83009 | 0.00455 |
| Rust C | Full | 0.56481 | 0.56722 | 1.97521 | 0.74671 | 0.22014 | 0.45787 |
| JAX C | Full | 0.56087 | 0.56504 | 1.97489 | 0.73868 | 0.21786 | 0.45666 |

For Rust C the average root map changes to `1.297 x − 0.041`, and the child map to `1.257 x + 0.044`. The mean temperature coefficient is 0.776. Relative to the raw model, both value errors fall on every training seed. The draw error rises. The loss and draw results explain why selecting a model by the filtered root MSE would be misleading. Against the JAX C full fit, Rust has higher root MSE by 0.00394 ± 0.00153 and higher child MSE by 0.00218 ± 0.00142. Here ± is one standard error across paired seed averages. The same positions and four training sets recur, so the errors describe training variation on these panels.

### Rank Actions after Full Calibration

Apply `--calibrate out/all-fit.json --fit-heads --fit-readout --budgets 8,32,128` to schedule C with each of the two original decision tests. Average the two reports for each training seed before comparing trainers. The last three columns show regret at 128 visits and counts of recoveries and drops from 32 to 128.

| Trainer | Rule | 8 | 32 | 128 | Regret | Recoveries | Drops |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | Played | 802.67 | 819.29 | 825.46 | 324.92 | 46.63 | 40.46 |
| Rust | Outcome | 803.04 | 821.25 | 832.38 | 312.92 | 44.08 | 32.96 |
| Rust | Optimal | 803.29 | 820.96 | 831.42 | 314.83 | 43.92 | 33.46 |
| JAX | Played | 802.50 | 819.79 | 825.17 | 325.71 | 45.67 | 40.29 |
| JAX | Outcome | 803.71 | 821.08 | 831.21 | 315.50 | 43.21 | 33.08 |
| JAX | Optimal | 804.38 | 821.96 | 831.13 | 314.83 | 44.42 | 35.25 |

For Rust the outcome fit improves 128-visit play by 6.92 ± 1.24 optimal moves out of 1,024. Eleven of twelve seed averages improve. It prevents 7.50 drops but also gives up 2.54 recoveries. Its advantage over JAX with the same method is 1.17 ± 1.46 optimal moves, too small to distinguish from run variation here. The comparison used the original first-maximum convention for any exact ties in the fitted scores.

[Changing the training policy](smoothing.md) tests whether a student gains more from the relative scores of the legal actions and what this costs in training time. It keeps the test policy and solver values fixed.

## Rank after Fitting Board and Move Features

Use the [combined checkpoints](smoothing.md#keep-fitted-weights-on-the-gpu) from the twelve training runs and the [board calibration](calibration.md#fit-features-of-the-board-and-moves) with ratio 0.9. R is the Rust fit. J and D use the last JAX checkpoint of the device timer with default and deterministic operations. Rust fits the heads, searches, and ranks actions for every checkpoint. The same 8,192 calibration roots from seed 731923 serve both fits, so the ranking observes in-sample predictions during training. The test roots are separate from both fits.

On the six selection runs the played action solves 866.17, 902.67 and 918.67 of 1,024 positions at the three budgets. Choose the outcome fit before the test. It gets 875.17, 903.50 and 919.83. A policy fit on the same features gets 873.83, 903.50 and 919.33. The latter minimizes cross entropy to a uniform distribution over visited optimal moves. A root with no such move has no target for this fit.

Use the [training setup](smoothing.md#compare-two-training-schedules) to set `compare`, `record` and `runner`. Run the following for each set of weights. The commands use `jq` to concatenate two files of positions. The learned rule has no dependency on this tool.

```sh
"$compare" value-roots 8192 731923 > out/calibration.json
for seed in 7907123 8332087; do
  "$compare" positions "out/test-$seed" 1024 "$seed"
done
jq -s add out/test-{7907123,8332087}/endgames-14.json > out/test.json
"$runner" --sweep-training "$record" out/s-rust.json \
  --calibrate out/calibration.json --positions out/test.json \
  --fit-moves 0.9 --fit-readout --budgets 8,32,128
```

Report counts per 2,048 positions. Regret sums the gap to the optimal outcome at 128 visits. Recoveries and drops compare 32 and 128 visits.

| Trainer | Readout | 8 | 32 | 128 | Regret | Recovered | Dropped |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R | Played | 1737.25 | 1800.08 | 1827.33 | 345.00 | 77.42 | 50.17 |
| R | Outcome | 1757.33 | 1801.92 | 1830.25 | 340.08 | 75.67 | 47.33 |
| J | Outcome | 1757.42 | 1797.42 | 1828.33 | 339.58 | 75.58 | 44.67 |
| D | Outcome | 1757.00 | 1799.33 | 1830.33 | 338.00 | 77.75 | 46.75 |
| R | Optimal | 1754.75 | 1800.50 | 1828.25 | 343.50 | 76.67 | 48.92 |
| R | Policy | 1756.00 | 1800.25 | 1831.42 | 338.75 | 70.75 | 39.58 |
| J | Policy | 1757.33 | 1797.83 | 1830.83 | 338.00 | 70.50 | 37.50 |
| D | Policy | 1758.50 | 1797.75 | 1832.17 | 336.17 | 74.83 | 40.42 |

The largest gain from the selected rule is at eight visits. For R minus J the changes in optimal moves are −0.08 ± 3.36, +4.50 ± 2.46 and +1.92 ± 1.96. At 128, regret rises by 0.50 ± 4.01 and drops rise by 2.67 ± 2.32. Each uncertainty is one paired standard error across the six training sets after averaging both runs on each set. The policy fits drop fewer moves but also recover fewer. Comparing drops alone would reward an estimator that never changes its mind.

## Use Different Backups for Each Side

The same high estimate can reflect confidence in our next move or a weak sample of the opponent's replies. [Role-specific backups](../../src/learning/linear/tree.rs) add two values per visited move. In the first, the root player follows greedy estimates with prediction retention while the other players follow visits. In the second, the roles switch. Both use the same tree as the original seven features. A [preference fit](../../crates/burn/examples/othello/decisions/explain/ranking.rs) compares actions of unequal solver value within each calibration root. Only the fitted scores enter the decision.

Run the [reply experiment](outcomes.md#use-reply-information-in-the-root-prior) on the same 2,048 positions. Pass `--fit-readout` in place of `--readouts`. Include the D checkpoint after the J checkpoint. The following diagnostic reuses the test panels, so it cannot establish a new rule on unseen data. Each cell averages twelve runs. Drops and recoveries compare 32 to 128 visits **within the same rule**.

| Checkpoint | Decision | 8 | 32 | 128 | Regret at 128 | Recoveries | Drops |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R | Played | 1811.83 | 1849.75 | 1876.33 | 250.83 | 67.83 | 41.25 |
| R | Preferences | 1811.83 | 1847.83 | 1876.67 | 250.83 | 64.67 | 35.83 |
| R | Profile preferences | 1811.75 | 1849.00 | 1879.75 | 247.42 | 65.50 | 34.75 |
| J | Played | 1814.92 | 1849.83 | 1875.00 | 252.42 | 67.00 | 41.83 |
| J | Profile preferences | 1814.17 | 1849.00 | 1877.50 | 250.08 | 65.00 | 36.50 |
| D | Played | 1814.25 | 1851.83 | 1876.75 | 251.00 | 65.25 | 40.33 |
| D | Profile preferences | 1814.25 | 1850.25 | 1880.75 | 245.75 | 63.08 | 32.58 |

At 128 visits the extra features with preferences change optimal choices relative to play by +3.42 ± 0.93 for R, +2.50 ± 0.86 for J and +4.00 ± 0.59 for D. The errors use the six training sets as above. For R, drops fall by 6.50 ± 0.82 and recoveries fall by 2.33 ± 0.92. The net effect on correct decisions at 128 also depends on the 32-visit starting point. There is no consistent gain at the two smaller budgets.

### Test Sensitivity to the Visit Count

The `count-` variants append the inverse square root of visits and its products with the log prior and six value estimates. This allows the slope on each value to change with sample size. Adaptive allocation makes the count a feature with no confidence guarantee. All thirteen recommendations now share the same five backup columns.

On selection panels 4 and 5, alternate the first six R initializations between the two panels. Each panel has 1,024 positions. With preferences the additional terms give 886.67, 914.50 and 932.17 optimal moves. Playing the original action gives 884.17, 911.33 and 933.17. The count terms with an outcome fit give 886.17, 912.33 and 933.33. Keep these terms in the example. The 32-visit preference gain disappears at 128.

### Check after Correcting the Interior Prior

Repeat the thirteen readouts with [the full interior correction](outcomes.md#transfer-the-prior-below-the-root). Each number is the mean optimal count on 2,048 roots across twelve fits. The last two columns count regressions and recoveries from 32 to 128 visits for the same readout.

| Fit | Readout | 8 | 32 | 128 | Drops | Recoveries |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R | Played | 1812.00 | 1869.83 | 1889.17 | 38.67 | 58.00 |
| R | Policy | 1817.50 | 1868.08 | 1888.83 | 38.42 | 59.17 |
| R | Profile preferences | 1815.92 | 1869.58 | 1890.25 | 37.83 | 58.50 |
| R | Count preferences | 1815.50 | 1870.33 | 1889.50 | 39.08 | 58.25 |
| J | Profile preferences | 1816.92 | 1872.00 | 1895.75 | 36.00 | 59.75 |
| D | Profile preferences | 1816.50 | 1869.42 | 1895.00 | 33.25 | 58.83 |

For R the policy fit gained 5.50 ± 0.76 at eight visits. Profile preferences gained 3.92 ± 0.68 there and 1.08 ± 0.51 at 128. The effect of reading the tree differently depends on how the planner built it. The profile preference result for R still trails J by 5.50 ± 0.68 at 128.

### Weight Partial Decisions by Prior Coverage

Use the six R fits and two [selection panels](outcomes.md#transfer-the-prior-below-the-root) with `--fit-replies 0.85 --interior-prior 1 --readouts --budgets 8,32,128`. Each row below gives mean optimal moves per 1,024 positions. The last columns give total regret at 128 and counts of optimal moves lost between 32 and 128. All alternatives choose the mode of the same root distribution, proportional to the original prior times `exp(10 Q)`. They share the [searched trees](../../crates/burn/examples/othello/decisions/explain/readouts.rs). The original recommendation has its own selection rule.

| Interior | Weighted by Coverage | 8 | 32 | 128 | Regret | Drops |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original recommendation | N/A | 884.83 | 917.17 | 938.17 | 126.33 | 19.17 |
| Visits | No | 889.83 | 894.33 | 909.33 | 176.17 | 43.00 |
| Visits | Yes | 887.50 | 915.00 | 927.17 | 143.00 | 27.17 |
| Greedy | No | 889.00 | 890.00 | 914.17 | 168.33 | 41.00 |
| Greedy | Yes | 887.33 | 921.00 | 931.67 | 137.17 | 25.83 |
| Keep higher prediction | No | 887.33 | 899.00 | 909.17 | 177.00 | 8.00 |
| Keep higher prediction | Yes | 886.67 | 898.17 | 906.33 | 181.50 | 7.00 |
| Exponential tilt | No | 889.00 | 888.17 | 903.83 | 184.17 | 50.17 |
| Exponential tilt | Yes | 887.33 | 916.17 | 928.83 | 141.83 | 30.17 |

At 128 visits, weighting by [prior coverage](../design/profiles.md#weight-the-evidence-on-a-partial-decision) helped the visit, greedy and tilted rules in all six fits. All three also lost fewer optimal moves as the budget grew. The greedy rule with coverage beat the original recommendation at 32 visits on average, then trailed it by 6.50 moves at 128. Keeping a higher prediction already guards against incomplete replies. Adding coverage there lost another 2.83 moves at 128. Leave coverage optional. Fewer drops alone can reflect a policy that also misses recoveries.

### Fit the Effect of Partial Coverage

On the same six fits, replace `--readouts` with `--fit-readout`. The [coverage profiles](../../src/learning/linear/tree.rs) add three values to the nine inputs of the player-specific fit. Apply the greedy rule with coverage at all interior decisions, only on the root player's turns, or only on the other players' turns. Where the rule does not apply, use visits. Each fit uses the same frozen trees and the same 8,192 calibration roots.

| Features | Label | 8 | 32 | 128 | Regret | Recoveries | Drops |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original recommendation | N/A | 884.83 | 917.17 | 938.17 | 126.33 | 40.17 | 19.17 |
| Player profiles | Outcome | 887.83 | 917.83 | 939.00 | 124.00 | 41.33 | 20.17 |
| Player profiles and coverage | Outcome | 887.83 | 918.00 | 939.67 | 123.67 | 42.33 | 20.67 |
| Player profiles | Preferences | 888.17 | 919.17 | 937.67 | 125.50 | 37.50 | 19.00 |
| Player profiles and coverage | Preferences | 888.33 | 920.33 | 939.00 | 124.50 | 37.17 | 18.50 |

At 128 visits the extra features gained 0.67 moves for the outcome fit and 1.33 for the preference fit. The outcome fit made more recoveries at the cost of more drops. The preference fit improved all three mean hit counts relative to the original search and lost fewer optimal moves, but recovered three fewer on average. These are selection panels shared by several experiments. Test a chosen rule separately before using it by default.

### Separate Head Fitting from Readout Fitting

The previous fit uses the same calibration labels to correct the network and to learn which move to play. To check how much this reuse matters, insert `--cross-fit 4` between `--interior-prior 1` and `--fit-readout`. Each calibration position now gets a search with heads fitted on the other folds. Reassemble the searches in original position order with the original seeds. Fit the final action ranking on those searches. For the test positions use heads fitted on the complete calibration set. Both methods see the same amount of labelled data.

The [fold allocator](../../src/learning/_folds.rs) keeps connected groups together. Two positions belong to one group if any of their [root or child observations](../../crates/burn/examples/othello/calibration/folds.rs) match up to rotation or reflection, including transitive matches. Assign the largest groups first to the lightest fold. All four folds had 2,048 positions here. This grouping protects the observed one-step neighbourhood. Deeper searches may still encounter related positions.

On the same six fits and 1,024 decision positions per fit, original search counts matched at all three budgets. The last three columns cover 128 visits and the move changes since 32 visits.

| Coverage Preferences | 8 | 32 | 128 | Regret | Recoveries | Drops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reuse rows | 888.33 | 920.33 | 939.00 | 124.50 | 37.17 | 18.50 |
| Four folds | 888.17 | 920.00 | 939.17 | 124.33 | 37.33 | 18.17 |

The six changes at 128 visits were +1, +1, −2, 0, +1 and 0. The small variation gives little evidence that label reuse explains the remaining reversals. Four folds require four additional head fits. The comparison stays optional.
