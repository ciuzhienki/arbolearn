# Board Symmetries and Checkpoint Averages

A policy can assign more probability to the optimal moves while its value estimates lead search away from them. We check the two heads separately and then play out the search. All runs use the [same Othello positions and solver](training.md#reproduce-the-experiment).

## Keep the Search Labels Aligned

Pass `--d4` to `--benchmark-packed` or `--fit-search`. The [Othello adapter](../../crates/burn/examples/othello/symmetry.rs) uses one of eight rotations and reflections for each example. It transforms the occupancy planes, legal moves, and sparse policy actions together. It keeps pass, player coordinates, target masses, and outcomes fixed. It applies the transform after collecting the search labels. No new tree or additional gradient step is required.

For zero-based update `t` and slot `i` the orientation is `(t + i) % 8`. Each batch of 32 contains four of each orientation. The root and child schedules still shuffle independently. This uses the square symmetries exploited by [AlphaGo Zero](https://www.nature.com/articles/nature24270). The transform is specific to the game. The generic framework remaps action labels and can average multiple views through the [search driver](../../src/driver/_symmetry.rs).

Records with `"augmentation": "d4"` retain the original arrays and indices. Rust, NumPy, and JAX reconstruct each training view. The adapters check for overlap under all eight symmetries even without augmentation. A held-out root or child may coincide with neither a training root nor a training child. Repeated child positions within a partition are legitimate transpositions. Additional value roots must be disjoint from both partitions.

### Cycle through the Views of Each Example

Pass `--d4-cycle` to keep the `--d4` assignment `(t + i) % 8` on each sample's first encounter. It can already be a reflection or rotation. On each later encounter add three modulo eight to the previous orientation. All eight views appear before a repeat even if shuffling puts the example in the same slot each epoch. The [schedule](../../crates/burn/examples/othello/training/views.rs) counts policy and value indices separately. When both heads use the same root the same view is used. Pure Rust replay rebuilds the two schedules from `"augmentation": "d4-cycle"`. The [independent replay](../../crates/bench/compare/training/training_record.py) reconstructs output squares by transposing and flipping arrays.

This changes the joint distribution of views in a batch. The original assignment guarantees equal counts within each batch. The cycle guarantees equal counts over eight occurrences of an example. A child seen only once receives exactly the same view with both schedules.

Pass `--d4-balanced` to [balance views](../../src/learning/_views.rs) both within a batch and across each group of eight occurrences of one sample. This uses the full order when assigning orientations, so a longer run can change earlier assignments. The cycling schedule keeps its prefix on a longer run with the same sample order.

### Alternate Original and Transformed Positions

Use `--d4-alternate` for short runs where the trained policy will usually see the board in its recorded coordinates. For each sample ID, show the original on occurrences 1, 3, 5, and so on. On occurrence 2 show `1 + (t + i) % 7` using the **first** occurrence's batch and slot. On subsequent even occurrences advance by three modulo seven among the nonidentity transforms. A full period of 14 occurrences includes seven originals and each other orientation once. A child drawn once stays in its recorded orientation. This trades uniform coverage for more exposure to the coordinates used at inference.

The generic [alternating schedule](../../src/learning/_views.rs) allows any number of views greater than one and a stride coprime to the number of nonidentity views. Like the cycle, it handles sparse IDs, repeated draws in a single batch and independent policy and value orders. Extending an order preserves the prefix. Rust and the optional [reference reader](../../crates/bench/compare/training/training_views.py) replay `"augmentation": "d4-alternate"` from the original arrays.

## Reproduce

These commands use [HW5](../../crates/bench/measurements/hardware.md). For a CPU fit, use `--features cpu-fast` in place of the CUDA feature arguments and omit `winograd` and `--math winograd` on the command line. For a control with the original views, omit `--d4`. Use separate output paths for the two runs.

```sh
cargo build --release --manifest-path crates/bench/compare/Cargo.toml
compare=crates/bench/compare/target/release/arbolearn-compare
"$compare" positions out/train 1000
"$compare" positions out/report 1024 91079
"$compare" positions out/select 1024 71257
"$compare" positions out/test 1024 62117
cargo build --release --manifest-path crates/burn/Cargo.toml --no-default-features \
  --features cuda-fast,search --example othello
runner=crates/burn/target/release/examples/othello
for seed in 2032 2033 2034 2035 2036 2037; do
  fit=out/sym-$seed.json
  "$runner" --benchmark-packed out/train/endgames-14.json 256 64 2 6 children 5 \
    winograd --d4 --init-seed "$seed" > "$fit"
  "$runner" --sweep-training "$fit" --positions out/report/endgames-14.json --value-errors
  "$runner" --sweep-training "$fit" --calibrate out/select/endgames-14.json \
    --positions out/test/endgames-14.json --readouts --budgets 8,16,32,64,128,256
done
```

The [optional reference fit](training.md#check-a-record-independently) runs `crates/bench/compare/training/replay.py` with `--device gpu --precision highest --export out/jax.json` on each record. Pass the second weights file just after `"$fit"` to grade it with the same Rust runner. The Rust commands do not use Python.

## Score Held-Out Predictions

The policy saw 744 roots with targets uniform over optimal moves. The value head learned from all legal children. Each trainer took 139 Adam steps over six epochs, with 64 channels and two residual blocks. The records matched on initialization, histories, features, target values, and both schedules. The independent report panel has 1,024 roots and 9,082 children. The table averages six initializations. Policy losses use natural logarithms. Target entropy was 1.14817. [Relative entropy](../../src/root/_loss.rs) measures the excess loss above that target entropy.

| Views | Trainer | Cross Entropy | Relative Entropy | Root Value MSE | Child Value MSE | Optimal at One Ply | Regret Sum |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Rust | 2.1971 | 1.0489 | 1.0482 | 0.8797 | 729.7 | 507.0 |
| Original | JAX | 2.1960 | 1.0479 | 1.0516 | 0.8801 | 732.5 | 500.7 |
| Eight | Rust | 2.0521 | 0.9039 | 0.7278 | 0.8193 | 748.0 | 464.7 |
| Eight | JAX | 2.0514 | 0.9033 | 0.7795 | 0.8235 | 748.0 | 464.7 |
| Eight | Rust with averaging | 2.0502 | 0.9020 | 0.5858 | 0.8319 | 739.2 | 477.8 |

One ply compares the mover's predicted values of all children in the **parent** frame. The direct policy instead chooses the largest legal logit. For the 256 held-out roots from the training file, the following table gives mean optimal counts at each budget and mean regret at 128 visits.

| Trainer with Augmentation | Direct | 8 | 32 | 128 | Regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust | 168.7 | 183.0 | 195.5 | 203.0 | 0.3385 |
| JAX | 169.2 | 181.3 | 192.2 | 201.8 | 0.3477 |
| Rust with averaging | 169.0 | 182.5 | 192.5 | 199.0 | 0.3717 |

On HW5 with CUDA 13, the mean of six warm fit medians was 151.38 ms in Rust with Winograd and 203.50 ms in JAX 0.12.2 at highest precision. Rust was faster on each seed. The last training loss averaged 2.73579 and 2.72755 respectively. JAX had the lower last loss on four seeds. Across repeated Rust fits the largest parameter spread was zero. JAX spreads ranged from 0.0461 to 0.0591. The two trainers agreed on 228 of the 256 direct actions on average. A Rust refit at seed 2032 reproduced all 418,944 first and final parameters and all 139 losses exactly.

## Check More Visits on Another Panel

On the 1,024 test positions at seed 62117, the ordinary search recommendation gave these mean optimal counts. This uses the same six pairs of trained models. The [calibration panel](validation.md#compare-both-gates-on-solved-positions) is separate.

| Trainer | Direct | 8 | 16 | 32 | 64 | 128 | 256 | Regret at 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | 692.8 | 736.8 | 752.8 | 765.8 | 770.7 | 775.3 | 778.7 | 0.3989 |
| JAX | 693.7 | 734.0 | 752.3 | 766.5 | 769.5 | 779.3 | 779.5 | 0.3963 |

The averages rise throughout. From 128 to 256 visits, **two of six** Rust fits and **three of six** JAX fits lost optimal moves. Relative rankings of the trainers also changed between panels. These means do not establish a universal ordering. See the [controlled interventions](budget.md) for mechanisms behind budget reversals.

## Average Recent Student Weights

[Weight averaging](https://arxiv.org/abs/1803.05407) is an optional intervention. We used uniformly spaced iterates from the existing training run, keeping its learning rate fixed. [`TailAverage`](../../crates/burn/src/planning/_average.rs) chooses one-based steps backwards from the final update. The CPU and CUDA student fits accumulate the sampled parameters on the host in f64. The live optimizer never receives the averaged parameters. Only the final exported student changes. Each extra CUDA checkpoint transfers one set of weights. The default keeps just the last iterate.

```sh
fit=out/sym-2032.json
"$runner" --refit-training "$fit" --math winograd --repeat 5 --average 4 4 > out/mean.json
"$runner" --replay-training "$fit" out/mean.json
"$runner" --sweep-training "$fit" out/mean.json --positions out/report/endgames-14.json --value-errors
```

With updates 127, 131, 135, and 139, the average warm median was 159.41 ms. The first update and all training losses matched the original fits. The lower root losses coincide with higher child error and four fewer optimal choices at 128 visits. Keep the last iterate as the default. Select any averaging window independently of the final evaluation panel.

### Match the Averaging Schedule across Trainers

For seven epochs use 7 in place of 6 above. Save the entire schedule before comparing the trainers. The child shuffles use the state of the generator after all the root shuffles. Shortening an existing schedule and generating a shorter run from scratch can therefore yield different batches.

```sh
"$runner" --benchmark-packed out/train/endgames-14.json 256 64 2 7 children 9 \
  winograd --d4 --init-seed 2032 > out/seven.json
"$runner" --refit-training out/seven.json --math winograd --repeat 9 \
  --average 4 4 > out/rust-four.json
python3 crates/bench/compare/training/replay.py out/seven.json --device gpu \
  --precision highest --average 4 4 --export out/jax-four.json
for seed in 38083 71879; do
  "$compare" positions "out/grade-$seed" 1024 "$seed"
  for fit in out/rust-four.json out/jax-four.json; do
    "$runner" --sweep-training out/seven.json "$fit" --positions "out/grade-$seed/endgames-14.json" --value-errors
    "$runner" --sweep-training out/seven.json "$fit" --positions "out/grade-$seed/endgames-14.json" --readouts --budgets 8,32,128
  done
done
```

Repeat with initialization seeds 2032 through 2037. Both trainers average the weights **after** Adam updates 150, 154, 158, and 162. The current weights and moments drive the next update. The [JAX check](../../crates/bench/compare/tests/test_average.py) reconstructs the average from separate prefixes. The two panels each use 1,024 new positions. Scores average the panels within a seed, then average seeds. The last three columns count optimal actions under the `played` readout.

| Seven Epochs on HW5 | Policy Cross Entropy | Root MSE | Child MSE | One Step | 8 Visits | 32 Visits | 128 Visits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust, four checkpoints | 2.0327 | 0.6281 | 0.8353 | 728.92 | 744.50 | 772.08 | 784.83 |
| JAX 0.12.2, four checkpoints | 2.0332 | 0.6119 | 0.8345 | 730.17 | 745.00 | 772.92 | 785.33 |
| JAX 0.12.2, final weights | 2.0340 | 0.8146 | 0.8463 | 730.92 | 744.42 | 773.42 | 783.00 |

Averaging changed the comparison substantially. With the same average, Rust minus JAX was +0.01619 in root MSE (paired standard error 0.00844). The three search differences were −0.50, −0.83 and −0.50 optimal choices with standard errors 1.81, 3.49 and 2.73. At 128 visits mean regret sums were 397.50 and 398.58. The sample cannot establish equivalence of playing strength.

We alternated trainer order by seed, dropped the first run and took the median of nine warm fits. The mean of the six medians was 195.06 ms for Rust with host averaging and 252.26 ms for JAX at highest precision. Mean final loss was 2.9640 and 2.9582 respectively. The mean loss over the last 23 updates was 2.7528 and 2.7568. The maximum absolute weight difference across repeated fits, averaged across initializations, was zero and 0.06641.

[CUDA averaging](../../crates/burn/src/_residual/cuda/training.rs) now accumulates one double per packed parameter on the training stream. At 418,944 parameters the extra allocation is about 3.2 MiB, reused across fits. In a separate paired run the old and new exports matched byte for byte across all six seeds. The mean of warm medians fell from 187.15 to 177.73 ms. For 16 samples at interval three, two seeds went from 205.37 to 179.99 ms. Checks also matched with a single sample and with direct convolution.

### Compare Prefixes across Horizons

For a controlled horizon comparison add `--shuffle-seed 317633` to each `--benchmark-packed` or `--fit-search` command. The [scheduler](../../crates/burn/examples/othello/training.rs) forks a random stream for value samples before shuffling any policy indices. The `roots` schedule continues to use identical indices for the two heads. Keep the initialization seed, pool, and views fixed. [Tests](../../crates/burn/examples/othello/training/order.rs) compare the first 13 epochs of a 24-epoch run with a separate 13-epoch run through all six schemes.

The archive records `shuffle_seed` separately from `init_seed`. Rust rebuilds the orders and validates the supplied indices. Omitting the option preserves the historical shared stream used in the comparisons below. The in-memory trainer also accepts `--value-roots` and `--init-seed` before the search options.

### Check the Time Budget on Fresh Seeds

On HW5, we set a 315 ms training budget and ranked fits by policy cross entropy plus child MSE on 1,024 solved positions at seed 88453. Use `children` with D4, initializations 2032 through 2037 and `--shuffle-seed 317633`. The first 209 updates of each longer run reproduced the nine-epoch losses, policy indices, and value indices exactly. The 12 checkpoints spaced four steps apart gave scores of 2.83626, 2.82363, and 2.81686 at nine, ten, and eleven epochs respectively. Their mean warm medians were 240.4, 265.0, and 291.6 ms. Twelve epochs improved the score but took 321.1 ms. We chose eleven epochs before evaluating the two panels below.

Use the same commands as above with `--average 12 4`. For each initialization from 3000 to 3011 use shuffle seed `115807 + init_seed - 3000`. Fit both nine and eleven epochs, with 209 and 255 updates respectively. Each update uses 32 policy examples and 32 value examples. Compare Rust Winograd with JAX 0.12.2 at highest precision. Run ten trials per trainer. Alternate which trainer runs first across seeds and reverse the order at eleven epochs. Discard the first time and grade the last export. The table averages the warm median and maximum over the twelve seeds. Loss is the mean over the last 23 steps. Spread is the mean of each run's largest absolute weight difference from its last export across trials.

| Trainer | Epochs | Median | Maximum | Loss | Spread |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust | 9 | 243.10 | 245.33 | 2.67007 | 0 |
| JAX | 9 | 355.86 | 377.75 | 2.66837 | 0.06943 |
| Rust | 11 | 296.14 | 297.57 | 2.59914 | 0 |
| JAX | 11 | 409.48 | 424.94 | 2.59717 | 0.08351 |

Generate 1,024 evaluation positions at each of seeds 112997 and 81291. Use `--value-errors` and `--readouts --budgets 8,32,128`. The one-ply and search columns give mean optimal counts per 1,024 for the one-step value lookahead and the played action. Final regret is the sum over those positions at 128 visits.

| Trainer | Epochs | Policy Loss | Root MSE | Child MSE | One Ply | 8 | 32 | 128 | Final Regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | 9 | 2.0151 | 0.5679 | 0.7973 | 739.8 | 761.5 | 776.0 | 786.4 | 391.7 |
| JAX | 9 | 2.0148 | 0.5720 | 0.7954 | 740.3 | 760.0 | 777.7 | 784.9 | 394.9 |
| Rust | 11 | 2.0117 | 0.5661 | 0.7835 | 749.7 | 770.1 | 785.2 | 796.4 | 375.0 |
| JAX | 11 | 2.0116 | 0.5679 | 0.7830 | 749.9 | 769.5 | 785.3 | 797.0 | 373.4 |

At equal updates Rust had the lower median on all 24 pairs, with slightly higher mean training loss and child error. At nine epochs the child MSE difference was +0.00192 ± 0.00061. At eleven it was +0.00053 ± 0.00058. Averaging the two panels within each seed before computing paired standard errors gives −0.58 ± 1.50 optimal moves at 128 visits for eleven epochs.

Spending the saved time on two extra epochs improved all the listed mean evaluation metrics relative to nine JAX epochs. The gains at 8, 32, and 128 visits were 10.08 ± 0.57, 7.54 ± 2.81, and 11.50 ± 2.47 optimal moves. Eleven Rust epochs finished faster on eleven of twelve seeds. At seed 3003 the medians were 300.90 ms for Rust and 281.62 ms for JAX. Treat these comparisons as evidence for this model and budget only.

### Vary the Training Horizon and Value Pool

Keep the six initializations above. For `children`, compare eight and nine epochs with four samples at interval four, twelve at interval four, or 24 consecutive updates. Select by policy cross entropy plus child MSE on 1,024 positions at seed 88453. The lowest sum was 2.8399 with nine epochs and twelve samples at interval four. The four-sample fit had more optimal moves at one ply on that panel, 740.7 versus 731.2. The criterion matters.

The [`tree` schedule](../../crates/burn/examples/othello/training.rs) adds the 744 root returns to the 6,643 child returns for value training. Each legal edge contributes once, even if two edges reach the same position. Shuffle the concatenated pool independently of the policy indices. Each update still uses 32 policy examples and 32 value examples. `--value-roots` [replaces just the first 744 entries](../../crates/burn/examples/othello/training/value_roots.rs) and leaves the child indices and views unchanged across the three tree runs. The [separate pools](training.md#keep-forced-losses) use the same generator seed. One retains forced losses, the other requires a choice between different outcomes.

```sh
"$compare" value-roots 744 241341 > out/all.json
"$compare" positions out/filtered 744 241341
for seed in 88453 51329 31741; do
  "$compare" positions "out/grade-$seed" 1024 "$seed"
done
fit=out/tree-all-2032.json
"$runner" --benchmark-packed out/train/endgames-14.json 256 64 2 9 tree 9 \
  winograd --d4 --init-seed 2032 --value-roots out/all.json > "$fit"
"$runner" --refit-training "$fit" --math winograd --average 12 4 --repeat 9 > out/rust.json
python3 crates/bench/compare/training/replay.py "$fit" --device gpu --precision highest \
  --average 12 4 --export out/jax.json
for seed in 51329 31741; do
  for weights in out/rust.json out/jax.json; do
    "$runner" --sweep-training "$fit" "$weights" --positions "out/grade-$seed/endgames-14.json" --value-errors
    "$runner" --sweep-training "$fit" "$weights" --positions "out/grade-$seed/endgames-14.json" --readouts --budgets 8,32,128
  done
done
```

Repeat for the filtered pool, omit `--value-roots` for the original tree and use `children` for the initial comparison. The two report panels each have 1,024 positions. We paired the same records and the same averaging schedule across trainers. The seven-epoch run had 162 updates. All others had 209. Time in milliseconds is the mean of six warm medians on HW5. Each trainer ran ten times per seed, with the first time omitted and the last export graded. The JAX trainer ran first for even seeds. The Rust trainer used Winograd throughout.

| Value Pool | Trainer | Time | Last Loss | Last 23 Mean | Policy Loss | Root MSE | Child MSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Children, seven epochs | Rust | 178.41 | 2.9640 | 2.7528 | 2.0468 | 0.6286 | 0.8321 |
| Children, seven epochs | JAX | 244.37 | 2.9680 | 2.7522 | 2.0464 | 0.6204 | 0.8315 |
| Children | Rust | 234.76 | 2.7784 | 2.6637 | 2.0396 | 0.5847 | 0.8157 |
| Children | JAX | 314.72 | 2.7859 | 2.6656 | 2.0399 | 0.5874 | 0.8172 |
| Tree | Rust | 245.77 | 2.5561 | 2.6400 | 2.0424 | 0.4749 | 0.8316 |
| Tree | JAX | 321.85 | 2.5340 | 2.6394 | 2.0431 | 0.4729 | 0.8308 |
| Tree, all outcomes | Rust | 245.49 | 2.6075 | 2.6496 | 2.0416 | 0.5480 | 0.8160 |
| Tree, all outcomes | JAX | 361.01 | 2.5923 | 2.6531 | 2.0420 | 0.5581 | 0.8142 |
| Tree, filtered | Rust | 245.64 | 2.5780 | 2.6441 | 2.0428 | 0.4712 | 0.8297 |
| Tree, filtered | JAX | 349.99 | 2.5882 | 2.6453 | 2.0436 | 0.4684 | 0.8299 |

Compare training losses within each pair. The examples on the last batch differ between schedules. Rust reproduced the same exported weights in repeated fits. For JAX 0.12.2 the mean maximum absolute weight difference from the last export ranged from 0.0576 to 0.0738 across schedules. A difference between trainers on one fit can also reflect variation across replicas.

| Value Pool | Trainer | One Ply | 8 Visits | 32 Visits | 128 Visits | Regret at 128 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Children, seven epochs | Rust | 732.92 | 752.67 | 776.50 | 788.58 | 388.00 |
| Children, seven epochs | JAX | 732.67 | 750.67 | 775.00 | 786.25 | 391.00 |
| Children | Rust | 758.67 | 768.00 | 785.33 | 801.83 | 363.42 |
| Children | JAX | 754.00 | 765.17 | 786.67 | 802.08 | 363.17 |
| Tree | Rust | 745.17 | 764.00 | 774.17 | 787.33 | 389.83 |
| Tree | JAX | 742.50 | 761.92 | 781.25 | 789.00 | 386.08 |
| Tree, all outcomes | Rust | 747.08 | 759.33 | 782.75 | 794.50 | 378.33 |
| Tree, all outcomes | JAX | 743.17 | 759.17 | 781.25 | 792.83 | 380.08 |
| Tree, filtered | Rust | 742.00 | 762.42 | 775.08 | 787.08 | 389.75 |
| Tree, filtered | JAX | 739.25 | 761.92 | 773.00 | 784.75 | 392.75 |

Training on the original roots helped predict the filtered roots, yet cost both trainers optimal moves deeper in search. Adding unfiltered roots reduced this cost. At 32 visits the original tree had a Rust deficit of 7.08 moves with paired standard error 2.54. For children only, the deficits at 32 and 128 visits were 1.33 and 0.25 with standard errors 1.97 and 1.14. On the unfiltered tree Rust gained 1.67 at 128 visits with standard error 1.77. These are exploratory differences across initializations on shared data. Neither trainer wins on all metrics.

## Change the Last Learning Rates

[`cosine_decay`](../../src/rl/training.rs) interpolates between two positive rates, including both endpoints. This is a single [cosine annealing cycle](https://arxiv.org/abs/1608.03983) with no restarts. [`Distillation::set_learning_rates`](../../crates/burn/src/planning/_distillation.rs) accepts other schedules too. Supply one rate per recorded optimizer step. The CPU loop and the CUDA graph use the same schedule. A bad length or a rate outside the positive finite range of `f32` leaves the previous schedule intact.

Fit the six [augmented records](#reproduce) again. On the selection positions at seed 71257, rank candidate schedules by mean policy cross entropy plus mean child value squared error. This gives equal weight to the two losses used in training. Keep the held-out reports closed during selection.

| Last Updates | Final Rate | Policy Loss | Root MSE | Child MSE | Selection Loss | Optimal at One Ply |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 0.001 | 2.05867 | 0.70416 | 0.80717 | 2.86584 | 729.2 |
| 12 | 0.0002 | 2.06208 | 0.52939 | 0.81545 | 2.87752 | 729.2 |
| 36 | 0.0002 | 2.05555 | 0.55124 | 0.81982 | 2.87537 | 727.5 |
| 70 | 0.0002 | 2.05673 | 0.55801 | 0.82719 | 2.88392 | 723.0 |
| 36 | 0.00005 | 2.05541 | 0.54730 | 0.82517 | 2.88058 | 724.2 |

The fixed rate remains the default. Compare it with the best decaying schedule, 36 updates to 0.0002. Give JAX the same initial weights, inputs, targets, update indices, and schedule. The reference [generates the rates independently](../../crates/bench/compare/training/replay.py). Its compiled scan looks them up by optimizer step.

```sh
for panel in 91083 123457; do
  "$compare" positions "out/test-$panel" 1024 "$panel"
done
for seed in 2032 2033 2034 2035 2036 2037; do
  fit=out/sym-$seed.json
  for tail in fixed cosine; do
    set --
    if [ "$tail" = cosine ]; then set -- --cosine 36 0.0002; fi
    rust=out/rust-$tail-$seed.json
    oracle=out/jax-$tail-$seed.json
    "$runner" --refit-training "$fit" --math winograd --repeat 5 "$@" > "$rust"
    PYTHONPATH=crates/bench/compare/python python3 crates/bench/compare/training/replay.py \
      "$fit" --device gpu --precision highest --export "$oracle" "$@"
    for file in "$rust" "$oracle"; do
      for panel in 91083 123457; do
        positions=out/test-$panel/endgames-14.json
        "$runner" --sweep-training "$fit" "$file" --positions "$positions" --value-errors
        "$runner" --sweep-training "$fit" "$file" --positions "$positions" --readouts --budgets 8,32,128
      done
    done
  done
done
```

The two new reports have 1,024 positions each. Each entry averages both reports and all six model seeds. Reuse the original fixed JAX exports for the fixed comparison. The command regenerates them on a new machine, where the JAX weights can vary.

| Trainer | Last Loss | Policy Loss | Root MSE | Child MSE | Optimal at One Ply | Regret Sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust fixed | 2.73579 | 2.05084 | 0.72163 | 0.82820 | 743.7 | 478.8 |
| JAX fixed | 2.72755 | 2.05164 | 0.77396 | 0.83477 | 743.6 | 480.3 |
| Rust cosine | 2.73970 | 2.04860 | 0.56603 | 0.82976 | 735.7 | 493.5 |
| JAX cosine | 2.74237 | 2.04968 | 0.57119 | 0.83137 | 733.4 | 496.9 |

The next table uses the same Rust tree search and played action for every fit. Each regret sum is per 1,024 positions. Lower is better.

| Trainer | Optimal at 8 | Optimal at 32 | Optimal at 128 | Regret at 8 | Regret at 32 | Regret at 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust fixed | 759.8 | 778.4 | 790.9 | 449.4 | 416.2 | 394.3 |
| JAX fixed | 760.6 | 780.0 | 791.1 | 446.4 | 410.8 | 393.3 |
| Rust cosine | 755.9 | 763.3 | 774.5 | 457.4 | 442.8 | 421.8 |
| JAX cosine | 756.9 | 764.8 | 773.6 | 455.7 | 439.0 | 422.9 |

At 128 visits the paired Rust gain over JAX was −0.17 optimal moves with standard error 3.27 at the fixed rate. With decay it was 0.92 with standard error 4.16. First average both reports within each training seed. The standard error is across those six paired differences. This cannot establish superiority or equivalence. Across Rust fits the mean value of winning children minus that of losing children fell from 0.2690 to 0.2422 with decay. JAX fell from 0.2666 to 0.2425. A smaller error on the root value can coincide with weaker separation of competing actions.

On the same HW5 the mean of the warm fit medians with decay was 150.26 ms for Rust and 224.06 ms for JAX 0.12.2. Rust was faster on all six seeds. Repeated Rust fits had zero final weight spread. JAX spreads ranged from 0.0395 to 0.0465. The largest difference on the first update across trainers reached 0.00197 at seed 2034. With the fixed rate, all six Rust refits reproduced every first and final parameter and all 139 recorded losses exactly.

## Audit the First Update

The [Rust reference](../../crates/burn/examples/othello/training/gradient.rs) evaluates one batch using spatial convolutions and explicit gradients in double precision. The reference shares the inputs and layout with the trainer. It does not use its convolution kernels or automatic differentiation. Run the first command alone to audit a Rust record. The optional comparison takes the weights after exactly one step.

```sh
fit=out/sym-2034.json
"$runner" --audit-gradient "$fit"
python crates/bench/compare/training/replay.py "$fit" --device gpu --precision highest \
  --cosine 36 0.0002 --export-first out/first.json
"$runner" --audit-gradient "$fit" --first out/first.json
"$runner" --audit-gradient "$fit" --first out/first.json --flip 48 4 18 44
```

For the 418,944 parameters at seed 2034, the reference loss was 3.641252352 against the recorded 3.6412523. Rust and three new JAX runs had maximum errors of 0.00000430 and 0.00000373 against the reference. None exceeded 0.0001 on any parameter. The comparison between trainers in the three new runs reached 0.00000443. The JAX script computes its single update after timing the full fits.

The input to ReLU closest to zero was −1.92 × 10⁻⁸ at sample 48, layer 4, square 18, channel 44. An independent single precision calculation gave +2.01 × 10⁻⁷ there. Flipping just that ReLU derivative in the reference changed the maximum error to 0.00196830 at parameter 137301. Errors exceeded 0.0001 on 431 parameters. This explains how a sign change can produce the observed scale. The original outlier did not retain its first weights, so we cannot attribute that particular run to this gate.

## Compare Views at the Same Cost

At evaluation time `--views 2` averages the identity and the half turn. Four views use all rotations and eight include the reflections. The [symmetry evaluator](../../src/driver/_symmetry.rs) aligns the actions and averages normalized policies and values before expanding a node. The [original AlphaGo paper](https://storage.googleapis.com/deepmind-media/alphago/AlphaGoNaturePaper.pdf#page=8) describes sampling symmetries during search. This experiment uses the same group at every expansion. With `--root-views` only the initial evaluation uses the group. In a value report the child predictions then use one view.

Use `--budgets` for visits or `--row-budgets` for a cap on inputs to the network per search. If the root uses `r` views, each subsequent evaluation uses `v` views and the cap is `k`, the visit budget is `floor((k - r) / v)`. A terminal or reused value can leave some rows unused. Batch size, launch overhead, and time can still differ. Use the timing mode to measure actual rows, calls, and latency. Student fits requested with `--distill` keep the original single view.

```sh
for panel in 76631 62533; do
  "$compare" positions out/views-$panel 1024 "$panel"
  for seed in 2032 2033 2034 2035 2036 2037; do
    fit=out/sym-$seed.json
    positions=out/views-$panel/endgames-14.json
    for v in 1 2 4; do
      "$runner" --sweep-training "$fit" --positions "$positions" --views "$v" \
        --readouts --row-budgets 32,128
    done
  done
done
"$runner" --sweep-training out/sym-2032.json --positions out/views-76631/endgames-14.json \
  --root-views 8 --batches 1024 --row-budgets 32,128 --depths 0 --repeat 9
```

On the selection panel (seed 71257), averaging one, two, four or eight views raised the mean number of optimal one-ply choices from 729.2 to 753.0, 762.8 and 771.3. Mean child squared error fell from 0.8072 to 0.7945, 0.7928 and 0.7914. These runs use fixed learning rates.

On the two new reports, with **32 visits**, the Rust fits went from 789.3 to 800.1 optimal actions out of 1,024 when we doubled the views. At 128 visits the count went from 804.7 to 811.8. The input cost also doubled. Here are the results with input costs capped. Each entry averages both reports and six model seeds. The same Rust search plays the move for both trainers.

| Trainer | Views | Visits at 32 / 128 Rows | Optimal at 32 | Optimal at 128 | Regret at 32 | Regret at 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | 1 | 31 / 127 | 789.8 | 804.8 | 391.9 | 364.0 |
| Rust | 2 | 15 / 63 | 791.6 | 805.5 | 389.3 | 363.5 |
| Rust | 4 | 7 / 31 | 778.3 | 804.9 | 413.8 | 362.8 |
| JAX | 1 | 31 / 127 | 787.9 | 807.6 | 395.9 | 360.4 |
| JAX | 2 | 15 / 63 | 792.8 | 805.0 | 385.6 | 364.7 |
| JAX | 4 | 7 / 31 | 778.8 | 803.0 | 413.9 | 367.9 |

The paired Rust gains for two views fell to 1.83 and 0.67 (standard errors 2.23 and 1.95 across seeds). The gains reversed between panels. On the first panel with seed 2032, nine timed HW5 trials at 32 rows gave batch medians of 241, 295, and 262 ms for one, two, and four views. At 128 rows the medians were 1,092, 1,348, and 1,092 ms. A larger ensemble does not consistently improve decisions within a fixed budget.

### Spend the Extra Views at the Root

Repeat the panel loop above with position seeds 38083 and 71879 and `--root-views 1` or `--root-views 8` in place of `--views`. Both settings use one input per leaf. Each cell averages six fits on both panels of 1,024 positions.

| Trainer | Root Views | Visits at 32 / 128 Rows | Optimal at 32 | Optimal at 128 | Regret at 32 | Regret at 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | 1 | 31 / 127 | 775.4 | 796.1 | 418.7 | 379.0 |
| Rust | 8 | 24 / 120 | 774.8 | 794.7 | 419.8 | 382.8 |
| JAX | 1 | 31 / 127 | 780.4 | 792.3 | 409.8 | 388.8 |
| JAX | 8 | 24 / 120 | 777.0 | 791.2 | 415.7 | 389.3 |

For the Rust fits the changes were −0.67 and −1.42 optimal choices, with paired standard errors of 2.65 and 1.87 across seeds. On the first panel with seed 2032, eight views moved the 32-row median from 362 to 352 ms and the 128-row median from 1,802 to 1,861 ms. The respective 95th percentiles went from 416 to 380 ms and from 2,117 to 2,012 ms. With nine trials the reported tail is just the largest observation. Keep one view as the default.

### Check Whether the Value Loss Predicts Search Play

A temporary CUDA experiment varied the loss on the scalar value head. For the output before activation `z` and target `t` in [−1, 1], binary cross entropy (BCE) is `abs(z) - t*z + log1p(exp(-2*abs(z)))`. Its derivative is `tanh(z) - t`. This retains a learning signal for a confidently wrong prediction. We left the policy loss, sample order, and optimizer unchanged. These are means across the same six fixed-rate fits on the selection panel (71257). All columns under Visits count optimal moves.

| Value Loss | Root MSE | Child MSE | 8 Visits | 32 Visits | 128 Visits |
| --- | ---: | ---: | ---: | ---: | ---: |
| MSE | 0.7042 | 0.8072 | 745.5 | 766.2 | 782.8 |
| BCE | 0.6939 | 0.8163 | 748.8 | 768.7 | 778.7 |
| Twice BCE | 0.7220 | 0.8187 | 746.3 | 763.8 | 785.5 |
| Half MSE plus BCE | 0.7033 | 0.8117 | 749.8 | 764.5 | 784.0 |
| Half MSE | 0.6867 | 0.8075 | 745.0 | 767.0 | 776.3 |

Reducing root error alone did not predict a gain at 128 visits. No variant improved all three search budgets. The training implementation keeps its original MSE loss. These experimental losses were used only for this comparison.

## Keep the Child Set Fixed and Change the Order

For a separate test use `siblings` in place of `children` with `--d4` and the six initializations above. Pair siblings with different exact outcomes when possible. The policy batches, value features, labels, and starting weights stay fixed. On 1,024 independent positions drawn with seed 88453, mean policy cross entropy fell from 2.05655 to 2.05506. Root value MSE rose from 0.72886 to 0.79265 and child MSE from 0.82692 to 0.84403. Mean optimal moves at one ply fell from 727 to 708.5 and regret rose from 487.83 to 520.17. Five of six seeds made fewer optimal moves. The measurements favor a plain shuffle of the children.

## Compare a Longer Fit with a Faster One

Use [cycling views](#cycle-through-the-views-of-each-example), child supervision and two width-64 residual blocks. Choose the schedule on 1,024 positions from seed 161803 with four initializations (3700, 3704, 3702, 3706). The main Rust run uses 14 epochs and averages 32 checkpoints. Compare it with JAX at identical settings and with a 12-epoch fit that took a similar time in the selection runs. The 12-epoch fit averages 12 checkpoints. Include both trainers for every schedule and keep the 14-epoch fit with 12 checkpoints to isolate averaging.

Generate each training archive with 1,000 solved positions, reserving 256. For run `i` from 0 through 7, use initialization `4800 + i`, shuffle seed `427901 + floor(i / 2)` and training seed 100987 for even `i` or 150217 for odd `i`. Replay used the same initial parameters, inputs, labels, update indices, and views for both trainers. Prefixes through step 279 matched across training horizons. The additional two epochs take the total to 325 updates.

```sh
"$compare" positions out/even 1000 100987
"$compare" positions out/odd 1000 150217
for panel in 451381 829181; do
  "$compare" positions "out/test-$panel" 1024 "$panel"
done
i=0
train=even
epochs=14
peak=0.0024
average=32
record="out/$i-$epochs.json"
"$runner" --benchmark-packed "out/$train/endgames-14.json" 256 64 2 "$epochs" children 7 \
  winograd --d4-cycle --init-seed "$((4800+i))" --shuffle-seed "$((427901+i/2))" > "$record"
set -- --warmup 24 --peak-rate "$peak" --average "$average" 4
"$runner" --refit-training "$record" --repeat 7 --math winograd "$@" > out/rust.json
PYTHONPATH=crates/bench/compare/python python3 crates/bench/compare/training/replay.py "$record" \
  --device gpu --precision highest "$@" --export out/jax.json
for panel in 451381 829181; do
  "$runner" --sweep-training "$record" --checkpoints out/rust.json out/jax.json \
    --positions "out/test-$panel/endgames-14.json" --readouts --value-errors --budgets 8,32,128
done
```

Set `peak=0.0018` and `average=12` for 12 epochs. Keep peak 0.0024 for both 14-epoch fits. The [linear warmup](../../src/rl/training.rs) reaches the peak at update 24. Both optimizers continue using the current weights. Only export averages the most recent checkpoints at intervals of four updates.

The HW5 runs used JAX 0.12.2 at highest precision. Alternate trainer order and rotate the three schedules. Start each fit with fresh optimizer state. Discard one cold fit and take the mean of eight warm medians in ms. P95 is the nearest rank across all 56 warm fits. The last fit supplies the exported parameters. Loss is the mean over its last 23 training updates. Spread is the mean across seeds of the largest absolute change in an exported weight across repeated fits relative to the last export. Repeated Rust exports matched exactly.

| Trainer | Epochs | Checkpoints | Median | P95 | Last Loss | Loss | Spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | 12 | 12 | 328.89 | 337.15 | 2.68425 | 2.69263 | 0 |
| JAX | 12 | 12 | 408.18 | 446.56 | 2.69408 | 2.68890 | 0.14448 |
| Rust | 14 | 12 | 383.87 | 390.36 | 2.62501 | 2.66387 | 0 |
| JAX | 14 | 12 | 475.90 | 507.14 | 2.59063 | 2.65509 | 0.22176 |
| Rust | 14 | 32 | 383.75 | 390.29 | 2.62501 | 2.66387 | 0 |
| JAX | 14 | 32 | 464.12 | 509.33 | 2.61440 | 2.65384 | 0.18544 |

Use two fresh reports, each with 1,024 positions. The two training sets, selection set and both reports contained 5,072 distinct roots even after accounting for the eight symmetries. Average both reports for each fitted model before comparing seeds. CE is policy cross entropy. Errors are squared errors. Direct play takes the policy mode. One ply maximizes the child value in the parent's frame. Search columns count optimal actions per 1,024 positions. Regret sums the lost outcome at 128 visits.

| Trainer | Epochs | Checkpoints | CE | Root MSE | Child MSE | Direct | One Ply | 8 | 32 | 128 | Regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | 12 | 12 | 1.98408 | 0.62903 | 0.78062 | 761.38 | 747.88 | 779.44 | 792.06 | 803.31 | 365.06 |
| JAX | 12 | 12 | 1.98513 | 0.62840 | 0.78110 | 756.75 | 749.69 | 778.94 | 796.19 | 804.94 | 362.19 |
| Rust | 14 | 12 | 1.98069 | 0.57800 | 0.76908 | 764.88 | 754.50 | 788.44 | 799.00 | 812.88 | 347.25 |
| JAX | 14 | 12 | 1.98138 | 0.58738 | 0.76884 | 765.00 | 755.31 | 788.81 | 804.50 | 810.38 | 352.69 |
| Rust | 14 | 32 | 1.97662 | 0.59756 | 0.76688 | 765.13 | 756.00 | 786.56 | 803.56 | 813.75 | 345.69 |
| JAX | 14 | 32 | 1.97475 | 0.59632 | 0.76635 | 767.00 | 759.19 | 788.81 | 803.13 | 814.38 | 345.75 |

Against 12 JAX epochs the main Rust run saved 24.44 ± 7.19 ms and gained 8.81 ± 2.98 optimal moves at 128 visits. At identical settings the saving was 80.38 ± 8.07 ms and the gain was −0.63 ± 1.87 moves. The CE difference at equal settings was +0.00187 ± 0.00125. Each uncertainty is one standard error of the eight paired differences, conditional on the shared data. These results do not establish equivalence.

### Count Both Kinds of Reversal

For the main Rust model, compare [readouts](../../crates/burn/examples/othello/decisions/explain/readouts.rs) of each tree on those same positions. In the last two columns count transitions between 32 and 128 visits. An optimal action replaced by another optimal action counts as neither a gain nor a loss.

| Rule | 8 | 32 | 128 | Regret | Recovered | Dropped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Played | 786.56 | 803.56 | 813.75 | 345.69 | 49.44 | 39.25 |
| Keep prior, β = 10 | 769.00 | 796.38 | 814.19 | 346.81 | 52.00 | 34.19 |
| Keep prior with KL cap | 784.50 | 798.69 | 806.69 | 359.62 | 29.31 | 21.31 |
| Reverse KL with cap | 785.19 | 802.00 | 810.44 | 353.38 | 32.12 | 23.69 |
| Half trace with KL cap | 788.06 | 797.88 | 802.25 | 367.00 | 16.00 | 11.63 |
| Reverse KL throughout | 762.44 | 773.81 | 777.88 | 410.75 | 84.69 | 80.63 |

The cap is 0.05 in the direction of the chosen update, with inverse temperature 10. The half trace mixes each continuation equally with the original prediction. It prevented many losses and also missed 33.44 corrections relative to the usual move. Applying the reciprocal update at every decision produced the most reversals. Keep the original recommendation available when changing the teacher distribution.

The [next experiment](ranking.md) fits two action rankings on independent positions and measures how often they repair a mistake or introduce a new one.

## Tie Coefficients across Eight Orientations

[`ResidualConfig::tie_square`](../../crates/burn/src/_residual/square.rs) copies the identity orientation to all eight members of each orbit. Use this to initialize a network. Applying it to an existing fit discards independently learned coefficients. [`Distillation::tie_square`](../../crates/burn/src/planning/_distillation.rs) keeps the sharing through optimization. Each packed CPU or CUDA update sums the eight derivatives of a shared parameter, updates one pair of Adam moments, then writes the same coefficient to each of the eight locations. Inference can still use the ordinary dense weights with a single view.

Input channels must be scalar fields on a square. The hidden width must be a multiple of eight. The first `side²` actions must index cells in row-major order. The remaining logits, including a pass, and the values must be invariant. The tests transform every orientation and compare both heads and the gradients. Expect small floating point differences when summing in different orders.

### Compare Sharing with Augmentation Alone

Use the first six records in [schedule S](smoothing.md#compare-two-training-schedules), including the original view cycling. Keep a common starting vector before projection, sample order, and 465 updates. For example, to add sharing to S on HW5, use the following command.

```sh
"$runner" --refit-training "$record" --tie-square --math winograd \
  --peak-rate 0.0027 --warmup 24 --cosine 96 0.0015 \
  --target-temperature 0.55 --average 32 4 --repeat 1 > out/tied.json
```

Calibrate each checkpoint with [`--fit-win-loss 0.9`](outcomes.md#guard-draw-predictions). Use the [selection panels](calibration.md#fit-features-of-the-board-and-moves) from seeds 161803 and 974873. Combine the two unfiltered samples to evaluate 4,096 roots. Alternate between the two 1,024-decision panels for search, starting with 161803. The table reports mean policy cross entropy on 1,849 decisions, value mean squared error overall and on 147 draws, and the number of correct moves at three budgets.

| Sharing | Peak | Final Rate | Decay Steps | Temperature | Average | Policy | Value | Draw | 8 | 32 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 0.0027 | 0.0015 | 96 | 0.55 | 32 | 1.9411 | 0.3582 | 0.1211 | 873.67 | 905.50 | 918.67 |
| On | 0.0027 | 0.0015 | 96 | 0.55 | 32 | 1.9516 | 0.3379 | 0.1852 | 868.67 | 900.50 | 915.50 |
| On | 0.0013 | 0.0005 | 128 | 0.55 | 32 | 1.9482 | 0.3428 | 0.1680 | 867.83 | 904.17 | 919.67 |
| On | 0.0013 | 0.0005 | 128 | 0.55 | 100 | 1.9445 | 0.3587 | 0.1269 | 870.00 | 905.00 | 920.17 |
| On | 0.0013 | 0.0005 | 128 | 0.82 | 32 | 1.9484 | 0.3461 | 0.1534 | 869.33 | 900.67 | 914.50 |
| On | 0.0013 | 0.0005 | 128 | 0.82 | 100 | 1.9449 | 0.3640 | 0.1158 | 869.00 | 899.83 | 918.83 |

Only the first two rows isolate tying. Before calibration, tying lowered value error from 0.5644 to 0.5013, while draw error rose from 0.1659 to 0.2289 and policy cross entropy rose from 1.9887 to 2.1000. After calibration the same tradeoff remained. In the fourth row, 128 visits recover 33.67 correct moves and drop 18.50 compared with 32 visits. The original recovers 35.00 and drops 21.83. The small gain at 128 comes with losses at lower budgets. Sharing stays optional. These are selection results and do not establish a gain on fresh positions.
