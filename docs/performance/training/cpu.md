# Compare CPU Training on x86 and Arm

Start with the [Rust build and corpus](../training.md#reproduce-the-experiment) of 1,000 solved Othello positions. Run the commands from the repository root with `runner` and `cases` set as in that example. For the optional JAX comparison, [set up the reference replay](records.md#check-a-record-independently).

Use identical batches and labels to isolate arithmetic. When a faster fit leaves time for extra updates, evaluate both exported models with [the same Rust planner](#score-paired-checkpoints-in-rust). Report elapsed time and decision quality separately.

## Recheck the Short Fits on x86

On [HW9](../../../crates/bench/measurements/hardware.md) with two logical CPUs, use `cpu-fast`, two Rayon threads, one BLAS thread, JAX 0.12.2 on CPU and the 1,000 solved positions above. Use initialization 6153, shuffle seed 90731, and two epochs. Give the 16-channel model one residual block and the 32- and 64-channel models two. Each entry is the warm median / nearest-rank p95 in milliseconds. Only nine warm fits make the p95 the slowest of nine.

| Width | Labels | Rust | JAX Step |
|---:|---|---:|---:|
| 16 | Children | 174.96 / 225.79 | 191.06 / 210.61 |
| 16 | Roots | 140.19 / 185.27 | 115.41 / 127.34 |
| 32 | Children | 589.14 / 1372.99 | 979.42 / 2495.64 |
| 32 | Roots | 298.76 / 323.03 | 508.85 / 797.76 |
| 64 | Children | 1653.93 / 3156.87 | 3511.25 / 5291.12 |
| 64 | Roots | 827.09 / 880.45 | 1617.43 / 2968.54 |

Keep the faster JAX dispatch in the comparison. In an earlier pass on these six records, `scan` took 1,619 to 139,630 ms and lost to the compiled step on every record. The [CPU Adam update](../../../crates/burn/src/_adam.rs) streams the parameters and moments together. At width 16 the [hidden products](../../../crates/burn/src/_residual/cpu/narrow.rs) use contiguous 16×16 filter rows, transposing the small square on the stack on the reverse pass. Three paired runs of 15 refits each measured lower medians for this change alone on both inputs. The recorded final weights matched exactly.

The short runs still lost both 16-channel comparisons on at least one metric. Repeat these two records with 41 warm fits and reverse the order. Timing varies considerably across runs on this shared CPU.

| Labels | First Trainer | Rust | JAX Step |
|---|---|---:|---:|
| Roots | Rust | 61.61 / 67.74 | 112.57 / 129.37 |
| Children | JAX | 143.88 / 246.78 | 194.29 / 473.48 |
| Roots | JAX | 61.80 / 66.99 | 125.40 / 337.57 |
| Children | Rust | 106.10 / 179.63 | 192.31 / 206.21 |

## Check Rounding and Latency on Arm

The 16-channel [training products](../../../crates/burn/src/_residual/cpu/narrow.rs) also operate directly on contiguous tiles on AArch64. The two-channel input uses two separately rounded products like the short dot in `gemm` 0.19. Fusing the second multiply and add changed individual outputs by up to 1.19 × 10⁻⁷ in a probe. The hidden 16×16 filters use fused multiply-add in both directions. This distinction matters when a later activation is near a gate.

On one pinned AArch64 core compare the previous general matrix products and the specialized products. Use 1,000 positions with 14 empty squares from seed 176314653, 256 held out, initialization 20100, shuffle seed 270503, width 16, one block, and two epochs. Read each record in Rust with `--refit-training RECORD --require-exact --repeat 29`. Reverse the order for the second pair. Values are median / nearest-rank P95 in milliseconds after warmup. Both orders reproduced all 72,480 weights bit for bit.

| Labels | First Implementation | General | Specialized |
|---|---|---:|---:|
| Roots | General | 113.34 / 114.60 | 110.54 / 111.95 |
| Roots | Specialized | 112.71 / 113.22 | 110.52 / 111.15 |
| Children | General | 192.14 / 192.98 | 182.01 / 185.55 |
| Children | Specialized | 193.53 / 194.25 | 185.02 / 185.91 |

A second comparison used the same Arm input with two epochs, 41 warm refits and `--require-exact`. The [backward pass](../../../crates/burn/src/_residual/cpu/training.rs) selects a zero derivative directly for an inactive gate. The [convolution derivatives](../../../crates/burn/src/_residual/cpu/training/adjoints.rs) keep the fixed board dimensions visible inside the hot loops. Both launch orders produced byte-identical checkpoints.

| Labels | First Version Timed | Previous Median / P95 | Updated Median / P95 |
|---|---|---:|---:|
| Roots | Previous | 127.50 / 172.54 | 106.29 / 115.55 |
| Roots | Updated | 118.91 / 134.04 | 105.12 / 116.08 |
| Children | Previous | 207.96 / 225.81 | 172.13 / 177.23 |
| Children | Updated | 205.34 / 208.32 | 174.60 / 179.87 |

## Spend the Arm Speedup on More Training

Keep two epochs without augmentation for JAX and compare a three-epoch Rust fit using alternating D4 views. This measures a change of training recipe. Use the same record on both sides when isolating arithmetic or the backend. Each of 16 datasets contains 1,000 positions. Reserve 256 as a holdout. Generate dataset `i` with seed `217439441 + 113161*i` and use `32800 + i` and `1150071 + i` as the initialization and shuffle seeds. The network has width 16 and one block. Alternate backend order and label order. Pin one Arm core and time 47 warm fits. The CPU reference uses `--stepwise --combine --precision highest`.

Use `--target-temperature 0.35 --peak-rate 0.0032 --warmup 4 --cosine 24 0.0016 --average 4 1`. For roots use `--root-value-epsilon 0.16`. For children use `--root-value-weight 0.125 --root-value-epsilon 0`. Root-only training already uses the same input for both heads. Its value label can change independently without a second loss or a mixing weight.

| Labels | Rust | JAX | Both Times No Slower | Worse Means, Original / Longer | Worse Individual Metrics, Original / Longer |
|---|---:|---:|---:|---:|---:|
| Roots | 158.49 / 165.74 | 201.57 / 206.04 | 16 of 16 | 9 / 2 | 53 / 42 |
| Children | 263.26 / 270.75 | 348.71 / 360.60 | 16 of 16 | 7 / 0 | 61 / 13 |

Times in milliseconds are the medians across fits of the median and P95 within each fit. Grade the original Rust two-epoch refit and the longer fit against the same saved JAX weights using the [paired reader](#score-paired-checkpoints-in-rust). Each group has 19 means and 304 individual comparisons. All label changes apply only to training. Compare the final weights on the same labels. Training losses from different objectives have no direct interpretation as a quality difference.

For the longer root fit, training and test value MSE rose by 0.00553 and 0.00833. On 1,024 further positions per fit the test gap was 0.00737. The longer child fit lost four of the 304 individual comparisons on this second evaluation and none of the means. Use four extra sets with seeds `341336081 + 119993*j` and `j = i % 4`. Reusing a set across fits introduces shared sampling variation. The strict per-fit check failed for both label sources.

## Repeat the Arm Comparison on New Fits

Reduce the root-only `--root-value-epsilon` from 0.16 to 0.08 on the development data, then freeze the choices. Keep the child settings and both learning schedules unchanged. On a single Arm CPU, use 24 new 1,000-position files with seeds `392392627 + 117643*i` for `i` from 0 through 23. Initialize with `39800 + i` and shuffle with `1161779 + i`. Each trainer runs 47 warm fits. The table gives times in milliseconds. Use `--time-host --stepwise --combine --precision highest` for the JAX CPU replay. All warm repeats within each implementation produce the same weights.

| Labels | Rust Median / P95 | JAX Median / P95 | Both Times Pass | Worse Means, Original / Longer | Worse Individual Metrics, Original / Longer |
|---|---:|---:|---:|---:|---:|
| Roots | 159.70 / 165.85 | 202.60 / 207.72 | 24 of 24 | 6 / 0 | 67 / 47 |
| Children | 263.34 / 271.89 | 348.53 / 360.07 | 23 of 24 | 10 / 0 | 105 / 15 |

The longer Rust fit improves all 19 means on the 256 held-out positions per file. Root-only training and test value MSE change by −0.00153 ± 0.00027 and −0.00155 ± 0.00037. The 128-visit regret per position falls by 0.07633 ± 0.01438 for root labels and 0.10335 ± 0.01215 for child labels. The strict per-fit quality check still fails in both groups.

For child labels at `i = 3`, Rust takes 268.26 / 416.35 ms and JAX takes 351.35 / 362.49 ms. Nine consecutive Rust fits, numbers 28 through 36, take 328 to 453 ms. The weights stay identical. Keep this failure in the count. The timing sequence alone does not identify the cause. Repeating the same pair with JAX first and then with Rust first gives p95 times of 283.35 vs 377.33 ms and 285.18 vs 384.95 ms. A control on file zero between these runs gives 296.62 vs 377.86 ms. All three repeats pass.

Regrade the 24 pairs on 1,024 further positions each, rotating among six panels generated with seeds `474771451 + 121087*j`, where `j = i % 6`. All 19 means again favor the longer Rust recipe. Of 456 individual comparisons, 35 still favor JAX with root labels and eight with child labels.

## Trace Rounding across an Equal Number of Updates

Repeat the 24 Arm pairs above at width 16 with one block, using `--d4-alternate` for both trainers. Both now consume the same three passes (69 updates) and the same settings. Use 31 warm fits per record and a single CPU. Switch from the root options below to `--root-value-weight 0.125 --root-value-epsilon 0` for child supervision.

```sh
python3 crates/bench/compare/training/pair.py --runner "$runner" --cpu --loss-curve \
    --require-no-slower record.json -- --target-temperature 0.35 \
    --root-value-epsilon 0.08 --peak-rate 0.0032 --warmup 4 \
    --cosine 24 0.0016 --average 4 1
```

All 48 pairs passed both latency checks. Medians across fits were 149.74 / 154.61 ms for Rust and 292.00 / 319.47 ms for JAX with roots, 235.41 / 239.14 and 543.58 / 568.01 ms with children. Both produced identical weights across their own repeats. The 19 quality measures still disagree. Each entry counts worse means out of 19, then worse individual results out of 456.

| Labels | Original 256 Positions | Independent 1,024 Positions |
|---|---:|---:|
| Roots | 14 / 155 | 11 / 186 |
| Children | 7 / 169 | 7 / 211 |

`--loss-curve` reports the two pre-update loss sequences, their maximum absolute difference and its first one-based update after timing. Use it with equal schedules. Inspect four records with large held-out policy KL differences in each group (roots 0, 8, 12, 14 and children 6, 10, 19, 22). These are selected diagnostics. The gap first reaches 0.0001 at updates 29 through 48 with roots and 16 through 30 with children. Peaks occur at updates 54 through 69 and range from 0.00106 to 0.03021. In a separate first-step audit with the same labels and the recorded base learning rate, the mean absolute error against the f64 update across 72,480 weights and eight records was 6.23 × 10⁻¹⁰ in Rust and 4.97 × 10⁻⁹ in JAX.

Changing the f32 complements in Adam from `1 − β` to literal 0.1 and 0.001 more than halved the mean absolute curve difference on each selected group. Across all 24 child fits it brought final weights closer to JAX on only seven fits. The original test policy KL difference moved from −0.00022 to +0.00055 and the value MSE difference from +0.00045 to +0.00109. Keep the original optimizer. Matching the loss curve alone can favor a worse checkpoint.

## Extend the Same Arm Schedule on New Positions

Both implementations use `--d4-alternate` from the beginning. Keep the preceding three-pass JAX recipe. Compare a five-pass Rust run with exactly the same first 69 batches and views, followed by 47 further updates. For roots set `--root-value-epsilon 0.1 --average 16 1`. For children set `--target-temperature 0.45 --policy-decay 1.5`. Keep all other settings. The objectives and number of updates differ, so compare the exported models on the same original labels. Use the preceding equal-work test to isolate arithmetic.

Generate 24 more training files with seeds `637139851 + 149197*i`. Use 744 of the 1,000 solved decisions for training. Initialize with `42300 + i` and shuffle with `1276821 + i`. Grade on the remaining 256 and separately on six further panels of 1,024 with seeds `699300193 + 154001*j` and `j = i % 6`. Each fit has 31 warm repetitions. Entries under each evaluation count worse means out of 19 and worse individual results out of 456. CPU times are medians across fits in milliseconds.

| Labels | Rust Median / P95 | JAX Median / P95 | Both Times Pass | Holdout | Further Panels |
|---|---:|---:|---:|---:|---:|
| Roots | 236.9 / 238.9 | 274.8 / 278.8 | 23 of 24 | 0 / 119 | 0 / 74 |
| Children | 394.6 / 397.0 | 483.3 / 491.1 | 24 of 24 | 2 / 100 | 0 / 45 |

On child fits the direct error rate and regret increase by 0.00407 and 0.00521 on the holdout. On the further panels the changes are −0.00911 and −0.01790. With 128 visits the further-panel regret differences are −0.05127 for roots and −0.04317 for children. Ten root fits and eleven child fits still have higher root value MSE on that evaluation. The larger panel changes which differences are apparent. Sharing a panel across four fits also shares evaluation noise.

## Skip Zero Policy Derivatives on Arm

The [CPU learner](../../../crates/burn/src/_residual/cpu/training/policy.rs) can store a contiguous feature row per action during a fit. Transpose the policy matrix once on entry and once on export using the gradient scratch buffer. Keep the Adam moments, policy decay and tail average in that same order. The dense forward pass still checks every logit. Both backward products skip zero derivatives while preserving the order of all contributing rows. The current selection requires at most 25% legal slots in each batch, complete 16-row worker chunks, 32 to 128 actions, and at least 128 features. Tied coefficients keep their original indexing.

Repeat the five-pass comparison above on fits 8, 4, 13, 7, 5, 12, 1, and 0. Compare the two Rust paths in alternating order on one worker, with 15 warm repetitions each. All 116 losses and all 72,480 exported weights matched in each of the 16 pairs. Every pair improved both timings, measured in milliseconds.

| Labels | Dense Median / P95 | Sparse Median / P95 |
|---|---:|---:|
| Roots | 236.77 / 237.78 | 212.82 / 214.30 |
| Children | 392.91 / 396.63 | 368.33 / 372.59 |

## Compare Local Policy Adjustments

[Amplify nearby features](../../design/learning.md#train-on-grids) only on the final export. On the 24 earlier development fits, using gains 2.25 and 0.93 with radius one reduces the number of individual losses against unchanged JAX weights from 107 to 69 with root supervision and from 73 to 54 with child supervision. Tuning and evaluation here share the development data.

Apply exactly the same transformation to **both** trainers on the 24 newer fits from the five-pass comparison. Each row gives counts of worse means and individual losses. Regret uses the further panels and 128 visits. Negative differences favor Rust.

| Labels | Holdout | Further Panels | Regret Difference ± Paired SE |
|---|---:|---:|---:|
| Roots | 2 / 102 | 0 / 63 | −0.06746 ± 0.00889 |
| Children | 0 / 79 | 0 / 41 | −0.04508 ± 0.00773 |

The two regressions with roots are cross entropy and KL. Both rise by 0.00023 ± 0.00379 on the same labels. Their differences are equal because the target entropy cancels. Test KL on the further panels falls by 0.00521 ± 0.00236. This comparison changes neither the training targets nor the value weights relative to the preceding five-pass study.

## Compare Training Recipes on New Data

For an end-to-end comparison within a time budget, [`pair.py`](../../../crates/bench/compare/training/pair.py) accepts separate learning schedules after `--rust-only` and `--jax-only`. Put common parameters first after `--`. The per-trainer options cannot override common options or change the hardware, input records, or timing protocol. Keep a single common recipe and equal record lengths for `--loss-curve`. Different targets change the initial loss.

On one AArch64 core, use width 16, one block, alternating views and 744 training positions out of 1,000. Compare five Rust passes (116 updates) with three JAX passes (69 updates). Each pair starts from the same weights and shares the first 69 batches. Run 31 warm fits per record. Both sides use the same radius-one policy transformation during grading. Run each fit on its 256 holdouts and a further 1,024 solved positions from a separate file. Score all reference repeats.

In a first set of 24 fits, generate training files with seeds `847231001 + 175229*i` and further files with `936175013 + 182881*i`. Use initialization `50731 + i` and shuffle `1495819 + i`. The initial Rust child recipe used temperature 0.45, root weight 0.18, root epsilon zero, and four final checkpoints. Child value MSE was worse by 0.01797 ± 0.00922 on holdouts and 0.00984 ± 0.00775 on further positions. An exploratory check on these holdouts found that fully averaging the candidate's value weights across symmetries increased MSE. Partial averaging and a smaller gain on **both** trainers were worth testing on new data.

Freeze the following choices before drawing 24 fresh files of each kind. Use training seeds `1089164219 + 113543*i`, further seeds `1194720053 + 114601*i`, initialization `58321 + i` and shuffle `1687829 + i`. The commands show one pair per label source. Set `roots5`, `roots3`, `children5` and `children3` to the corresponding packed records, prepared with `--d4-alternate`. Use four groups of six with alternating trainer order.

```sh
python3 crates/bench/compare/training/pair.py --runner "$runner" --cpu \
    --save-quality root-results --quality-locality 1 2.25 0.93 \
    --longer-record "$roots5" "$roots3" -- --peak-rate 0.0032 --warmup 4 --cosine 24 0.0016 \
    --rust-only --policy-decay 1.5 --target-temperature 0.40 --root-value-epsilon 0.085 --average 24 1 \
    --jax-only --target-temperature 0.35 --root-value-epsilon 0.08 --average 4 1
python3 crates/bench/compare/training/pair.py --runner "$runner" --cpu \
    --save-quality child-results --quality-locality 1 2.25 0.93 --quality-symmetry 0.25 0.875 \
    --longer-record "$children5" "$children3" -- --peak-rate 0.0032 --warmup 4 --cosine 24 0.0016 \
    --rust-only --policy-decay 1.5 --target-temperature 0.425 --root-value-weight 0.16 \
    --root-value-epsilon 0.025 --average 12 1 \
    --jax-only --target-temperature 0.35 --root-value-weight 0.125 --root-value-epsilon 0 --average 4 1
```

The adjustment options in these commands populate the grading manifest. The runs used the same value settings in the child manifest. Fit times in milliseconds cover training and export, with grading separate. The entries are medians across the 24 records for each statistic. Both warm latency statistics favored Rust on all 48 records. On both trainers the repeated fits within each record had zero measured weight spread.

| Labels | Rust Median / P95 | JAX Median / P95 | Rust / JAX Updates per Second |
|---|---:|---:|---:|
| Roots | 214.7 / 219.5 | 274.3 / 278.4 | 540 / 252 |
| Children | 370.6 / 372.9 | 480.0 / 487.2 | 313 / 144 |

For each panel report the difference Rust minus JAX, with one paired standard error across fit means. The last column counts individual losses across 24 × 19 paired metrics. These metrics share observations and are correlated.

| Labels | Panel | Child Value MSE | 128-Visit Regret | Worse Means / Individual Losses |
|---|---|---:|---:|---:|
| Roots | Holdout | −0.02961 ± 0.00916 | −0.04753 ± 0.01334 | 1 / 60 |
| Roots | Further | −0.02871 ± 0.00911 | −0.03947 ± 0.00893 | 0 / 50 |
| Children | Holdout | −0.01168 ± 0.00455 | −0.02832 ± 0.01019 | 0 / 79 |
| Children | Further | −0.01641 ± 0.00324 | −0.03935 ± 0.00664 | 0 / 30 |

The one adverse mean was holdout value MSE with root supervision, +0.000028 ± 0.000285. Twelve fits favored each side. On the further panels the difference was −0.000067 ± 0.000258. These runs compare complete recipes. Multiple parameters changed together and the experiment does not identify any single cause of the improvement.

## Score Paired Checkpoints in Rust

The [quality reader](../../../crates/burn/examples/othello/training/quality.rs) accepts a JSON manifest. Every panel names a training record, a nonempty list of candidate checkpoints and a nonempty list of reference checkpoints in the recorded parameter layout. Paths are relative to the manifest unless absolute. An optional `positions` path replaces the built-in holdout with independent solved positions. The reader checks symmetry and overlap, including child states across splits. Use independent records and separate paths for each checkpoint. Repeated warm fits of one record belong to one panel.

```json
{
  "budgets": [8, 32, 128],
  "panels": [
    {
      "record": "fit.json",
      "candidate": ["rust.json"],
      "reference": ["first.json", "second.json"]
    }
  ]
}
```

```sh
"$runner" --paired-quality panels.json --require-no-worse > quality.json
```

Use an optional top-level `"policy_locality": [1, 2.25, 0.93]` to apply the [same grid adjustment](../../../crates/burn/src/_residual/local.rs) to **both** sets of raw weights before grading. The Python comparison driver can write this field with `--quality-locality 1 2.25 0.93` and `--save-quality`. This affects grading alone. To fold the transform into a packed Rust export and include its cost in each end-to-end training time, use `--refit-training RECORD --policy-locality 1 2.25 0.93`. Leave the shared field out when grading files already transformed.

The same frozen Rust planner grades both sides. It counts a decision as correct if it chose **any** optimal move. Regret is the outcome gap from the best move, averaged over all decisions. The report also includes policy cross entropy and KL, root and child value errors, and mistakes and regret at depth one and each visit budget. Every column uses lower values for better outcomes. Average repetitions within each group, then weight the paired differences equally across records. The paired standard error is absent for one pair. It describes variation across independent fits and cannot measure test-set uncertainty on reused positions. The strict flag prints the report before failing if any candidate group has a larger mean loss on any metric in any panel. The reader can recognize copied fit inputs. The experimenter still has to choose independent seeds and data.

The optional [JAX comparison](../../../crates/bench/compare/training/pair.py) writes such a manifest. It includes one exact Rust replay and every warm JAX checkpoint. Give it a new directory. It records the original training record path, so keep the input file available. Without Python, supply saved checkpoints from any compatible trainer.

```sh
"$runner" --benchmark-packed "$cases" 256 16 1 2 roots 41 \
  --init-seed 6153 --shuffle-seed 90731 > roots.json
python3 crates/bench/compare/training/pair.py --cpu --runner "$runner" \
  --save-quality frozen --require-no-slower roots.json
"$runner" --paired-quality frozen/panels.json --require-no-worse
```

In the [six x86 configurations](#recheck-the-short-fits-on-x86), the same seed and positions gave a mean direct error rate of 36.07% in Rust versus 36.33% in JAX. At 128 visits it was 41.73% versus 41.41%, and mean regret was 0.73047 versus 0.72070. These are descriptive averages over configurations sharing data. The strict quality check failed. Repeating identical deterministic weights through the reader now reuses the last evaluation while keeping all repetitions in the report.
