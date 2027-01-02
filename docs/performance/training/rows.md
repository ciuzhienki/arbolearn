# Reduce the First Filter Gradient by Rows

The input projection in the [packed trainer](../training.md#time-a-complete-fit) has few input channels. Computing its filter gradient directly can be cheaper than transforming each board. Use [`prepare_cuda_winograd_rows`](../../../crates/burn/src/planning/_distillation.rs) or `--math winograd-rows` for 8 × 8 images with one to eight channels, a hidden width of 16, 32, or 64 and 32, 64, or 128 images per update. A paired step counts both sets of images. Unsupported shapes return an error.

## What Changes

Only the first layer uses the new [reduction](../../../crates/burn/src/_residual/cuda/training/rows.cu). One block owns one input channel, one output channel, and one vertical offset. Two neighboring lanes read an eight-pixel row and exchange the two boundary pixels. The same data gives all three horizontal offsets, including zero padding. The block writes each parameter gradient once. The hidden layers still use the same Winograd plan. The first forward pass is unchanged. Adding the derivatives in a different order can change the trajectory after the first optimizer step.

### Short Fits on HW5

Keep 744 training positions, two residual blocks, and 69 updates. Use the same 1,000 positions from training seed 61590751 and the last 256 held out as in the [decay study](decay.md#compare-on-new-positions). Use shuffle seed 90731. Each entry below is the median and nearest-rank P95 in milliseconds over 39 warm fits. Reverse both the case order and the order of the two methods for the second run. Exclude one cold fit per block.

| Width | Value Input | Init | Winograd 1 | Rows 1 | Winograd 2 | Rows 2 |
|---:|---|---:|---:|---:|---:|---:|
| 32 | Roots | 6124 | 27.63 / 27.65 | 27.29 / 27.40 | 27.79 / 27.89 | 27.20 / 27.23 |
| 32 | Children | 6121 | 38.46 / 55.23 | 37.58 / 37.89 | 39.86 / 40.22 | 38.89 / 39.22 |
| 64 | Roots | 6122 | 44.33 / 44.88 | 43.24 / 43.70 | 44.82 / 82.23 | 43.91 / 44.62 |
| 64 | Children | 6123 | 72.54 / 73.05 | 69.83 / 71.29 | 73.00 / 73.43 | 70.89 / 71.23 |

All eight median reductions were between 1.2% and 3.8%. The large differences in two tail timings did not repeat. Every Rust block produced identical final weights across its own repetitions.

### Derivative and Policy Checks

Repeat the [mixed target study](decay.md#compare-on-new-positions) on [HW5](../../../crates/bench/measurements/hardware.md) with policy decay one. Use the same 16 training records, seven warm fits per record, and JAX 0.12.2 with combined batches and highest matrix precision. Each fit has 465 updates and 418,944 weights. Across the 16 first batches, the largest absolute loss difference against the JAX derivative audit was `4.64e-7`. The largest relative L2 gradient error was `9.13e-5` and the largest single derivative difference was `3.25e-4`, rounded up. Both Rust methods gave the same maxima. The [activation check](decay.md#find-which-derivatives-differ) explains how small forward differences can change a derivative.

Each checkpoint plays 2,048 held-out decisions on its assigned panel. Average the seven JAX checkpoints before comparing each seed. The final row reports paired standard errors across 16 seeds. The same panels recur, so these errors describe variation across fits on these positions.

| Trainer | Last 23 Losses | Train KL | Test KL | Root MSE | Direct Hits | Total Regret |
|---|---:|---:|---:|---:|---:|---:|
| Rust rows | 2.52075 | 0.61197 | 0.83805 | 0.47645 | 1,565.69 | 802.06 |
| JAX | 2.52087 | 0.61291 | 0.83806 | 0.47916 | 1,564.14 | 807.04 |
| SE of difference | 0.00262 | 0.00195 | 0.00028 | 0.00254 | 2.29 | 4.19 |

The means favor the row reduction on these metrics. Sampling variation is large enough that this experiment alone cannot establish an advantage in playing strength.

## Search from the Fitted Networks

Use the played action of the same search, first with the learned root prior and then with the [fixed power of 1.125](decay.md#calibrate-just-the-initial-prior). The power leaves the interior prior and the direct move alone. Entries are the mean number of optimal moves and the mean sum of regret over 2,048 decisions.

| Power | Trainer | 8 Visits | 32 Visits | 128 Visits |
|---:|---|---:|---:|---:|
| 1 | Rust rows | 1,624.31 / 695.25 | 1,662.31 / 622.38 | 1,686.25 / 578.38 |
| 1 | JAX | 1,623.58 / 694.92 | 1,658.90 / 628.35 | 1,683.91 / 582.97 |
| 1.125 | Rust rows | 1,624.06 / 695.50 | 1,662.13 / 622.88 | 1,687.44 / 576.69 |
| 1.125 | JAX | 1,623.31 / 695.70 | 1,659.65 / 627.04 | 1,684.70 / 581.34 |

At power one and eight visits Rust incurred 0.33 ± 2.49 more total regret despite 0.73 ± 1.62 more optimal moves. A count of mistakes gives each mistake the same weight. At power 1.125 the mean test KL was 0.83607 for Rust and 0.83602 for JAX, a difference of 0.00005 ± 0.00035. Neither a pointwise quality guarantee nor a uniform benefit from changing the root prior follows from these results.

## Alternate the Timing Order

Using the same records in increasing order, start with Rust on even seeds and JAX on odd seeds. Compute the median and P95 of seven warm fits for each trainer within each record. Take the median of each statistic over the 16 records. This avoids letting faster fits on one seed compensate for a miss on another in the pass counts.

| Device Time | Rust Rows (Milliseconds) | JAX (Milliseconds) | Smallest JAX / Rust | Rust No Slower |
|---|---:|---:|---:|---:|
| Median | 515.41 | 534.29 | 1.030 | 16 / 16 |
| P95 | 516.83 | 538.85 | 1.033 | 16 / 16 |

The largest initial loss difference was `4.66e-7`. Across the repeats the largest absolute difference from the first fit at a single weight was zero for Rust and 0.34103 for JAX. The mean of the recent training losses differed by +0.00069 ± 0.00265 for Rust relative to JAX in this timing run. Checkpoints for the preceding quality comparisons came from the separate derivative experiment.

## Reproduce

Create the [training records and test panels](decay.md#reproduce) with seven warm repetitions each. Save the records as `out/record-6800.json` through `out/record-6815.json`. The Rust trainer and the policy sweep run without Python. To repeat the full quality check use the checkpoint commands in that study with `--math winograd-rows` for the refit.

For a separate timing run, the optional [pair script](../../../crates/bench/compare/training/pair.py) alternates the first trainer on each record. Each block starts with a cold fit and waits for device work to complete. Process startup and data upload are outside the warm timings. The Rust command starts a new process for each block. JAX runs in the parent. Both exclude the first fit, including compilation. Use `--jax-first` to reverse the order. The strict check compares both time statistics for each individual record. With seven warm times P95 is the maximum.

```sh
set -- --warmup 24 --peak-rate 0.0027 --cosine 96 0.0015 --average 32 4 \
  --target-temperature 0.55 --root-value-weight 0.25 --root-value-epsilon 0.6 --policy-decay 1
PYTHONPATH=crates/bench/compare/python python3 crates/bench/compare/training/pair.py \
  --runner "$runner" --math winograd-rows --require-no-slower \
  out/record-680[0-9].json out/record-681[0-5].json -- "$@"
```

The script prints losses and deviations from the first fitted weights separately. Its exit status checks latency. Inspect the quality metrics and sweeps independently.
