# Choose a Trainer for 8×8 Boards

For repeated search distillation on [HW5](../../../crates/bench/measurements/hardware.md), the best convolution algorithm depended on the width of the network. The [Rust interface](../../../crates/burn/src/planning/_distillation.rs) can choose a plan from the first batch before opening a CUDA device. A joint batch of 64 positions has 64 images. A policy batch of 64 roots paired with 64 child value examples has 128.

```rust
let plan = schedule.cuda_board_plan()?;
let mut trainer = schedule.prepare_cuda_plan(0, plan)?;
assert_eq!(trainer.plan(), plan);
trainer.capture()?;
let result = trainer.fit(&initial_weights)?;
```

The plan requires 1 to 8 input channels and 32, 64, or 128 images per update. Width 16 with at least one residual block selects `CudaFitPlan::Board`. Width 32 with at least one block selects `CudaFitPlan::WinogradTiles`. Width 32 without hidden convolutions and width 64 use [`CudaFitPlan::WinogradRows`](rows.md). Count a pair of policy and critic boards as two images. Preparation checks the remaining batches. An unsupported shape or missing CUDA primitive is an error. For the general default call `prepare_cuda(ordinal)`. Save the **concrete plan** with the schedule. Different summation orders can move an activation across zero and change later Adam steps.

## Width 16

The [direct kernel](../../../crates/burn/src/_residual/cuda/training/board.cu) keeps the channels of a pixel adjacent. A block loads two boards and a 3×3 filter into shared memory. A warp computes four rows. The forward pass also adds the residual where needed and applies ReLU. The reverse pass reuses the filter entries with reversed spatial offsets. The input projection still accepts a different channel count. Filter gradients retain a fixed reduction order.

For 128 images one hidden forward pass took 13.82 µs and the input gradient took 12.77 µs in isolation on HW5. A [scalar check](../../../crates/burn/src/_residual/cuda/training/tests/hidden.rs) uses integer values small enough to compare all spatial sums exactly. Training tests also compare gradients on ordinary data, repeated graph replays, and the two input layouts.

## Time the Full Schedule

Use the [same solved positions](decay.md#compare-on-new-positions) from training seed 61590751. Hold out the last 256 of 1,000 positions. Fit two residual blocks over 69 updates with shuffle seed 90731. Initialize children with seed 6120 and roots with seed 6125. Each cell reports the median and nearest-rank p95 in ms over 51 warm fits. Each row starts from the recorded parameters, labels, learning rates and batch order. The two runs reverse the order of the trainers. JAX 0.12.2 uses its highest convolution precision.

| Value Input | First Trainer | Rust `fma-board` | JAX | Recent Loss, Rust / JAX |
|---|---|---:|---:|---:|
| Children | Rust | 15.23 / 22.28 | 49.42 / 54.35 | 2.74362 / 2.74399 |
| Children | JAX | 15.39 / 15.57 | 24.40 / 47.15 | 2.74362 / 2.74397 |
| Roots | JAX | 10.87 / 10.93 | 17.06 / 26.53 | 2.00139 / 2.00133 |
| Roots | Rust | 10.87 / 10.91 | 17.81 / 29.52 | 2.00139 / 2.00133 |

An earlier separate run of the general Rust `fma` plan took 28.01 ms for children and 20.32 ms for roots at the median. In both paired runs the first-loss gap was below 3 × 10⁻⁸. The largest weight spread across Rust repetitions was zero. For JAX it was 0.00419 for children and 0.00320 for roots. **JAX had the smaller recent loss on roots.** These timing runs reuse a single initial network per input type. They do not measure the quality of subsequent search.

### Increase the Channel Count

Repeat the 69-update benchmark on HW5 with `winograd-rows`. Use initialization seeds 6121, 6124, 6123, and 6122 in table order. The two runs reverse the order within each pair. Each Rust fit reproduced the recorded weights on exact replay. Each cell gives the median / p95 in ms over 51 warm fits.

| Width | Labels | Rust Run 1 | JAX Run 1 | Rust Run 2 | JAX Run 2 |
|---:|---|---:|---:|---:|---:|
| 32 | Children | 38.09 / 39.19 | 39.41 / 43.81 | 38.85 / 46.39 | 40.20 / 47.49 |
| 32 | Roots | 27.27 / 42.29 | 24.35 / 33.03 | 27.77 / 28.62 | 44.84 / 52.28 |
| 64 | Children | 71.10 / 71.79 | 73.73 / 75.47 | 73.41 / 73.85 | 75.03 / 76.35 |
| 64 | Roots | 44.32 / 55.57 | 45.57 / 51.15 | 45.38 / 47.31 | 65.53 / 78.27 |

The root-only batches exposed two failures out of eight comparisons. JAX won both timing metrics at width 32 in run one and had the better p95 at width 64. The wider JAX timing range makes a single order unreliable. Keep the two outcomes separate.

### Reuse the Transformed Tiles

At width 32 the [tiled kernel](../../../crates/burn/src/_residual/cuda/training/tiles.cu) transforms a 3×3 hidden filter once per use. Keep the transformed tiles of a whole board in shared memory. The forward and reverse passes both use 2×2 output tiles. Keep the row reduction for filter gradients. The concrete CLI plan is `winograd-tiles`. It accepts the same image counts, requires at least one hidden block and rejects other widths.

Repeat the preceding four pairs on the same HW5 with 95 warm fits per trainer and both orders. Use `winograd-tiles` for 32 and retain `winograd-rows` for 64. Run one starts with Rust on children and JAX on roots. Run two reverses both. Every Rust fit reproduced its own recorded weights on exact replay.

| Width | Labels | Rust Run 1 | JAX Run 1 | Rust Run 2 | JAX Run 2 |
|---:|---|---:|---:|---:|---:|
| 32 | Children | 35.41 / 35.81 | 40.50 / 41.96 | 36.12 / 36.52 | 40.88 / 42.53 |
| 32 | Roots | 22.52 / 32.21 | 43.65 / 49.84 | 22.80 / 31.55 | 43.60 / 48.27 |
| 64 | Children | 74.27 / 75.07 | 76.75 / 85.41 | 75.31 / 76.62 | 76.88 / 78.22 |
| 64 | Roots | 46.35 / 47.16 | 49.55 / 70.57 | 47.24 / 47.88 | 48.37 / 49.53 |

All eight pairs passed both timing checks. The comparison at width 64 still depends on device load. Its smallest median margin is 1.13 ms. The largest gap on the initial loss was 6.38 × 10⁻⁷. For 32 channels the recent loss on children was 2.62260 in Rust and 2.62429 to 2.62433 in JAX. On roots JAX led by less than 0.00003. At 64 channels JAX led by 0.00116 to 0.00196 on children and 0.00052 to 0.00054 on roots. A time win does not establish a quality win.

## Follow 465 Updates at Width 16

Use [the 16 independent training records and two decision panels](decay.md#compare-on-new-positions) with initialization seeds 7100 through 7115. Keep the same mixed targets, 20 passes, symmetry cycle, learning rates, averaging, and decay coefficient one. Use two residual blocks and `fma-board`. Compare one deterministic Rust fit per seed to the mean of all seven warm JAX fits on the same batches.

Both time requirements passed on all 16 pairs. The median of the warm medians was 113.073 ms for Rust and 186.650 ms for JAX. The corresponding p95 medians were 118.847 and 194.915 ms. The largest first-loss gap was 9.38 × 10⁻⁷ or less. The mean recent loss was 2.59218 in Rust and 2.59311 in JAX. The maximum within-fit weight spread was zero in Rust and 0.27409 in JAX.

| Metric | Rust | JAX | Rust Minus JAX ± Paired SE |
|---|---:|---:|---:|
| Train policy KL | 0.713608 | 0.713023 | +0.000585 ± 0.000393 |
| Train value MSE | 0.523939 | 0.524885 | −0.000946 ± 0.001298 |
| Train optimal / 744 | 659.75 | 661.14 | −1.39 ± 0.78 |
| Train total regret | 133.31 | 130.56 | +2.75 ± 1.26 |
| Test policy KL | 0.854078 | 0.854252 | −0.000174 ± 0.000236 |
| Test value MSE | 0.529971 | 0.531040 | −0.001069 ± 0.001317 |
| Direct optimal / 2,048 | 1,543.13 | 1,543.28 | −0.15 ± 1.85 |
| Direct total regret | 845.19 | 845.47 | −0.29 ± 3.06 |
| 8 visits optimal | 1,579.94 | 1,578.57 | +1.37 ± 1.48 |
| 8 visits total regret | 774.31 | 776.21 | −1.89 ± 2.80 |
| 32 visits optimal | 1,608.94 | 1,610.46 | −1.53 ± 2.27 |
| 32 visits total regret | 721.31 | 717.15 | +4.16 ± 3.78 |
| 128 visits optimal | 1,629.38 | 1,631.07 | −1.70 ± 2.43 |
| 128 visits total regret | 684.44 | 677.71 | +6.72 ± 3.71 |

The per-seed differences vary more than the mean differences on most metrics. The evidence supports faster fits on this workload. The direct and 128-visit scores still favor JAX on average. A speed win does not establish equivalent policy quality.

## Trade Training Time for Decision Quality

Select on six development records (initialization 7300 to 7305), each with 256 validation positions. The original 20-pass fit used peak rate 0.0027, final rate 0.0015, decay 1, 32 averaged samples, policy temperature 0.55 and root weight 0.25 with ε = 0.6. The selected 26-pass fit used 0.0033, 0.0012, 1.5, 48, 0.40, 0.35 and 0.5 respectively. Both warm up for 24 steps, use a final cosine schedule of 96 steps, sample the average every four steps and cycle through all eight orientations. The comparison changes several factors together.

Freeze those choices. For `i` from 0 through 15 generate a new 1,000-position file with seed `97418243 + 95231*i`. Use initialization `7500 + i`, shuffle seed 1070451, and the first 744 training positions. Build two separate decision panels from four files of 1,024 positions with seeds `124831793 + 104677*j` for `j` from 0 through 3. Pair consecutive files and use panel `(i / 2) % 2` with integer division. Grade every warm JAX checkpoint on its assigned panel. The Rust checkpoint was identical on all seven warm repetitions. Use the same Rust search and the visit winner for both trainers. Report the mean paired change over fits and its standard error. Shared decision panels limit interpretation across new positions.

| Training Passes | Rust Median / P95 (Milliseconds) | JAX Median / P95 (Milliseconds) | Pairs Passing Both | Largest JAX Weight Spread |
|---|---:|---:|---:|---:|
| 20 / 20 | 113.22 / 123.78 | 186.86 / 216.90 | 16 / 16 | 0.18661 |
| 26 / 26 | 146.82 / 150.11 | 333.41 / 354.07 | 16 / 16 | 0.32651 |
| 26 / 20 | 146.82 / 150.11 | 186.86 / 216.90 | 16 / 16 | 0.18661 |

Times are medians of the per-record medians and p95s. The last row reuses the measurements above. Its two objectives differ, so comparing raw first or recent loss between them would be misleading. In the next table a positive count means Rust picked more optimal moves. For KL, MSE and total regret lower is better.

| Rust Minus JAX | 20 / 20 | 26 / 26 | 26 / 20 |
|---|---:|---:|---:|
| Train policy KL | −0.00133 ± 0.00069 | −0.00020 ± 0.00049 | −0.03806 ± 0.00164 |
| Train value MSE | −0.00079 ± 0.00173 | −0.00046 ± 0.00133 | −0.10789 ± 0.00446 |
| Train optimal / 744 | +1.99 ± 0.79 | +0.63 ± 0.80 | +12.24 ± 1.57 |
| Train regret | −2.97 ± 1.38 | −0.54 ± 1.21 | −17.54 ± 2.42 |
| Test policy KL | −0.00034 ± 0.00018 | −0.00053 ± 0.00021 | −0.01409 ± 0.00075 |
| Test value MSE | −0.00088 ± 0.00140 | −0.00060 ± 0.00108 | −0.09123 ± 0.00322 |
| Child value MSE | −0.00006 ± 0.00050 | +0.00035 ± 0.00052 | −0.03161 ± 0.00121 |
| Direct optimal / 2,048 | −0.99 ± 1.64 | +0.01 ± 1.68 | +19.45 ± 2.54 |
| Direct regret | +2.17 ± 2.97 | −0.75 ± 3.39 | −36.46 ± 4.45 |
| Depth one optimal | +2.30 ± 1.94 | −3.12 ± 1.68 | +37.68 ± 2.59 |
| Depth one regret | −3.93 ± 3.25 | +6.82 ± 3.30 | −68.12 ± 5.17 |
| 8 visits optimal | +0.08 ± 1.86 | −0.65 ± 1.13 | +36.02 ± 2.12 |
| 8 visits regret | −0.25 ± 3.37 | +0.31 ± 2.20 | −66.75 ± 3.72 |
| 32 visits optimal | +0.21 ± 2.23 | +2.13 ± 2.54 | +45.96 ± 4.23 |
| 32 visits regret | −0.21 ± 3.67 | −2.98 ± 4.03 | −82.59 ± 7.03 |
| 128 visits optimal | −3.05 ± 3.42 | +0.48 ± 1.97 | +50.20 ± 4.01 |
| 128 visits regret | +4.46 ± 5.57 | −1.84 ± 3.86 | −91.04 ± 7.72 |

The longer Rust schedule beats the original JAX schedule on all 17 mean measures while taking less time on these records. With both on 26 passes JAX has lower recent loss (median 2.41634 versus 2.42255) and lower regret at depth one. Extending the comparison to the same stronger JAX schedule matters.

For each objective audit all 77,088 first-step derivatives and updated weights against the independent double-precision implementation with `--audit-gradient --packed --math fma-board --near-gates 12` and the JAX first update and gradient. Over both groups the maximum absolute derivative error for JAX was 2.85 × 10⁻⁷ or less. The largest relative L2 error was below 5.60 × 10⁻⁷. Maximum first-update weight errors were below 1.06 × 10⁻⁶ in Rust and 3.52 × 10⁻⁶ in JAX. This rules out a large first-step error on these inputs. It cannot locate the first divergent update later in training.

## Hold the Objective Fixed and Vary the Number of Passes

The development sweep on six records favored 40 passes. Freeze both recipes before generating 16 new training files. For both trainers use width 16, two residual blocks, child values, `--d4-cycle`, shuffle seed 1070451, and exactly the same optimizer and target arguments.

```sh
--peak-rate 0.0033 --warmup 24 --cosine 96 0.0012 --average 48 4 \
  --policy-decay 1.5 --target-temperature 0.40 \
  --root-value-weight 0.35 --root-value-epsilon 0.50
```

For `i` from 0 through 15 use 1,000 solved positions generated with seed `217439441 + 113161*i`, 256 held out, and initialization `7700 + i`. The Rust `fma-board` plan and JAX 0.12.2 at highest precision with combined forwards consume a separate common record for each pass count. Alternate which pass count and which trainer go first. On HW5 time seven warm fits after one cold fit. The median across records of each warm statistic follows.

| Passes, Rust / JAX | Rust Median / P95 in Milliseconds | JAX Median / P95 in Milliseconds | Both Pass |
|---|---:|---:|---:|
| 26 / 26 | 147.12 / 148.73 | 327.48 / 345.50 | 16 / 16 |
| 40 / 40 | 227.35 / 227.81 | 510.41 / 530.14 | 16 / 16 |
| 40 / 26 | 227.35 / 227.81 | 327.48 / 345.50 | 16 / 16 |

To reproduce the different budgets, supply the shorter training record positionally and the longer Rust record with `--longer-record`. Repeat the option in matching order for multiple pairs. The reference record sets the number of warm repetitions. The [timer](../../../crates/bench/compare/training/pair.py) checks the initial weights, labels, examples, ordering and actual board symmetries of the common steps before running either trainer. Omit the option for equal work.

```sh
python3 crates/bench/compare/training/pair.py --runner "$runner" --math fma-board \
    --require-no-slower --longer-record passes40.json passes26.json -- \
    --peak-rate 0.0033 --warmup 24 --cosine 96 0.0012 --average 48 4 \
    --policy-decay 1.5 --target-temperature 0.40 \
    --root-value-weight 0.35 --root-value-epsilon 0.50
```

The first loss differs by at most 7.27 × 10⁻⁷. Rust repeats produced identical weights. The median maximum difference between warm JAX weights rose from 0.270 to 0.444. Equal pass counts still give mixed quality. For example, after 26 passes the mean Rust value MSE on the test positions is higher by 0.00214 ± 0.00132. At 40 passes the gap is 0.00003 ± 0.00128.

For the decision tests concatenate pairs of fresh 1,024-position files generated with seeds `341336081 + 119993*j` for `j` from 0 through 3. Use pair `(i / 2) % 2` with integer division. Each fit gets one vote, with the JAX result averaged over all seven warm checkpoints. Differences below are Rust minus JAX with one standard error across fits. Both panels recur across fits, so these errors describe training variability conditional on these positions.

| Metric | 40 / 26 | Worse Fits | 40 / 40 |
|---|---:|---:|---:|
| Training policy KL | −0.05951 ± 0.00136 | 0 | −0.00014 ± 0.00078 |
| Training value MSE | −0.03926 ± 0.00356 | 0 | +0.00138 ± 0.00130 |
| Training optimal moves | +23.42 ± 1.42 | 0 | +0.09 ± 0.82 |
| Training regret | −38.91 ± 2.12 | 0 | +0.28 ± 1.44 |
| Test policy KL | −0.00843 ± 0.00076 | 0 | −0.00001 ± 0.00029 |
| Test value MSE | −0.02939 ± 0.00315 | 1 | +0.00003 ± 0.00128 |
| Test optimal moves | +11.91 ± 2.26 | 2 | −0.21 ± 1.45 |
| Test regret | −17.96 ± 4.21 | 3 | +1.36 ± 2.82 |
| Child value MSE | −0.02352 ± 0.00164 | 0 | +0.00056 ± 0.00058 |
| Depth one optimal moves | +33.57 ± 2.49 | 0 | +3.30 ± 2.92 |
| Depth one regret | −59.37 ± 4.88 | 0 | −6.56 ± 4.93 |
| 8 visits optimal moves | +32.35 ± 3.56 | 0 | +0.18 ± 2.01 |
| 8 visits regret | −54.52 ± 6.31 | 0 | −0.48 ± 3.92 |
| 32 visits optimal moves | +45.66 ± 3.57 | 0 | +1.59 ± 1.90 |
| 32 visits regret | −78.95 ± 5.82 | 0 | −2.01 ± 3.38 |
| 128 visits optimal moves | +42.85 ± 4.69 | 0 | −1.93 ± 1.89 |
| 128 visits regret | −75.03 ± 8.10 | 0 | +1.63 ± 3.04 |

At 40 Rust passes against 26 JAX passes the means improve on all 17 metrics. Six of the 272 individual differences are unfavorable. They occur at seeds 7700, 7707, 7710, and 7712. The largest losses are 0.00735 value MSE, 3.29 optimal moves and 8.71 total regret. All 16 fits improve at every tested search budget. The smaller changes at equal pass counts make the extra optimization steps the main explanation for the gain.

## Repeat on New Fits and Allow Eight More Passes

Use the two frozen recipes above on 16 new records. Generate training files with seeds `553120201 + 136403*i`, initialize with `7900 + i` and use the same shuffle seed. Generate four more evaluation files with seeds `591849329 + 146801*j`. Pair them as before. Add a third fit, chosen on six separate development records, with 48 Rust passes, `--average 64 4` and `--root-value-epsilon 0.45`. Rotate the order through all six permutations. The data, batches and views agree for the first 604 updates of both longer records (930 or 1,116 updates total). The 48-pass objective differs from the first update.

| Trainer | Median / P95 in Milliseconds | Both at Most JAX |
|---|---:|---:|
| JAX, 26 passes | 344.92 / 355.17 | --- |
| Rust, 40 passes | 225.46 / 226.89 | 16 / 16 |
| Rust, 48 passes | 270.84 / 271.87 | 9 / 16 |

Keep the individual timings. In seven cases the JAX median was 238.76 to 242.46 ms and in the other nine it was 342.54 to 376.45 ms. **Every** loss for the 48-pass fit came from the faster group. The 40-pass fit passed even there. First-loss differences against 26 passes were at most 5.23 × 10⁻⁷ for 40 passes and 0.04241 for the changed objective.

Replaying records 7900, 7903 and 7912 with a single compiled trainer showed both timing ranges **on the same input**. For 7900 the median changed from 238.64 to 365.85 ms. For 7903 it changed from 242.79 to 359.73 ms. The JIT cache contained one entry throughout. Reusing the initial optimizer state reduced preparation to 0.10 to 0.13 ms and still produced medians of 353.87 and 243.29 ms on 7900. Neither changing examples, compiling another trainer nor rebuilding the optimizer is necessary for this variation. The source of the two ranges is unresolved. Compare against the faster range when choosing a pass count.

Each row gives the paired change against JAX with one standard error. Counts and regret sums cover 2,048 decisions per fit. Both schedules improved all 17 means. All 16 fits improved on the two depth-one measures and at each search budget.

| Metric | 40 Passes | 48 Passes |
|---|---:|---:|
| Test policy KL | −0.00696 ± 0.00085 | −0.00799 ± 0.00085 |
| Test value MSE | −0.04006 ± 0.00274 | −0.07445 ± 0.00281 |
| Child value MSE | −0.02855 ± 0.00155 | −0.03834 ± 0.00181 |
| Direct optimal moves | +6.95 ± 3.20 | +6.20 ± 2.87 |
| Direct regret | −8.78 ± 5.77 | −9.34 ± 5.72 |
| Depth one regret | −55.79 ± 5.07 | −77.92 ± 6.73 |
| 8 visits regret | −43.30 ± 3.84 | −62.80 ± 4.03 |
| 32 visits regret | −68.58 ± 6.88 | −87.71 ± 5.96 |
| 128 visits regret | −76.52 ± 7.57 | −91.14 ± 9.32 |

The individual losses are concentrated in choosing a move directly from the policy. The 40-pass recipe loses four fits on optimal moves and six on regret. The 48-pass recipe loses five and eight respectively. Neither passes a strict per-fit check across the whole matrix. For a fixed latency budget on this device the 40-pass schedule has stronger evidence.

## Repeat the Fixed Objective with Warm Checkpoints

Revisit the first eight of the 16 records above on a fresh HW5. Use 26 JAX passes and 40 Rust passes with the same objective, initialization, batches, learning schedule and `fma-board` setting as in the [fixed objective comparison](#hold-the-objective-fixed-and-vary-the-number-of-passes). Use nine warm fits, run Rust first on the first four records and reverse the order on the other four. Grade each group on the corresponding further file of 1,024 positions. Within a group the four fits share those positions. Include all warm JAX exports for each comparison.

Across records, Rust took 205.08 / 205.85 ms at the median / P95 and JAX took 220.80 / 224.44 ms. The corresponding median rates were 4,535 and 2,736 updates per second. Both statistics favored Rust on all eight records. With nine samples P95 is the slowest warm fit. The largest absolute first-loss gap was 5.15 × 10⁻⁷ or less. Within each record the maximum repeated weight difference was zero in Rust. The median of that statistic across JAX records was 0.3335.

| Grading | Direct Regret Difference | 128-Visit Regret Difference | Worse Means / Individual Losses |
|---|---:|---:|---:|
| Original weights | +0.00023 ± 0.00262 | −0.04860 ± 0.00645 | 1 / 8 |
| Same policy locality on both | −0.00747 ± 0.00441 | −0.03997 ± 0.00833 | 2 / 16 |

The differences are Rust minus JAX, ± one paired standard error across eight records. There are 19 metrics per record. The locality setting is `--quality-locality 1 2.25 0.93`. Test policy cross entropy and KL both increase by 0.00109 ± 0.00106 with locality. Each is worse on six records. The identical changes follow from the fixed target entropy. At 128 visits all eight fits improve under both grading rules. The repeated inputs and two shared grading files limit the evidence for new tasks.

## Reproduce

Build from the repository root with the [CUDA prerequisites](../training.md#control-gpu-rounding). Set `cases` to the solved positions file.

```sh
cargo build --release --locked --manifest-path crates/burn/Cargo.toml \
  --no-default-features --features cuda-fast,resident --example othello
runner=crates/burn/target/release/examples/othello
for source in children roots; do
    seed=6120
    if [ "$source" = roots ]; then seed=6125; fi
    "$runner" --benchmark-packed "$cases" 256 16 2 3 "$source" 51 fma-board \
      --init-seed "$seed" --shuffle-seed 90731 >"$source.json"
    "$runner" --refit-training "$source.json" --require-exact >"$source.net.json"
done
```

Only the [comparison](../../../crates/bench/compare/training/pair.py) needs Python and JAX. It checks both timings independently for every record.

```sh
python3 crates/bench/compare/training/pair.py --runner "$runner" --math fma-board \
  --require-no-slower children.json roots.json
python3 crates/bench/compare/training/pair.py --runner "$runner" --math fma-board \
  --require-no-slower --jax-first children.json roots.json
```
