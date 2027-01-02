# Paired Supervised Fits in Burn

In each of three runs on [HW5](../../../../../../crates/bench/measurements/hardware.md), [CUDA graph replay](../../../../../../crates/burn/bench/graph/student.rs) had a lower median and P95 than eager execution in all 48 pairs. **Nine pairs in run 47 and none in run 48 met the 5% clock criterion for separate blocks.** In [run 53](#run-53), alternating the two learners after each fit gave 40 qualifying shared windows. Response times varied even at a steady sampled frequency. These measurements cannot establish speedup at equal clocks or compare Burn with JAX.

## What Each Fit Includes

The [test](../../../../../../crates/burn/bench/graph/student/timing.rs) prepares 12 supervised batches on the GPU. The [synthetic inputs](../../../../../../crates/burn/bench/graph/planning.rs) exercise a policy with three actions and two value outputs. Cases with separate inputs give the root value loss a weight of 0.375 and the separate value loss a weight of 0.625. Each timed fit resets parameters and Adam moments, applies 12 updates at a learning rate of 0.002, reads all 12 losses together, and waits for device completion. The eager learner submits a complete fit in both phases. The recorded learner replays four groups of three updates in the first phase and one group of 12 in the second. This fixed phase order limits comparisons between group sizes.

Shared setup, graph capture, and first calls have separate timings. The test checks every loss after timing each call, including warmup calls. It checks each learner's final weights after 64 measured fits. The reference is the first eager fit. Rust requires each absolute difference to be less than `0.00002 * (1 + abs(reference))`. The CSV retains the two maxima per learner and pair. Both were zero across all 288 records.

The four cases share one test process per run. For each case and group size, six pairs alternate which learner runs first. The recorded path starts the first pair at group size three. The eager path starts the first pair at group size 12. Each path runs first three times. The pairs share resident inputs and the same initial parameters. They do not represent independent process launches.

## Run 47

The x86-64 host had 12,975 MiB of host memory, HW5, and driver 580.82.07. Rayon used two threads. This run did not record the CPU allowance. The warmup lasted at least 350 ms before each block. The sampler requested a reading every 6 ms. Of the 96 blocks, 53 had adequate coverage and 43 had a gap above 12 ms. Both sides had adequate coverage in 16 pairs.

Divide the recorded block statistic by the eager statistic in the same pair. Take the median of these ratios for each row. P95 uses the 61st shortest of the 64 fit times. Both ratio columns below include **all six pairs**. The last two columns count pairs. See the [pair details](../../../../../../crates/bench/measurements/index.md#burn-continuous-student) and [separate summaries](../../../../../../crates/bench/measurements/samples.md) (`summary47.csv`) for the effects of filtering.

| Model | Rows | Width | Value Inputs | Group Size | Median Ratio | P95 Ratio | Covered | Within 5% |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 32 | 64 | Shared | 3 | 0.115 | 0.131 | 0 | 0 |
| MLP | 32 | 64 | Shared | 12 | 0.111 | 0.135 | 3 | 3 |
| MLP | 17 | 31 | Separate | 3 | 0.104 | 0.120 | 3 | 1 |
| MLP | 17 | 31 | Separate | 12 | 0.117 | 0.104 | 2 | 2 |
| Residual | 17 | 4 | Separate | 3 | 0.127 | 0.121 | 0 | 0 |
| Residual | 17 | 4 | Separate | 12 | 0.138 | 0.075 | 1 | 0 |
| MLP | 1 | 7 | Shared | 3 | 0.117 | 0.164 | 3 | 1 |
| MLP | 1 | 7 | Shared | 12 | 0.095 | 0.134 | 4 | 2 |

Eight of the nine pairs within 5% ran the recorded path first. Filtering changed the balance of the two orders and removed both residual cases. The full and filtered results describe this session. Neither establishes a general speedup.

## Run 48

The second run used the same session. Before this run, `nproc` reported one CPU and `/sys/fs/cgroup/cpu.max` read `max 100000`. Rayon still used two threads. The warmup target rose to 2,200 ms and the requested sampling interval to 15 ms. The gap limit therefore rose to 30 ms. Of 96 blocks, 92 had adequate coverage and four exceeded that limit. Both settings changed, so the runs do not isolate the effect of warmup.

The ratios again include all six pairs per row. The [run record](../../../../../../crates/bench/measurements/samples.md) (`run48.csv`), [blocks](../../../../../../crates/bench/measurements/index.md#burn-continuous-student), [pairs](../../../../../../crates/bench/measurements/index.md#burn-continuous-student), and [summaries](../../../../../../crates/bench/measurements/samples.md) (`summary48.csv`) use the same format as run 47.

| Model | Rows | Width | Value Inputs | Group Size | Median Ratio | P95 Ratio | Covered | Within 5% |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 32 | 64 | Shared | 3 | 0.078 | 0.110 | 6 | 0 |
| MLP | 32 | 64 | Shared | 12 | 0.115 | 0.074 | 5 | 0 |
| MLP | 17 | 31 | Separate | 3 | 0.113 | 0.094 | 5 | 0 |
| MLP | 17 | 31 | Separate | 12 | 0.127 | 0.135 | 5 | 0 |
| Residual | 17 | 4 | Separate | 3 | 0.142 | 0.076 | 6 | 0 |
| Residual | 17 | 4 | Separate | 12 | 0.156 | 0.098 | 6 | 0 |
| MLP | 1 | 7 | Shared | 3 | 0.124 | 0.192 | 6 | 0 |
| MLP | 1 | 7 | Shared | 12 | 0.066 | 0.080 | 5 | 0 |

Of the 44 covered pairs, 34 had a spread of at most 5% within each block. **The smallest spread across both blocks was 45.1%.** Including the readings on either side of each block, all readings were 1,590 MHz in 45 of 47 covered recorded blocks and 585 MHz in 33 of 45 covered eager blocks. The combined spread reached 63.2% in 38 pairs.

## Run 53

This run used the same HW5 session, CPU allowance, and sampler settings as run 48. The test alternated full fits during a **shared warmup of at least 2,200 ms**. It then timed 64 repetitions of the same two fits in the same order. Each fit waited for completion. The next window reversed the order within each group size.

The [96 records](../../../../../../crates/bench/measurements/index.md#burn-continuous-student) describe **48 distinct windows**. All had frequency readings, but six had a sampling gap over 30 ms. Those gaps ranged from 30.7 to 171.9 ms. Two more windows exceeded the 5% spread limit. Of the 40 qualifying windows, 32 had only 585 MHz readings and eight had frequencies between 900 and 960 MHz. The readings describe the shared window. They cannot identify the clock during an individual fit.

The [summary](../../../../../../crates/bench/measurements/samples.md) (`summary53.csv`) gives each window equal weight. Median Ratio and P95 Ratio include all six windows per row. Recorded First and Eager First give the median ratio for the three windows in each order. The final columns count windows. Value inputs match runs 47 and 48.

| Model | Rows | Width | Group Size | Median Ratio | P95 Ratio | Recorded First | Eager First | Covered | Within 5% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 32 | 64 | 3 | 0.198 | 0.191 | 0.199 | 0.197 | 6 | 6 |
| MLP | 32 | 64 | 12 | 0.210 | 0.204 | 0.047 | 0.213 | 5 | 5 |
| MLP | 17 | 31 | 3 | 0.211 | 0.197 | 0.211 | 0.203 | 4 | 4 |
| MLP | 17 | 31 | 12 | 0.232 | 0.197 | 0.233 | 0.045 | 6 | 6 |
| Residual | 17 | 4 | 3 | 0.243 | 0.227 | 0.243 | 0.243 | 5 | 4 |
| Residual | 17 | 4 | 12 | 0.258 | 0.240 | 0.255 | 0.259 | 5 | 4 |
| MLP | 1 | 7 | 3 | 0.148 | 0.191 | 0.061 | 0.149 | 6 | 6 |
| MLP | 1 | 7 | 12 | 0.170 | 0.173 | 0.169 | 0.171 | 5 | 5 |

For the 17-row MLP at group size 12, all samples read 585 MHz. The eager median ranged from 14.14 to 85.34 ms. The two slowest windows both started with eager execution. With only three windows per order, the data cannot distinguish a repeatable order effect from changes over time.

### Response Times Within a Window

The [pair details](../../../../../../crates/bench/measurements/index.md#burn-continuous-student) include two checks on drift. First, divide each recorded duration by the adjacent eager duration at the same index. The median of those 64 ratios is `adjacent_median_ratio`. It can differ from the ratio of the two medians. Second, each `late_over_early` column divides the median of the last 32 observations by the median of the first 32. The three columns use eager durations, recorded durations, and adjacent ratios.

In nine windows, both learners' median durations changed by more than 10% between halves. Four of those windows met the clock criterion. Each started with eager execution and had only 585 MHz readings. Across all 48 windows, the ratio between halves ranged from 0.138 to 6.638 for eager fits and 0.768 to 1.351 for recorded fits. The 10% threshold describes the data. It excludes no observations.

The `outside_fit_ns` column subtracts the sum of both duration vectors from `window_ns`. This time includes the loss comparisons. It ranged from 63 to 125 microseconds per window with a median of 75 microseconds. Each rate in the CSV divides work by that learner's own timed durations. **Alternating fits measure a mixed workload.** These rates cannot establish sustained throughput for either learner running alone.

## Clock Coverage by Order

Each row includes all eight cases. The last two columns count covered pairs. The first applies the 5% limit to each block separately. The second applies it to both blocks together or to the single shared window. Run 53 has no separate clock measurements for individual learners.

| Run | First Path | Pairs | Covered | Separate Checks | Combined Check |
| --- | --- | ---: | ---: | ---: | ---: |
| 47 | Recorded | 24 | 11 | 9 | 8 |
| 47 | Eager | 24 | 5 | 2 | 1 |
| 48 | Recorded | 24 | 21 | 14 | 0 |
| 48 | Eager | 24 | 23 | 20 | 0 |
| 53 | Recorded | 24 | 20 | N/A | 19 |
| 53 | Eager | 24 | 22 | N/A | 21 |

## Audit the Results

Run these checks from the repository root with Python 3.11 or later. They use the standard library and the existing [clock sampler and fit statistics](../../../../../../crates/bench/compare/cubecl/gradient_clocks.py). They run offline without a GPU.

```bash
dir=docs/performance/burn/updates/continuous/student
python3 -BS "$dir/archive.py"
python3 -BS "$dir/test_archive.py"
```

* The [run record](../../../../../../crates/bench/measurements/samples.md) (`run47.csv`) stores the sampling interval, warmup target, features, and SHA-256 digests. In this first run the warmup target comes from the test protocol. Later test builds write it to each block.
* The [blocks](../../../../../../crates/bench/measurements/index.md#burn-continuous-student) preserve execution order. Each line includes setup and first call times, warmup count, window bounds, error maxima, clock evidence, and all 64 durations in nanoseconds in `times_ns`. The clock frequency unit is MHz.
* The [run 53 record](../../../../../../crates/bench/measurements/samples.md) (`run53.csv`) and all three related tables mark `interleaved=True`. To reconstruct a pair, read the first duration from each line in `order` sequence, then the second duration from each, and continue through 64. The two lines share the same window bounds, warmup count, and clock evidence. Each earlier run used separate windows and stored consecutive durations per line.
* A covered block requires a consistent time base, readings bracketing both ends, at least two complete interior readings, no missing frequencies, and no gap above twice the sampling interval. The sampler measures a gap from the start of one read to the end of the next. Coverage describes sampling cadence. It cannot rule out changes between reads.
* The [pairs](../../../../../../crates/bench/measurements/index.md#burn-continuous-student) give the execution order and clock spreads. Spread is the difference between the highest and lowest frequencies divided by the highest. Include the two bracket readings and the interior extremes of each block. The combined spread can exceed 5% even when each block looks stable. A blank `pair_spread` indicates incomplete coverage. Individual spreads stay blank for shared windows.
* The [summaries](../../../../../../crates/bench/measurements/samples.md) (`summary47.csv`) retain all pairs under `all`, pairs with both blocks covered under `covered`, and covered pairs with combined spread at most 0.05 under `within_5pct`. The spread across pairs uses every block in that selection and requires complete coverage. Empty selections have zero pairs and blank metrics. Rates divide work by the sum of the 64 durations in each block before taking the median across blocks.

The [audit](archive.py) checks the block digest, cases, order, setup, durations, and coverage evidence. It rebuilds the original fit summary from the CSV and checks its digest. It then regenerates the pair and summary tables for comparison. The archive omits the full stream of clock samples. To check the sampling windows against the original reads, set `src47`, `src48`, and `src53` to the directories containing the original JSON files.

```bash
python3 -BS "$dir/archive.py" 47 --warmup-ms 350 \
    --source "$src47/student-fits47.json" "$src47/student-summary47.json"
python3 -BS "$dir/archive.py" 48 \
    --source "$src48/student-fits48.json" "$src48/student-summary48.json"
python3 -BS "$dir/archive.py" 53 \
    --source "$src53/student-fits53.json" "$src53/student-summary53.json"
```

## Repeat the Experiment

Use the [CUDA setup](../rolling.md#replay-the-profiles) and a populated Cargo cache. The commands below use run 48's separate blocks. For run 53, replace the `unset` line with `export ARBOLEARN_BURN_FIT_INTERLEAVE=1`. For run 47, keep the separate blocks, change `WARMUP` to 350 ms in a disposable checkout, and set the sampling interval to 6 ms. Keep the outputs of each run separate.

```bash
out=$(mktemp -d)
unset ARBOLEARN_BURN_FIT_INTERLEAVE
export ARBOLEARN_TEST_CUDA=1 CARGO_BUILD_JOBS=1 RAYON_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
features=profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt,mlp-plan,profile-rolling
python3 -BS crates/bench/compare/cubecl/gradient_clocks.py --interval-ms 15 \
    --json "$out/fits.json" --fit-summary "$out/summary.json" -- \
    cargo test --manifest-path crates/burn/Cargo.toml --release --locked --offline \
    --no-default-features --features "$features" --lib -- \
    --test-threads=1 --ignored --nocapture measure_grouped_supervised_fits
dir=docs/performance/burn/updates/continuous/student
python3 -BS "$dir/archive.py" 1 --directory "$out" --write \
    --source "$out/fits.json" "$out/summary.json"
python3 -BS "$dir/archive.py" 1 --directory "$out"
```
