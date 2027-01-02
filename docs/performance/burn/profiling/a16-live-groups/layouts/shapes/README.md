# Three More Fresh Double DQN Fits on the A16

On Lake, Inventory, and Cliff, the Rust `prefix` worker took **16.9% to 51.1% less time** than JAX for the median warm fit on three additional shapes. All nine comparisons returned the same greedy actions and returns. Each used one seed. The [continuing Lake learner](../README.md#continuing-lake-training) still favored JAX, and longer Cliff training has shown [numerical instability](../../README.md#independent-processes-and-policy-quality).

## What Changed

The [earlier controls](../controls/README.md#jax-comparisons) compared the shared prefix against JAX on broad fits. For the other shapes, trials `single121`, `active99` and `irregular124` used the optimizer experiment with either the alias or joined layout. The nine replay digest prefixes match the corresponding earlier trials. This panel uses the published optimizer, a new Rust binary (`24bff727d23f`) and the same JAX worker (`77ac07cacbf2`). The [manifest](../../../../../../../crates/bench/measurements/samples.md) (`manifest.json`) retains full program digests, build flags, library versions, and the original report hashes. These measurements stand separately from the earlier trials and from the interrupted trial 151.

| Trial | Seed | Batch | Hidden | Groups × Updates | Target Interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| single-232 | 5563 | 1 | 47 | 1 × 17 | 3 |
| tiny-232 | 41 | 17 | 31 | 5 × 7 | 8 |
| irregular-232 | 3283 | 65 | 127 | 4 × 6 | 5 |

Both workers used resident replay, discount 0.95 and learning rate 0.004. Each timed fit started from the initial model with fresh Adam state. Groups within a fit shared the optimizer, online and target weights, and refresh clock. Rust replayed a rolling graph. JAX 0.12.2 used scan unroll four, resident controls, and integer powers for Adam. With one group JAX compiled initialization and the scan together. With several groups it carried state between scans. Both returned the losses at the end of the fit. Scoring and separate weight checks followed the timed work.

## Warm Latency

The time columns pool calls and show Rust / JAX in microseconds. The ratio columns take the median of 12 Rust / JAX process ratios for each statistic. P95 uses the nearest rank. Inference returned a dense head for the **initial** model on 11, 13, or 37 live states respectively. Its legal-action selection and policy scoring occurred outside the timer.

| Shape | Task | Fit P50 in Microseconds | Fit P95 in Microseconds | Fit P50 Ratio | Fit P95 Ratio | Inference P50 Ratio | Inference P95 Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | Lake | 474.7 / 573.1 | 505.8 / 628.6 | 0.8313 | 0.8001 | 0.1281 | 0.1304 |
| Single | Inventory | 476.3 / 600.3 | 501.2 / 657.9 | 0.7959 | 0.7935 | 0.1278 | 0.1265 |
| Single | Cliff | 481.4 / 713.4 | 502.5 / 810.7 | 0.6741 | 0.6545 | 0.1233 | 0.1291 |
| Tiny | Lake | 1564.4 / 3224.3 | 1635.2 / 3977.7 | 0.4893 | 0.4563 | 0.1257 | 0.1337 |
| Tiny | Inventory | 1594.0 / 2986.1 | 1644.4 / 3727.0 | 0.5145 | 0.4874 | 0.1611 | 0.1572 |
| Tiny | Cliff | 1568.1 / 3049.6 | 1585.2 / 3408.7 | 0.5140 | 0.4767 | 0.1275 | 0.1308 |
| Irregular | Lake | 1500.4 / 2211.0 | 1535.2 / 2462.1 | 0.6841 | 0.6290 | 0.1265 | 0.1326 |
| Irregular | Inventory | 1498.1 / 2189.9 | 1529.6 / 2421.7 | 0.6839 | 0.6386 | 0.1272 | 0.1322 |
| Irregular | Cliff | 1653.4 / 2108.0 | 1706.3 / 2777.1 | 0.7941 | 0.7262 | 0.1576 | 0.1580 |

### Process Order and Gates

Each trial ran on one NVIDIA A16 with driver 580.178.04 and two logical CPUs. [The controller](../../../../../../../crates/bench/compare/training/control.py) starts both workers anew for each pair with `--fresh-pairs`. With `--isolate-workers`, the first exits before its peer starts. Order seed 227232 gave six starts per side for each case. Each process trained first, then measured inference. Each operation had five initial warmup calls followed by at least 220 ms of extra training outside the timer, then one block of 51 fits or 401 predictions. Across 108 pairs this gives 5,508 timed fits and 43,308 timed predictions **per side**. Repeated calls in a process share a timing sample.

`--gate` enables trace and repeat checks and tests for slower Rust timings with a one-sided sign test and Holm correction. Each shape has its own family of 12 tests covering three tasks, two operations, and two statistics. All three reports were complete, with stable CUDA library mappings and no flagged slowdowns. Passing this gate alone would leave the size of a possible slowdown open. A separate [5% screen](../../../../../../../crates/bench/measurements/samples.md) (`evidence.csv`) requires a two-sided 95% Bonferroni family upper bound, a pooled ratio and every pooled ratio after removing one pair to be at most 1.05. **All 36 passed.** At 12 pairs per test the family bounds are the observed minimum and maximum. All 432 ratios were below one. The largest upper bound was 0.8995 on irregular Cliff fit P50. This correction applies within a shape.

All recorded clock endpoints were 1755 MHz. There was no configured rejection threshold for clock spread or scheduler contention. Endpoint samples cannot detect changes inside requests. Median runnable wait shares during training ranged from 0.018% to 0.056% for Rust and 6.4% to 19.1% for JAX. These counters cover all worker threads during the request, including work outside the fit timer. The host and scheduling conditions can affect the observed gap.

## Setup, Memory, and Numerical Checks

[Setup](../../../../../../../crates/bench/measurements/index.md#burn-a16-live-layouts) included preparing the Rust graph. JAX deferred compilation to first use. Across the nine cases the median setup cost ranged from 543 to 682 ms in Rust and 383 to 407 ms in JAX. The first fit, included in warmup, took 26.7 to 35.4 ms and 3.01 to 38.74 seconds respectively. Adding setup and first fit **within each worker** gave case medians of 0.569 to 0.714 seconds and 3.398 to 39.126 seconds. These sums exclude process startup and scoring. The first explicit inference request followed training and could already have compiled prediction code.

| Worker Time Across Cases in Seconds | Rust | JAX |
| --- | ---: | ---: |
| Setup | 67.770 | 43.221 |
| Initial warmup for both operations | 4.122 | 1836.211 |
| Extra training before both blocks | 47.800 | 48.472 |
| Timed fits | 6.636 | 10.944 |
| Timed inference | 1.475 | 10.986 |

[Peak host RSS](../../../../../../../crates/bench/measurements/samples.md) (`memory.csv`) includes initialization and compilation. The worker maxima per case spanned 436.8 to 459.5 MiB for Rust and 994.9 to 1117.1 MiB for JAX. GPU residency measured after both operations was 96 or 98 MiB for Rust. JAX used 584 MiB for tiny Inventory and 1096 MiB elsewhere. These device readings cannot establish peak allocation. Summed worker times cannot determine the bill.

The checker compared all returned legal Q values, every returned update loss, and separate online and target snapshots using absolute tolerance 5e−6 plus relative tolerance 5e−5. Each request returned numerical outputs only for its last call. The largest cross-worker gaps were below 7.16e−7 in fitted Q, 2.87e−6 in loss, 1.05e−7 in each weight snapshot and 1.20e−7 in initial Q. Repeated Rust outputs were identical. Repeated JAX fits differed by up to 4.77e−7 in Q and 1.91e−6 in loss. The largest [Q RMSE difference](../../../../../../../crates/bench/measurements/samples.md) (`checks.csv`) was 6.04e−8. All recorded action comparisons agreed and mean and starting-state return differences were zero. `--policy-gate` was off. Repeated processes provide no extra independent seeds.

## Audit

The [offline checker](../../../../../../../crates/bench/compare/cubecl/optimizer-state/live/layouts/shapes.py) recomputes the paired ratios, both sign intervals, Holm adjustment, memory comparisons, ready times, and deletion ranges. The five CSVs and manifest retain 109,328 bytes from 2,202,830 bytes of JSON. [Timings](../../../../../../../crates/bench/measurements/samples.md) (`timings.csv`) use the earlier export schema. [Processes](../../../../../../../crates/bench/measurements/index.md#burn-a16-live-layouts) stores per-worker quantiles, times, memory, and clocks. An `omit` quantile pools every block except that worker's. The `calls` columns count only the extra training calls. [Checks](../../../../../../../crates/bench/measurements/samples.md) (`checks.csv`) keeps unrounded pooled quantiles, the first retained pair's differences, snapshot gaps, repeat loss gaps, and quality measures. The chronological calls, retained prediction vectors and individual diagnostics require the original reports. [Reproduction instructions](../../../../../../../crates/bench/compare/cubecl/optimizer-state/live/layouts/README.md#additional-fresh-fit-shapes) cover both checks.
