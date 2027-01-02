# Lt v1 on an NVIDIA A16

**Lt reduced sampled GPU residency from 102 to 96 MiB in all 36 pairs against the original build.** In a separate comparison, JAX still used 10 MiB less GPU memory. Lt was faster in all 24 pairs against JAX at both the median and P95. All three implementations chose the same greedy actions on this replay. The [Lt v2 panels](portability.md) test other workloads.

Each arm started in a fresh process with affinity to two logical CPUs. The two arms ran sequentially. Both received the same initial weights and ordered transitions. A fit runs 35 Double DQN updates of 17 rows at hidden width 31 and returns the losses to the host. Prediction uses the original model and resident inputs and returns the dense output. Timing excludes model export and policy scoring. Each operation had three initial calls and at least 500 ms of further warmup before 51 fits or 301 predictions.

Times pool the warm calls. Throughput uses 595 transitions per fit, or 11, 13 and 37 states per prediction, divided by the pooled median. The last column takes the median of the [within-pair ratios](../../../../../crates/bench/measurements/index.md#burn-a16-workspace) separately for the two metrics. A ratio below 1 favors Lt. The [timing table](../../../../../crates/bench/measurements/samples.md) (`timing.csv`) retains slower-pair counts and the reported Holm adjustments and simultaneous sign intervals.

## Original Build

Values show **Lt / original**. Each task used 12 pairs with alternating launch order. All recorded SM clock endpoints were 1755 MHz.

| Task | Operation | Median (`µs`) | P95 (`µs`) | Transitions or States per Second | Median and P95 Ratios |
|---|---|---:|---:|---:|---:|
| Lake | Fit | 1317.74 / 1368.05 | 1329.00 / 1378.77 | 451,530 / 434,926 | 0.9639, 0.9630 |
| Inventory | Fit | 1423.34 / 1469.73 | 1433.57 / 1481.10 | 418,032 / 404,835 | 0.9684, 0.9675 |
| Cliff | Fit | 1471.94 / 1472.33 | 1483.39 / 1480.98 | 404,228 / 404,120 | 0.9996, 1.0020 |
| Lake | Predict | 37.98 / 34.35 | 56.45 / 55.23 | 289,653 / 320,247 | 1.0147, 1.0177 |
| Inventory | Predict | 32.60 / 32.62 | 40.05 / 40.88 | 398,797 / 398,510 | 0.9984, 0.9799 |
| Cliff | Predict | 47.09 / 48.28 | 55.49 / 61.18 | 785,654 / 766,291 | 0.9825, 0.9506 |

The simultaneous 95% intervals for both fit metrics were entirely below 1 on Lake and Inventory. Both Cliff intervals included 1, as did all six inference intervals. Lake prediction shows why pooling can mislead. The pooled medians differ by 10.6%, while the median paired change is +1.47%, with a simultaneous interval from −4.11% to +13.85%. These data leave inference equivalence unresolved.

## JAX

Values show **Lt / JAX 0.12.2**. Each task used eight new pairs with balanced launch order. JAX compiles an explicit fit with compact live successor rows and integer-power Adam corrections. Lt captures the whole fit as a CUDA graph. Each implementation specializes on the same replay and target refresh points. All observed clock endpoints were again 1755 MHz.

| Task | Operation | Median (`µs`) | P95 (`µs`) | Transitions or States per Second | Median and P95 Ratios |
|---|---|---:|---:|---:|---:|
| Lake | Fit | 1316.75 / 2074.89 | 1326.27 / 2625.87 | 451,870 / 286,762 | 0.6306, 0.5752 |
| Inventory | Fit | 1422.93 / 1983.59 | 1432.25 / 2464.05 | 418,152 / 299,962 | 0.7176, 0.6985 |
| Cliff | Fit | 1471.21 / 1975.09 | 1481.05 / 2384.31 | 404,428 / 301,252 | 0.7544, 0.6751 |
| Lake | Predict | 46.00 / 308.05 | 59.48 / 383.75 | 239,130 / 35,708 | 0.1436, 0.1423 |
| Inventory | Predict | 32.58 / 265.16 | 49.60 / 341.63 | 398,999 / 49,027 | 0.1223, 0.1392 |
| Cliff | Predict | 47.53 / 290.10 | 57.31 / 413.42 | 778,431 / 127,544 | 0.1352, 0.1420 |

Eight pairs support individual sign intervals. They give no finite simultaneous 95% sign interval over 12 comparisons. Clock samples miss changes inside each request. Host dispatch and synchronization are included. The largest runnable wait share during inference was 8.55% for Lt and 13.48% for JAX with this affinity.

## Startup, Memory, and Quality

Ready time is the median of setup plus the first fit within each process. It excludes process launch and replay generation. Host memory is the largest worker RSS high-water mark. GPU memory is the largest process sample after both operations. The [diagnostic snapshots](README.md) use different counters. The [quality export](../../../../../crates/bench/measurements/samples.md) (`quality.csv`) includes mean return, starting-state return and Q RMSE for the initial and trained model on each side.

| Task | Lt / Peer | Ready (`ms`) | Host RSS MiB | GPU MiB |
|---|---|---:|---:|---:|
| Lake | Original | 674.1 / 698.1 | 428.5 / 445.4 | 96 / 102 |
| Inventory | Original | 586.9 / 606.5 | 427.4 / 444.4 | 96 / 102 |
| Cliff | Original | 659.0 / 663.9 | 428.6 / 429.2 | 96 / 102 |
| Lake | JAX | 685.6 / 10995.2 | 428.5 / 1230.9 | 96 / 86 |
| Inventory | JAX | 589.1 / 11794.5 | 427.2 / 1206.6 | 96 / 86 |
| Cliff | JAX | 670.2 / 10063.2 | 428.5 / 1177.3 | 96 / 86 |

Both Rust builds' live and reserved allocator counts after the final inference block matched their separate `repeated` snapshots in every baseline pair. This links the measured savings to the graph workspace. The 10 MiB gap against JAX needs separate investigation.

| Task | Mean Return, Initial to Trained | Start Return, Initial to Trained | Lt Q RMSE, Initial to Trained |
|---|---:|---:|---:|
| Lake | 0.11880 → 0.11578 | 0.00760 → 0.00000 | 0.38063 → 0.13902 |
| Inventory | −1.64343 → −6.11693 | −0.08551 → −5.43498 | 10.47331 → 10.36359 |
| Cliff | −71.63258 → −85.87657 | −19.99996 → −19.99996 | 30.65291 → 30.25135 |

The shared mean return fell on every task even as Q RMSE decreased. The repeated processes cover a single replay seed, 41. Maximum absolute differences from the original build were 5.96e-8 in legal Q values, 1.19e-7 in losses and 5.96e-8 in both online and target weights. Against JAX they were 2.38e-7, 9.54e-7 and 8.94e-8 respectively.

## Scope of the Comparison

See the [run manifest](../../../../../crates/bench/measurements/samples.md) (`runs.csv`) for `lt-base` and `lt-jax`. Each report has its own 12-test Holm family for one-sided latency regressions. The simultaneous intervals use a two-sided Bonferroni correction within each report. The [reproduction guide](../../../../../crates/bench/compare/cubecl/workspace/README.md) describes the controls and raw files needed to verify the exported measurements.
