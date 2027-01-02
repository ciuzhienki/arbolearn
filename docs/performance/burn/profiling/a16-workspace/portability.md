# Portability on the A16

**The 6 MiB GPU saving carries over, with a training cost on two tasks.** Fixed-graph Double DQN at batch 128 and width 127 took about 4% longer on Lake and Inventory. All ten pairs were slower on both median and P95 for each task. Each of the four one-sided tests had Holm-adjusted p = 0.01171875. Simultaneous 95% intervals for the median ratios were 1.0379 to 1.0411 on Lake and 1.0349 to 1.0404 on Inventory. On Cliff the median ratio went the other way at 0.9815 with interval 0.9806 to 0.9835.

Lt v2 keeps v1's scratch-free selection rule. It expresses the request as a typed configuration and adds tests of four physical transpose combinations on unequal dimensions. The A16 passed 13 BLAS and workspace tests and then both explicit device checks, including a recorded product that disallows `GEMMEx` fallback. These checks cover the test operands. They do not identify the chosen kernel for every product in a timed fit.

## Against the Original Build

Each cell shows the median within-process-pair ratio for **median / P95 latency**, with Lt v2 as numerator. Ratios below one favor Lt v2. Each report has ten fresh process pairs per task, with three warm calls, 500 ms of further warmup, 51 timed fits, and 301 timed predictions per process. SM clock samples at all endpoints were 1755 MHz. The host column gives the largest RSS high-water marks in MiB for **Lt v2 / original**.

| Panel | Task | Fit Ratios | Prediction Ratios | Host MiB |
|---|---|---:|---:|---:|
| Small | Lake | 1.0064 / 0.9877 | 0.9968 / 0.9638 | 428.0 / 428.0 |
| Small | Inventory | 0.9967 / 0.9990 | 1.0144 / 1.0840 | 444.5 / 428.2 |
| Small | Cliff | 1.0050 / 1.0243 | 0.9972 / 0.9916 | 450.6 / 433.9 |
| Irregular | Lake | 1.0397 / 1.0403 | 0.9990 / 1.0130 | 446.4 / 431.0 |
| Irregular | Inventory | 1.0390 / 1.0388 | 1.0000 / 0.9578 | 445.9 / 430.8 |
| Irregular | Cliff | 0.9815 / 0.9732 | 0.9942 / 1.0019 | 441.2 / 427.2 |

* **Small** uses one DQN update, batch 1, hidden width 33, target period 7, and seed 9107. GPU samples were 90 / 96 MiB in every pair. Observed Q outputs, losses and both sets of weights matched exactly across builds. The one update left mean returns unchanged. No timing regression passed the Holm threshold. Inventory prediction P95 had a ratio of 1.0840 and adjusted p = 0.65625. There is considerable uncertainty around that tail.
* **Irregular** uses 32 Double DQN updates, batch 128, hidden width 127, target period 7, and seed 9109. GPU samples were 98 / 104 MiB in every pair. Maximum absolute differences were 7.15e-7 for legal Q values, 1.79e-7 for losses, 8.94e-8 for online weights and 5.96e-8 for target weights. Greedy actions agreed and mean returns rose on all three tasks. Host RSS maxima rose by 14 to 16 MiB on the Lt build.

Five of these 60 pairs had a host RSS increase above 1 MiB. All five were the first pair of their task and panel, with Lt v2 launched first. The median paired differences in peak RSS for the irregular tasks were −0.54 MiB on Lake, −0.48 MiB on Inventory, and −0.62 MiB on Cliff. The startup pattern is visible in [pairs.csv](../../../../../crates/bench/measurements/index.md#burn-a16-workspace). The samples cannot identify the owner of that first-process memory.

## Against JAX

The same fixed workloads ran again with JAX 0.12.2 as peer. Each compiled JAX fit used compact live successor rows, fixed refresh points and integer-power Adam corrections. The new processes had the same worker order and measurement settings as their corresponding baseline panels. All 60 pairs favored Lt v2 on both fit and prediction at the median and P95. Every simultaneous interval ended below one. Lake's irregular fit was the closest, with upper bound 0.9973 for the median ratio.

| Panel | Task | Fit Ratios | Prediction Ratios | Host MiB, Lt v2 / JAX |
|---|---|---:|---:|---:|
| Small | Lake | 0.1160 / 0.1140 | 0.1572 / 0.1528 | 428.0 / 874.4 |
| Small | Inventory | 0.1060 / 0.1075 | 0.1260 / 0.1399 | 428.1 / 878.9 |
| Small | Cliff | 0.1073 / 0.1071 | 0.1220 / 0.1277 | 433.9 / 876.2 |
| Irregular | Lake | 0.9109 / 0.8310 | 0.1393 / 0.1373 | 430.7 / 1195.3 |
| Irregular | Inventory | 0.9103 / 0.8271 | 0.1189 / 0.1282 | 430.4 / 1107.1 |
| Irregular | Cliff | 0.8857 / 0.8469 | 0.1162 / 0.1201 | 426.5 / 1139.4 |

Process GPU samples were **90 / 80 MiB** in all small pairs and **98 / 86 MiB** in all irregular pairs, in Lt v2 / JAX order. Greedy actions agreed in every pair. Maximum absolute differences across both panels were 1.19e-6 in legal Q values, 3.81e-6 in losses and 8.94e-8 in both sets of weights. These measurements include host dispatch, synchronization, and return of the requested outputs. They cannot isolate device kernel time.

## Rolling Training

With seed 9111, each fit carries model, target, and optimizer state through five groups of seven Double DQN updates. Both sides read losses back to the host after the final group. Batch size is 17, hidden width is 31, and the target refreshes every eight updates, crossing group boundaries. JAX uses a compiled scan over each group with resident per-update controls, integer-power Adam corrections, and padded rows. Each peer ran in its own ten-pair comparison with the same replay hashes. Every recorded clock endpoint was 1755 MHz.

| Peer | Task | Fit Ratios | Prediction Ratios | GPU MiB, Lt v2 / Peer |
|---|---|---:|---:|---:|
| Original | Lake | 0.9726 / 0.9725 | 0.9906 / 0.9646 | 90 / 96 |
| Original | Inventory | 0.9755 / 0.9752 | 0.9874 / 1.0009 | 90 / 96 |
| Original | Cliff | 0.9998 / 0.9988 | 0.9824 / 0.9671 | 90 / 96 |
| JAX | Lake | 0.8241 / 0.8060 | 0.1253 / 0.1315 | 90 / 80 |
| JAX | Inventory | 0.7944 / 0.7832 | 0.1250 / 0.1268 | 90 / 80 |
| JAX | Cliff | 0.8415 / 0.8241 | 0.1247 / 0.1274 | 90 / 80 |

Against the original build, simultaneous intervals favored Lt v2 on both fit metrics for Lake and Inventory. Both Cliff fit intervals and all six prediction intervals included one. All 30 pairs against JAX favored Lt v2 on both metrics for both operations. JAX retained a 10 MiB GPU advantage.

Greedy actions agreed across peers. Lake and Cliff improved their mean return after training. Inventory fell from −5.12819 to −6.11693 on all implementations. Across both rolling comparisons the largest absolute differences were 2.38e-7 in legal Q values, 1.91e-6 in losses, and 2.68e-7 in online and target weights.

## Interpretation

The single-row and large memory snapshots in [Lt v1](README.md) use different fits. Width, replay, horizon, and sometimes method change across panels. There is no matched v1 versus v2 timing experiment here. A different branch in the Lt heuristic is one possible explanation for shape-dependent results. Confirming the mechanism would require per-product plan and kernel traces on identical inputs. Keep the baseline as the default while the trade-off remains.

See [all commands](../../../../../crates/bench/measurements/samples.md) (`runs.csv`), [latency and throughput](../../../../../crates/bench/measurements/samples.md) (`timing.csv`), [individual pairs](../../../../../crates/bench/measurements/index.md#burn-a16-workspace), and [quality and memory](../../../../../crates/bench/measurements/samples.md) (`quality.csv`). The gate controls 12 timing tests within each report. Ten independent process pairs still share one replay seed per workload. Each result describes the given replay and machine.
