# One Gradient Graph per Resident Schedule

**Choosing one training graph up front saved 14 MiB of GPU reservation on the A16.** All three Double DQN training medians passed the 5% screen against the two-graph worker. The P95 intervals remain too wide to rule out a regression. The [candidate](../../../../../../crates/bench/compare/cubecl/gradient-roots/single/README.md) stays experimental. A mixed schedule may need supervised labels throughout, even when most groups support ordered replay.

## Which Memory Disappeared?

One fresh Lake worker per arm recorded [16 snapshots](../../../../../../crates/bench/measurements/index.md#burn-a16-gradient-roots). Values below are in MiB. The supervised worker (`off`) records one graph for labels. The packed worker (`dual`) also records an ordered root graph. The candidate (`single`) only records the ordered graph for this workload.

| Observation | Off | Dual | Single |
| --- | ---: | ---: | ---: |
| CubeCL reserved at ready | 22 | 36 | 22 |
| CubeCL reserved after first and repeated fits | 30 | 44 | 30 |
| Driver change from context after first fit | 42 | 56 | 42 |
| CubeCL reserved after session drop | 22 | 36 | 22 |
| CubeCL reserved after cleanup | 0 | 0 | 0 |
| Driver change from context after cleanup | 12 | 12 | 12 |

Only 4,205,056 live bytes disappeared at ready. The adaptive pool accounted for 4,194,816 of those bytes. Single used 7,168 more live bytes than off. The separate process GPU samples in [timed runs](../../../../../../crates/bench/measurements/samples.md) (`quality.csv`) reached 96, 110, and 96 MiB for off, dual, and single. Host memory did not consistently improve. The DQN peak RSS was 22.3 MiB higher than off on Cliff and 18.8 MiB higher on Inventory.

## Warm Training and Startup

Each row compares single with the indicated peer over ten [isolated process pairs](../../../../../../crates/bench/measurements/index.md#burn-a16-gradient-roots). A ratio below one favors single. The median and P95 columns give the median of the ten within-pair ratios. Ready measures setup plus the first training fit in the same process. The delta is the median paired difference in milliseconds. The last column counts pairs where single took longer to get ready.

| Method | Peer | Task | Median | P95 | Ready Delta | Slower Starts |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Double DQN | Dual | Lake | 1.0035 | 1.0096 | −10.12 | 4 |
| Double DQN | Dual | Cliff | 0.9935 | 0.9899 | −6.61 | 2 |
| Double DQN | Dual | Inventory | 0.9998 | 1.0038 | −9.85 | 2 |
| Double DQN | Off | Lake | 0.7722 | 0.7754 | +9.99 | 8 |
| Double DQN | Off | Cliff | 0.7621 | 0.7634 | −15.18 | 0 |
| Double DQN | Off | Inventory | 0.7693 | 0.7898 | +47.82 | 10 |
| DQN | Off | Cliff | 0.8966 | 1.0551 | −1.74 | 5 |
| DQN | Off | Inventory | 0.8862 | 0.8912 | +30.51 | 9 |

Against off, all six Double DQN training ratios and both Inventory DQN training ratios have simultaneous upper limits below one. At the median paired warm savings, Lake and Inventory Double DQN would need about 5 and 17 additional fits to offset startup. Inventory DQN would need about 35. These estimates assume repeated identical work. Fresh workers can share warmed driver caches.

The pooled Double DQN training medians against off imply 60,082 to 80,534 transitions per second for single and 46,444 to 62,340 for off. Compare arms within each report. The same single executable on Inventory took 7.60 ms per fit against dual and 9.90 ms against off. Absolute costs varied between runs.

The two earlier Lake pilot pairs against dual showed ready deltas of +41.14 and −2.33 ms and a median warm P95 ratio of 1.2919. They remain separate from the ten-pair analysis. In the larger Lake comparison, the ready delta changed sign with launch order, from −12.22 ms with single first to +5.46 ms with dual first.

Cliff DQN needs another independent run. Its P95 family interval spans 0.7059 to 1.6463. Pooling all calls gives 1.1838. Deleting one pair at a time gives 0.9836 to 1.3013. In pair four, single reached a 10.40 ms median and a 13.02 ms P95. Its threads accumulated 824 ms of CPU time and only 0.6 ms of runnable wait over 51 calls. The cause of the slowdown remains open. All pairs count.

## What the Graph Executed

The [single warm trace](../../../../../../crates/bench/measurements/samples.md) (`traces.csv`) covers three Lake fits after 24 warmups on an NVIDIA A16 with driver 580.178.04 and Nsight Systems 2026.5.2. Its 105 updates made 105 graph launches, 210 refresh calls, 105 root calls, 945 matrix products, and 420 Adam calls. Of 3,046 kernels, 2,415 ran in graphs. The launch API count was 736. These counts agree with the [earlier packed trace](../../../../../../crates/bench/measurements/samples.md) (`../traces.csv`) at sync interval 8. Only single was traced in this run.

The host downloaded 105 loss scalars, 420 bytes in total. There were seven synchronization calls and no host uploads, allocation calls, or module loads in the warm window. GPU busy time was 5.91 ms across a 27.47 ms span. Profiling and timing used separate processes.

## Scope and Checks

Double DQN used 35 updates in one group, batch 17, hidden width 31, sync interval 8, and seed 41. DQN used 32 updates in groups of eight, batch 128, width 127, sync interval 7, and seed 9109. Both used two logical CPUs, resident replay, graph inference, three warmups, and at least 500 ms of conditioning. Each worker timed 51 fits and 101 inference calls. All endpoint clock spreads were within 5%.

The [timing evidence](../../../../../../crates/bench/measurements/samples.md) (`evidence.csv`) includes inference, throughput, and sensitivity. Each comparison forms its own family of 12 or eight metrics. A 5% pass requires the upper simultaneous 95% sign interval, pooled ratio, and worst pooled ratio after deleting one pair to stay at or below 1.05. Inference P95 passed only for Double DQN on Cliff against dual. The two-pair pilot has no gate.

All nine [batch-one checks](../../../../../../crates/bench/measurements/samples.md) (`semantic.csv`) against eager Burn matched exactly for the reported fields. Across the 82 timed pairs there were no action disagreements. Maximum absolute differences were below 1.20e-7 for trained Q values, 1.50e-8 for loss, and 5.97e-8 for online and target parameters. Repeated losses matched. One fixed replay per task and configuration limits any conclusions about learning quality or transfer. The [input digests](../../../../../../crates/bench/measurements/samples.md) (`inputs.csv`) and [program digests](../../../../../../crates/bench/measurements/samples.md) (`programs.csv`) identify the capture. The [reproduction guide](../../../../../../crates/bench/compare/cubecl/gradient-roots/single/README.md) explains how to check the compact tables and regenerate them from complete reports.
