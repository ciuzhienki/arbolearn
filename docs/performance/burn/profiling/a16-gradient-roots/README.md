# Recording DQN Roots in CUDA Graphs on the A16

**Packed replay reduced the typical training median by about 23% across three Double DQN tasks.** It cost another 14 MiB of GPU residency and increased time to the first completed fit. The [reproduction guide](../../../../../crates/bench/compare/cubecl/gradient-roots/README.md) compares two experimental builds with the ordinary Rust gradient worker on an NVIDIA A16, driver 580.178.04. Each [candidate](../../../../../crates/bench/measurements/samples.md) (`programs.csv`) ran in a separate comparison with the same worker. These comparisons use the Rust worker as the reference. The [JAX comparison](jax/README.md) matches synchronization and varies the number of updates in each compiled group. Dense and packed were never directly paired.

A [single-graph follow-up](single/) recovered 14 MiB of GPU reservation for a known schedule. Only about 4 MiB came from live allocations. All three Double DQN medians stayed inside the 5% limit against the two-graph worker. Tail latency remains uncertain.

## Double DQN Training

One fit performs 35 updates in one group, with batch 17, hidden width 31, sync interval 8, and seed 41. The workers use two logical CPUs, the same resident inputs, and the same graph inference path. Each task and layout has ten isolated process pairs. After three warmup calls and at least 500 ms of conditioning, each process contributes 51 training and 101 inference calls. The [pooled timings](../../../../../crates/bench/measurements/samples.md) (`timing.csv`) and throughput run from baseline to candidate. Ratios are the medians of candidate / baseline within [process pairs](../../../../../crates/bench/measurements/index.md#burn-a16-gradient-roots). Lower ratios favor the candidate.

| Layout | Task | Median Milliseconds | P95 Milliseconds | Rows per Second | Median Ratio | P95 Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dense | Lake | 9.392 → 8.367 | 9.933 → 9.125 | 63,353 → 71,111 | 0.887 | 0.900 |
| Dense | Cliff | 9.524 → 7.354 | 9.999 → 7.798 | 62,477 → 80,903 | 0.770 | 0.771 |
| Dense | Inventory | 9.717 → 7.401 | 10.859 → 9.056 | 61,236 → 80,398 | 0.760 | 0.765 |
| Packed | Lake | 9.415 → 7.267 | 9.763 → 7.569 | 63,197 → 81,879 | 0.769 | 0.775 |
| Packed | Cliff | 9.652 → 7.432 | 10.678 → 9.430 | 61,642 → 80,057 | 0.772 | 0.780 |
| Packed | Inventory | 9.771 → 7.485 | 10.309 → 8.841 | 60,892 → 79,494 | 0.765 | 0.768 |

All 60 main pairs favored the candidate on the training median. The [5% slowdown screen](../../../../../crates/bench/measurements/samples.md) (`evidence.csv`) uses 95% simultaneous sign intervals within each timing report, pooled ratios, and sensitivity to removing one pair. The main reports each cover 12 comparisons. Every main training median cleared the screen. Packed Cliff training P95 remained unresolved with a ratio interval of 0.643 to 1.093. The other five training P95 checks cleared. All six main inference P95 checks remained unresolved.

For packed Lake, Cliff, and Inventory, the median paired cost of setup plus the first fit grew by 26.7, 16.2, and 46.6 ms. Dividing those penalties by the median time saved per later fit suggests roughly 13, 8, and 21 more fits to recover the cost. Both layouts increased sampled GPU residency from 96 to 110 MiB. The largest main increase in process RSS was 17.0 MiB for dense Inventory.

## Synchronization and Larger Batches

Two Lake checks changed only the target copy interval. Each used eight fresh pairs per layout. The larger DQN checks used ten pairs, seed 9109, batch 128, hidden width 127, 32 updates in groups of eight, and sync 7. Entries give paired median and P95 ratios, in that order.

| Check | Dense | Packed |
| --- | ---: | ---: |
| Double DQN, Lake, sync 1 | 1.032 / 1.035 | 0.894 / 0.896 |
| Double DQN, Lake, sync 36 | 0.885 / 0.887 | 0.789 / 0.785 |
| DQN, Cliff | 0.990 / 1.019 | 0.881 / 0.870 |
| DQN, Inventory | 0.879 / 0.880 | 0.889 / 0.878 |

With a target copy after every update, dense training medians rose in seven of eight pairs, though the slowdown stayed within the 5% screen. Packed medians fell in all eight. With no target copies, both layouts cleared the screen. The upper bound for the packed median was 1.009, so a speedup remains uncertain there.

Both Cliff DQN comparisons remained unresolved. Dense pooled P95 grew by 8.8%. The packed median and P95 intervals extended to 1.202 and 1.210. Inventory cleared both packed metrics and only the dense median. Across all 14 timing cases, every inference P95 remained unresolved. The original Holm tests flagged no slowdown.

## What the Graph Captures

Each update starts with compact successor rows. The ordinary worker computes the Bellman labels before refreshing its supervised gradient graph. Both candidates can record the ordered argmax root, detached target value, and supervised loss together. They use the existing networks, readout, gradient checks, and Burn optimizer. Each step refreshes online and target weights independently. Immediately after copying the updated online weights to the target within a group, ordinary Double DQN reuses the target scores for selection. The recorded graph always evaluates both roles.

The dense candidate gathers compact features and legal ranks back to batch size before replay. The packed candidate instead refreshes just the live rows at the start of two private buffers and supplies a seventh input with the row map. A full batch uses identity indices. Each recorded root update still takes two refresh launches and evaluates the complete batch. Unused rows keep their initialized or previous contents.

The following properties keep unused rows out of the target.

- [`Mlp`](../../../../../crates/burn/src/_network.rs) projects each row twice with an intervening ReLU. Even the [explicit product](../../../../../crates/burn/src/_network/dense.rs) sums along the feature axis. [`ResidualNet`](../../../../../crates/burn/src/_residual.rs) preserves the batch axis through image reshaping, spatial convolutions, skip connections, and both output heads. ReLU and tanh act on individual values. The final concatenation joins columns.
- The [batch constructor](../../../../../crates/burn/src/dqn/_batch.rs) assigns every live edge an index into the live prefix. The [CUDA root](../../../../../crates/burn/src/_cube/root.rs) returns the reward for zero discount before reading a prediction. The [portable root](../../../../../crates/burn/src/dqn/_root.rs) checks legal values per row, then [gathers the mapped rows](../../../../../crates/burn/src/_backup.rs) and masks closed edges. The kernel checks the full buffer extent. Only the constructor guarantees the tighter live bound.
- Both successor evaluations run detached. The supervised gradient sees only the restored scalar labels. Floating-point rounding can still change with matrix shape.

These are the only two current implementations of the private [`Snapshot` trait](../../../../../crates/burn/src/_capture.rs). The trait promises a private copy. Future models need an explicit guarantee of row independence before using either layout. Batch statistics or attention across examples would break the argument. The A16 timings cover the MLP only.

Both candidates retain the supervised graph. An ineligible example leaves only that route. A later group with an unsupported rule, a host prior, or a fully closed batch takes the supervised route as a unit. Recording or execution failures propagate. Retrying a partially applied transaction on another graph could duplicate optimizer updates.

## Accounting for Extra Work

The [Lake traces](../../../../../crates/bench/measurements/samples.md) (`traces.csv`) each cover three fits after 24 warmups. Initial weights, samples, features, and legal order have the same digest throughout. Each Q fit has 35 mixed batches with 461 live successors among 595 rows. Returns has no live successors. Every captured root removes one host root launch and adds one refresh. The net savings come from moving matrix products into the graph. Dense replay spends two extra launches per mixed update gathering rows. Packed replay removes those gathers.

| Method | Sync | Ordinary Launches | Dense Launches | Packed Launches | Extra Products | Extra Rows from Padding | Extra Selector Rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Double DQN | 36 | 1,156 | 946 | 736 | 0 | 804 | 0 |
| Double DQN | 8 | 1,132 | 946 | 736 | 24 | 804 | 141 |
| Double DQN | 1 | 952 | 946 | 736 | 204 | 804 | 1,335 |
| DQN | 8 | 946 | 946 | 736 | 0 | 402 | 0 |
| Returns | 8 | 631 | 631 | 631 | 0 | 0 | 0 |

Both candidates do the extra work in the last three columns. Recomputing the selector after a copy costs two matrix products. Neither worker assumes equality at group entry. At sync 8, that adds 4 passes per fit, 24 products across three fits, and 141 live rows. Padding adds 134 rows per fit for each of the two networks. At sync 1, dense replay saves only six launches. DQN has one successor network and saves none with dense replay.

With 16 features and four actions, the dense successor inputs require 47,600 logical write bytes per fit plus the same number for temporary gathers. Packed replay writes 461 × 20 floats or ranks and 595 indices, totaling 39,260 bytes. Full batches pay for an extra identity column. These counts exclude reads, padding, and cache behavior.

At sync 8, dense replay cut host launches by 186 while GPU busy time grew from 5.114 to 6.164 ms. Packed replay cut launches by 396 while busy time grew from 5.111 to 5.913 ms. GPU idle time fell from 30.441 to 24.196 ms and from 31.650 to 21.450 ms, respectively. Node tracing can change launch costs. On the packed trace, gaps between consecutive kernels outside the graph fell from 22.351 to 7.676 ms. Gaps from a graph kernel to an outside kernel grew from 6.522 to 10.169 ms. These gaps can include copies or other GPU work. Use the independent timing runs for latency.

Each trace had 105 graph launches, 420 individual Adam kernels, one context synchronization, and six event synchronizations. Every fit downloaded 35 scalar losses and uploaded no data. No warm driver allocation or module API calls appeared. This leaves internal allocator and compiler activity unmeasured.

## Memory and Correctness

For the sync 8 [memory runs](../../../../../crates/bench/measurements/index.md#burn-a16-gradient-roots), live CubeCL storage at readiness increased by 4,211,200 bytes for dense and 4,212,224 for packed. Reserved storage rose from 22 to 36 MiB, then from 30 to 44 MiB after repeated replays. Dropping the session brought live storage to 187,904 bytes in every run. Cleanup released all measured device pool storage. Device free memory remained 12 MiB below the initial context reading on each side. These snapshots exclude host staging and can miss transient peaks.

The dense CUDA tests passed five root cases and one session test. The packed build passed seven root and refresh cases plus all 11 control example tests. They cover tie order, target clocks, rollback, and changing prefix lengths. The dispatch suite passed 13 tests. The [single-row checks](../../../../../crates/bench/measurements/samples.md) (`semantic.csv`) compare DQN, Double DQN, and returns against eager Burn on all three tasks, with seed 9113, width 33, 12 updates, groups of three, and sync 4.

All 18 single-row comparisons matched exactly. The 132 timed pairs showed maximum absolute differences of 1.19 × 10⁻⁷ in Q values, 1.49 × 10⁻⁸ in losses, and 5.96 × 10⁻⁸ in model weights. Greedy actions agreed, and all clock comparisons met the 5% limit. Each setup uses one seed, so these checks leave long-run stability and policy quality on unseen seeds open.

[Continuing from a live Adam state](../a16-live-groups/README.md) tests a different boundary. A private Burn patch lets the recorded group import trained parameters and moments, then return control to the ordinary optimizer.
