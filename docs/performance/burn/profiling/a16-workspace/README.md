# A16 Q Training Workspace

**Keep the existing `GEMMEx` fallback and default selection.** Zero-scratch `cuBLASLt` products consistently saved GPU memory here. The [second experiment](portability.md) found a reproducible training slowdown near 4% on Lake and Inventory with hidden width 127. The first experiment still used 10 MiB more GPU memory than JAX. Both candidates remain available as [independent patches](../../../../../crates/bench/compare/cubecl/workspace/README.md) for follow-up.

Across the [eight timing reports](../../../../../crates/bench/measurements/samples.md) (`runs.csv`), the two candidates saved 6 MiB in each of 126 fresh process pairs against the original build. Against JAX, they took less time at the median and P95 for both training and inference in all 114 pairs. JAX used 10 to 12 MiB less GPU memory in those pairs. All 240 pairs agreed on greedy actions and initial and final returns. These counts summarize observed pairs across distinct workloads. The statistical tests stay separate for each report.

## Lt v1 and the Dedicated Allocation

In all seven recorded training cases, Lt v1 saved 4,194,816 live bytes and left 6 MiB more device memory free after repeated calls. Moving the same scratch allocation to a dedicated pool left device free memory unchanged. All three builds gave the same readings in eager mode. See the [paired Lt v1 measurements](paired.md) for timing, policy quality, and process memory.

Reserved and device columns show **baseline / dedicated / Lt**. The live column combines the identical baseline and dedicated counts. The [summary](../../../../../crates/bench/measurements/samples.md) (`summary.csv`) gives exact bytes and the full spec for every fresh process. Values come from the synchronized `repeated` snapshot after four fits and four predictions. Each fit restarts from the original weights. The last column gives the largest absolute difference from baseline for the Lt v1 online and target weights, checked in a separate fresh fit. Dedicated matched both baseline vectors exactly in all eight cases.

| Case | Live Bytes, Baseline and Dedicated / Lt | Reserved MiB | Device Delta MiB | Online / Target |
|---|---:|---:|---:|---:|
| Lake | 4,465,600 / 270,784 | 30 / 28.0005 / 24 | 48 / 48 / 42 | 5.96e-8 / 5.96e-8 |
| Inventory | 4,502,304 / 307,488 | 30 / 28.0005 / 24 | 48 / 48 / 42 | 2.98e-8 / 2.98e-8 |
| Cliff | 4,921,664 / 726,848 | 30 / 28.0005 / 24 | 48 / 48 / 42 | 0 / 0 |
| Resident inference | 4,461,504 / 266,688 | 22 / 20.0005 / 16 | 40 / 40 / 34 | 5.96e-8 / 5.96e-8 |
| Rolling training | 4,456,952 / 262,136 | 30 / 28.0005 / 24 | 42 / 42 / 36 | 2.98e-8 / 2.98e-8 |
| Single row | 4,272,832 / 78,016 | 30 / 28.0005 / 24 | 42 / 42 / 36 | 0 / 0 |
| Large batch | 5,387,680 / 1,192,864 | 30 / 30.0005 / 26 | 50 / 50 / 44 | 4.47e-8 / 4.47e-8 |
| Eager | 184,064 / 184,064 | 8 / 8 / 8 | 20 / 20 / 20 | 0 / 0 |

The first three cases use Double DQN with fixed training and inference graphs, 35 updates, batch 17, hidden width 31, seed 41, and target refresh every eight updates. The other five vary Lake. Resident inference keeps the fixed training graph. Rolling training replays groups of seven and reads all losses at the end. Single row uses 11 updates, batch 1, and width 33. Large batch uses batch and width 128. Eager uses ordinary Burn training and resident inference.

## Where the Memory Goes

* **Live** counts active CubeCL device slices, excluding padding reported separately. **Reserved** includes the pool pages that hold those slices and spare capacity. Both exclude auxiliary pools. **Device delta** subtracts current CUDA free bytes from free bytes at context setup in that process. The latter includes changes elsewhere on the device. These overlapping counters cannot be added. Snapshots miss transient peaks and differ from the per-process sample used in paired timing.
* In the [stage data](../../../../../crates/bench/measurements/index.md#burn-a16-workspace), all seven graph baselines first show a 4,194,816-byte adaptive allocation at `training`. It remains live after dropping inference and disappears at `drop_training`. The dedicated runs move exactly that allocation into the direct pool. The baseline requests 4 MiB plus 255 bytes for alignment. CubeCL accounts for 4 MiB plus 512 bytes and reserves a 6 MiB adaptive page. This measures allocated capacity. The `GEMMEx` call does not report the algorithm's minimum scratch requirement.
* In the large batch, both alternatives still reserve a 2 MiB adaptive page with a largest request of 120,832 bytes. The baseline uses one 6 MiB adaptive page in total. Lt therefore saves 4 MiB of reserved capacity here. With both graphs alive, explicit cleanup at `retained` puts device deltas at 40 / 42 / 36 MiB. A dedicated allocation can cost more on this boundary.
* Lake with graph inference uses one extra 8 MiB sliced page after the first training request compared with resident inference. The request includes exporting and scoring the trained model outside the fit timer. A cleanup with both graphs alive releases this extra page. It is independent of the workspace. After final cleanup, CubeCL reports zero reserved bytes in every run. Device deltas remain 12 or 18 MiB across cases, equal across builds within each case. The snapshots cannot identify the owners of that remainder.

## Conditions for Using Lt

The baseline already tries Lt for biased projections. The candidate extends it to plain products during graph warmup and capture, including transposed gradients. Keep pedantic f32, check actual layouts and alignment, and accept only a successful plan with `workspaceSize == 0`. A preflight miss still needs the full `GEMMEx` fallback. A launch error must propagate without a retry. A single fallback can retain scratch for the whole recording. Other operators such as cuDNN can independently need the shared workspace.

These 24 snapshots cover one device and one seed per spec. The memory command synchronizes between stages. Only the separate paired experiments measure latency.

## Evidence

The [run manifest](../../../../../crates/bench/measurements/samples.md) (`runs.csv`) lists each timing panel, executable version, hardware, control command, and raw report digest. The memory [summary](../../../../../crates/bench/measurements/samples.md) (`summary.csv`) associates the raw snapshot digests with the corresponding executable hashes. The [reproduction guide](../../../../../crates/bench/compare/cubecl/workspace/README.md) describes the shared post-fit scoring boundary and gives commands for validating the source variants and rebuilding the tables.
