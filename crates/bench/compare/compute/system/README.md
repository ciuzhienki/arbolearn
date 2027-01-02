# Reusing CPU Work Across Decisions

On three small problems with repeated observations, the 24 median speed ratios for reusing projections ranged from 1.37 to 1.95. For collecting transitions with search, two independent workers achieved median ratios of 1.96 on Intel and 1.95 on Arm against serial execution, excluding calibration. These are wall times with different worker counts. Both alternatives remain experimental.

## Repeated Observations

The [CPU cursor](../../training/quality/refresh/decisions/system/README.md) reuses a plan and Adam state. Our [alternative](cache.rs) indexes repeated input rows by their bits. The index holds at most one batch of distinct features. If another row would exceed the limit, the study falls back to the cursor. Each fit computes its online projections once per distinct feature on every update. It compares all target weight bits before reusing a target prediction. It restores the original row and action order before applying gradients. Fits share the index but keep separate predictions, weights, and optimizer state.

The [protocol](protocol.md) pairs the paths on CliffWalking, FrozenLake, and inventory. A group contains a Huber fit alone or followed by a ranking fit with a different initialization. Both paths compute seven readouts, including five [averages](../history/average.rs) over nine snapshots. This design cannot rank learning objectives.

The tables give the median paired speed ratio with simultaneous limits in brackets. Ratios above one favor the candidate. The cache combines repeated feature evaluation within an update with reuse of target projections across updates. We measured the two changes together. Indexing increased preparation time in all 24 comparisons. Two fits always had larger median ratios, but they also ran second and added a different objective.

| Task | Updates | Intel One Fit | Intel Two Fits | Arm One Fit | Arm Two Fits |
| --- | ---: | ---: | ---: | ---: | ---: |
| CliffWalking | 384 | 1.54 [1.49, 1.58] | 1.82 [1.80, 1.84] | 1.67 [1.66, 1.67] | 1.95 [1.95, 1.96] |
| CliffWalking | 768 | 1.56 [1.52, 1.57] | 1.83 [1.79, 1.85] | 1.60 [1.59, 1.60] | 1.89 [1.88, 1.95] |
| FrozenLake | 384 | 1.39 [1.33, 1.43] | 1.56 [1.53, 1.59] | 1.42 [1.40, 1.44] | 1.61 [1.60, 1.62] |
| FrozenLake | 768 | 1.37 [1.34, 1.39] | 1.57 [1.55, 1.58] | 1.42 [1.41, 1.44] | 1.61 [1.60, 1.63] |
| Inventory | 384 | 1.51 [1.44, 1.56] | 1.76 [1.72, 1.77] | 1.55 [1.54, 1.57] | 1.80 [1.79, 1.82] |
| Inventory | 768 | 1.49 [1.44, 1.54] | 1.75 [1.72, 1.75] | 1.54 [1.54, 1.56] | 1.79 [1.77, 1.81] |

The [cost table](../../../measurements/samples.md) (`costs.tsv`) gives each column's median separately. Dividing median times can differ from the median of paired ratios. Fit times include replay conversion, plan preparation and destruction, target copies, computing the averages, export, and final serialization to memory. Charging for data and weight generation in `with_common_ratio` left median ratios from 1.33 to 1.94. These descriptive estimates still exclude input checks and feature preparation in `identity_s`, final scoring, and recovery tests. Both fits share the input rows counted under `transitions`. Projection counts cover both fits together.

The extra payload covers the feature array, row indices and offsets, projections for one active fit, and a copy of the target bits. Temporary construction storage, spare capacity, and the original buffers are outside that figure. Checkpoint sizes apply to one active fit. Median cache payloads ranged from 260,040 to 1,872,656 bytes. The [counting model](review.py) estimates 89.6% to 91.7% fewer hidden rows from the schedule, sampled successors, and observed refreshes. The distinct input [tests](tests.rs) check correctness at and beyond the limit. We have no timing evidence there.

## Recovery and Agreement

We [saved](checkpoint.rs) weights, Adam moments and clock, target weights, and five independent inference histories. Each checkpoint binds the schedule, input features, ordered action menus, and initialization. Only the cache path restarts. It begins with empty scratch buffers even at a simultaneous target copy and averaging step. The five cuts include a point before the first snapshot and a point after the late average starts.

Each host ran 384 task, budget, objective, and seed combinations, with 221,184 updates, 1,920 memory restarts, and 120 additional process restarts. Both budgets share the first 384 training steps. Snapshot schedules differ. The 32 seeds are the statistical units. Both hosts agreed on all loss digests, checkpoint digests, 54,656 final choices, and 46,848 choices at the shared boundary. The late average had no samples at that boundary. Fresh processes read checkpoints and reran one segment at a time. See the [separate recovery tests](../../../../burn/tests/resume/parallel.rs) for publishing generations with concurrent workers.

The [profiler](profile.rs) compares serialized state and loss bytes, including signed zeros. Exported models have an additional numerical comparison. The archive retains one agreed result per fit. Shared replay, gradient, and optimizer code can contain errors that these comparisons miss.

## Two Independent Lanes

The [serial control](collect.rs) runs two FrozenLake lanes on one thread. The candidate assigns whole blocks with inference to workers and returns rows in lane order. Other controls use `collect_batch` and `RunnerPool` with decisions on the caller. The primary timer counts worker creation, one block, and joining. A second block uses the same workers. Both `transitions` and `visit_cap` refer to one block across both lanes. Search uses an empirical model calibrated once on 32,768 separate transitions. A fallback in any phase would disqualify search timings on both hosts. None occurred.

| Policy | Reference | Intel | Arm |
| --- | --- | ---: | ---: |
| Uniform | Serial | 1.70 [1.49, 1.77] | 1.63 [1.58, 1.74] |
| Uniform | `collect_batch` | 2.17 [1.91, 2.35] | 2.80 [2.15, 2.98] |
| Uniform | `RunnerPool` | 71.64 [64.65, 80.98] | 104.21 [98.84, 106.74] |
| Search | Serial | 1.96 [1.91, 2.06] | 1.95 [1.64, 1.96] |
| Search | `collect_batch` | 1.99 [1.87, 2.08] | 1.95 [1.63, 1.97] |
| Search | `RunnerPool` | 2.57 [2.47, 2.70] | 2.66 [2.26, 2.72] |

All paths produced identical streams and final runner states on both hosts, with 589,824 blind transitions per path. Ratios differed by order on Arm. Against serial search the median was 1.66 with the reference first and 1.96 with the candidate first. Against `collect_batch` the corresponding search ratios were 1.67 and 1.97. Uniform collection against that control gave 2.37 and 2.95. The cause is unknown.

[Additional timings](../../../measurements/samples.md) (`timing.tsv`) charge calibration once to each alternative. The [collector](collect.rs) samples the 32,768 transitions without running search. Calibration took a median 4.87 milliseconds on Intel and 7.46 on Arm. One serial block with search took 24.35 and 29.59 milliseconds before calibration. The [reader](timing.py) computes `(serial + calibration) / (parallel + calibration)` within each pair before taking the median over 32 pairs. Against serial search, one block of 1,024 transitions gave median ratios of 1.69 on Intel and 1.64 on Arm. Both blocks together gave 1.80 and 1.78. These descriptive comparisons have no simultaneous intervals or speed claims.

For uniform decisions on Arm, median times were 89.49 ms for the pool, 1.42 ms for serial execution, and 0.86 ms for the candidate. The paths differ in synchronization frequency, inference placement, and worker lifetime. We cannot separate those effects. The results apply to independent lanes with a fixed policy. Shared state, online updates, and batched neural inference need separate tests.

## Interpreting the Timings

Read the [paired results](../../../measurements/samples.md) (`summary.tsv`) as reference time divided by candidate time. The [seed commitment](seeds.sha256) was local with no outside custodian. Both blind panels of 16 [seeds](../../../measurements/samples.md) (`seeds.txt`) finished on each host without a failed or repeated attempt. The seventh and 26th ordered ratios give a two-sided family error bound of 1.93% under the 5% limit for 36 comparisons. A speed claim requires exact agreement on both CPUs, a lower bound above 1.05, and both panel medians above 1.05. The first two fit paths alternate. The cursor repeat always runs third. On Intel the median cursor time divided by the repeat time ranged from 0.970 to 0.998 for single fits. The repeat ran slightly slower. This comparison mixes position effects with timing noise.

The [CPU attachment](../../../measurements/index.md#compute-system) preserves the workload, seed, and both times for each slowdown in `losses.tsv`. All 36 comparisons met the threshold. The cache lost one of 768 timing pairs. The 768-step inventory fit on seed 616711201 took 42.39 ms against 40.77 ms on x86-64. Block collection lost four of 384 comparisons, also on x86-64. The worst case was uniform collection on seed 363298595 at 1.27 ms against 1.13 ms.

Both hosts used Rust 1.101.0 and Cargo 1.101.0 with the locked release profile and `cpu-fast,mlp-plan`. We found no build overrides in the active Cargo settings. We cross-compiled for AArch64 using cargo-zigbuild 0.24.0 and Zig 0.17.1. The x86-64 processor was [HW4](../../../measurements/hardware.md). The AArch64 processor was [HW1](../../../measurements/hardware.md). Each run used a single training thread and two logical CPUs on separate cores. The x86-64 development and validation runs shared the host with other work. We paused competing local experiments during blind measurements. We measured load only at panel boundaries. The intervals assume independent noise within one host. Correlated load can invalidate them. One host per architecture cannot isolate processor effects.

See [panel checks](../../../measurements/samples.md) (`checks.tsv`) for load, settings, and times including warmup and verification. Follow the [replay guide](reproduce.md) for testing, archive review, and fresh runs.
