# Local Repair of Verified Returns

**Use scalar repair in the existing CUDA tile scan.** It changes which rows the device repeats after a failed prediction. The recurrence, precision, upload layout, dispatch thresholds, and public interface stay the same. The change applies to eligible long trajectories on an explicitly chosen CUDA backend. It does not change the planner or its search targets.

## Why It Works

Each tile takes a continuation from its right and produces all its rows and a head. Prediction guesses the heads. Verification computes all tiles in parallel and marks a failed boundary in the output. Predictions remain available for comparison.

A [single worker per lane](../../../../../device/src/returns/kernels.rs) walks from the terminal continuation toward the beginning. It recomputes every marked tile and every tile whose input changed. Once the corrected head matches its old prediction, the next tile can keep its rows unless it has its own marker. Workers can skip different intervals. In compensated mode both words must agree bit for bit. The host still reads the entire output and checks every row. There is no new buffer, launch, host round trip, or tuning parameter.

The [induction and finite model](oracle/README.md) cover 18,720 schedules. A marker alone can miss a chain of wrong inputs. A cut can also hide a wrong interior behind a correct head. The [device tests](../../../../../device/src/cuda/returns/tests/tiles.rs) include a transient overflow of this kind, a real overflow, and an untouched row beyond a correction. The cache becomes reusable only after a successful download.

## Measurements

Two separate [comparisons](protocol.md) used synthetic traces on [HW4](../../../../measurements/hardware.md). Each had two panels, eight shape families, six signals, two precision modes, and four extra signed-zero checks. One case has 12 paired rounds per mode with balanced order. Smaller local / whole-lane times are better. All measurements include the blocking readback. In **resident** mode the input and workspace are on the device, but the plan needs rebuilding. **Upload** also includes creating a fresh batch from prepared input. **Warm** reuses a verified plan.

The primary cases have a long shared gap, a gap in a different position per lane, or sparse rewards and predictions. The [final implementation](compact/protocol.md) gave these results.

| Precision | Resident Wins | Panel Medians | Resident Geometric Mean and 95% Interval | Upload Median | Warm Geometric Mean, All Signals |
|---|---:|---:|---:|---:|---:|
| Ordinary | 48/48 | 0.419, 0.454 | 0.460 [0.376, 0.565] | 0.558 | 1.003 |
| Compensated | 48/48 | 0.644, 0.620 | 0.625 [0.549, 0.707] | 0.649 | 0.999 |

The [decision table](../../../../measurements/samples.md) (`compact/tables/decision.tsv`) gives equal weight to each shape family after taking the median ratio per case. Under independent sign symmetry, all 256 sign assignments give an adjusted one-sided probability of 0.0078125 against either one or 0.85 in each precision. The [intervals](../../../../measurements/samples.md) (`compact/tables/contrasts.tsv`) invert the same test. The [independent reader](audit/recompute.py) compares products of rational ratios. The eight families share a machine and a workload design. The intervals describe sensitivity to this design.

The [work model](../../../../measurements/samples.md) (`compact/tables/work.tsv`) counts 2,587,328 ordinary rows to replay instead of 6,584,394 and 2,623,360 compensated rows instead of 5,926,298. Of the changed compensated heads, 814 differed only in the low word. These counts come from boundary observations. They do not measure executed instructions. Every timed row matched the serial GPU bits. The largest absolute CPU gap was zero. Only the GPU comparison checks the signs of zeros.

The [timing driver](driver/measure.rs) compared all consumed high and low words directly on the first call. After filling the cache with NaN, it checked the outputs of a fresh pass and a warm pass. Its upload timer checked the output of the temporary batch but read plan metadata from the retained batch. A [separate untimed check](check/measure.rs) inspected the actual upload, poisoned rebuild, and reuse in both schedules. Each pass matched the serial output bits and the original cache words. The initial variant covered 26,610,978 rows and 162,542 consumed words per pass. The scalar variant including stress covered 27,659,938 rows and 178,542 words. These checks add no timing observations.

## Limits and Costs

- **Startup.** The [first variant](../../../../measurements/samples.md) (`tables/decision.tsv`) staged up to eight loads during ordinary repair. Its [ordinary five-plane first call](../../../../measurements/samples.md) (`tables/startup.tsv`) took 6.77 s against 4.76 s over two pairs. Retain it as a measured alternative. The scalar loop uses the original load schedule. With a new key, the [additional eight five-plane pairs](../../../../measurements/samples.md) (`compact/tables/first.tsv`) had a median startup ratio of 0.992 and a range of 0.978 to 1.038. The edge ratio was 1.008. These first calls include compilation. The [first](../../../../measurements/samples.md) (`tables/device.tsv`) and [second](../../../../measurements/samples.md) (`compact/tables/device.tsv`) runs had different clock speeds. Only compare paired times within a trial.
- **Controls.** The [ordinary dense median](../../../../measurements/samples.md) (`compact/tables/timing.tsv`) was 1.000. One dense case needing repair lowered the geometric mean to 0.907. The slowest resident ratio was 1.030 on a flat input. The largest warm ratio was 1.053. No case crossed the 1.25 repeat threshold. Cached calls already skip repair. Expect little benefit when guesses usually agree.
- **Stress.** The [additional deterministic checks](stress/protocol.md) kept all original thresholds separate. All [12 cases](../../../../measurements/samples.md) (`stress/matrix.tsv`) agreed. When every eligible head needed correction the resident ratios were 0.929 to 0.948. Staggered chains gave 0.336 to 0.476. None of the 36 ratios crossed 1.10.
- **Placement.** In the [per-case controls](../../../../measurements/samples.md) (`compact/tables/cases.tsv`), prepared CPU medians beat resident local repair on 47 of 48 ordinary and 34 of 48 compensated primary inputs. Local repair beat the serial CUDA scan on 39 and 34 respectively. These controls have three observations per case. The primary comparison is against the previous automatic CUDA schedule. It does not justify moving a host workload to the device.
- **Hardware.** The final main run sampled 86% median GPU use and at most 186 MiB for the device including other buffers. Sampling every 250 ms can miss peaks. The [planned HW6 replication](accelerator/protocol.md) stopped at the provider spending limit before execution. There is no second hardware result here.

See [reproduction and offline review](reproduce.md) for commands. The two original decisions, keys, and clock histories remain separate.
