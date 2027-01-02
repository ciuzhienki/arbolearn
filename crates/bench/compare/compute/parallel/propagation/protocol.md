# Local Repair of CUDA Returns

## Decision

Test one change to the [resident CUDA trace batch](../../../../../device/src/cuda/returns.rs). When an incoming value differs from the actual continuation, restore the affected output rows and cache words. Keep the existing verifier, prediction horizon, numerical precision, lane selection, discount policy, number of launches, and buffer sizes. A separate [exhaustive model](oracle/README.md) defines the work set. This is a schedule for existing return targets. It makes no prediction about the quality of a different search policy.

The [patch](../../../../measurements/propagation.patch) retains the markers in both precision modes. Each lane skips to its next required tile before the recurrence. Ordinary replay also stages up to eight loads, just like ordinary verification. Measure the combined implementation. Do not attribute the elapsed difference to skipping alone. No pilot input counts toward a result.

## Requests

Freeze the [collector](collect.py), [cases](jobs.py), [driver](driver/experiment.rs), candidate, original revision digest, and this protocol. Draw 32 random bytes and commit the key digest with the input digest before generating any validation cases. Use the revealed key for both panels before inspecting either result. The two panels vary the shape, layout, seed, initial order, and interleaving. They share the eight shape families and signal designs. No training or label selection occurs.

Each panel contains eight shapes by six signals by two precisions. Mix two-plane edges, three-plane state values, four-plane shared predictions, and five-plane distinct predictions. Per signal and precision each layout occurs twice in each panel. Each shape has 1 to 127 lanes and 2,051 to 32,769 steps. Keep all weights live except the final continuation. Use the standard split and prediction rules. Require the measured layout and cached plan to agree with the request. Use the regular host constructors except for the compact three-plane upload, which encodes the same bootstrap as the host shared prediction. All cases are synthetic.

- **Dense** uses continuous random rewards and predictions.
- **Flat** keeps them zero. The distinct layout deliberately sets the first Q to 0.5 so that it stays distinct.
- **Island** leaves an interval of one third of the steps empty in all lanes.
- **Shift** varies the location of this gap independently by lane.
- **Sparse** activates a row with probability 1/512 independently.
- **Tail** activates only the last step. As for Flat, keep the distinct layout.

Each panel adds two ordinary negative-zero stress cases with the smallest negative subnormal terminal reward and a one-quarter coefficient. These four cases are outside the factorial comparisons.

## Correctness and Cost

Reject any mismatch in any row or sign bit against the serial GPU result. Compare every used high and low cache word against the previous implementation, and every used high word against the serial rows. Repeat after poisoning every guess with NaN and on a cached call. Require a maximum absolute gap below `1e-10` against the corresponding CPU batch. The low word has no independent serial output. Check separately for a true overflow, a transient overflow hidden by a cut, and a mismatch visible only in the low word.

Use one release binary and a single CUDA device. For each case use two persistent batches with the same input. On both paths run an unmeasured initialization and one round before measuring 12 paired rounds. Rotate the three modes. Each arm runs first six times per mode. Time to a validated host column, including a blocking read. Compare the returned bits after stopping the clock.

- **Resident** clears the cached plan and retains input and workspace. Charge all three launches.
- **Upload** creates a fresh device batch from prepared host input, including copying, allocating, computing, and reading back. Exclude host trace preparation.
- **Warm** uses an already verified plan, including the ordinary boundary checks and readback.

Also time three serial GPU and prepared CPU runs per case. These descriptive controls run before the first three measured rounds, outside each pair. Report total work, pooled latency quantiles, approximate telemetry, and the cost of kernels and transfers together. Sample machine and device every 250 ms during the main run. The memory maximum includes the benchmark's other buffers. It can miss short peaks. Reconstruct row counts from predicted and corrected heads and the old marker pass. Report the union by tile position and the longest replay length per group of 32 lanes. These are schedule models. They exclude marker scans, memory latency, and instruction divergence.

Measure startup separately. Run two orders per precision on one edge and one full input. Each arm gets a new process, a new CUDA cache directory, and a new desktop cache directory. Record the first upload through download, the next cached call, and total process time including the serial check. Two observations per cell support only descriptive conclusions. Do not pool startup with repeated use.

## Analysis and Engineering Decision

The unit is a complete case. Divide local by previous nanoseconds in each pair and take the median of the twelve ratios. Analyze each precision separately. The primary set combines Island, Shift, and Sparse, even if a particular case had no mismatch. Check for a median resident ratio at most 0.85 on each panel and a pooled Upload median below one. Report each signal, order, worst case, and the geometric mean. A primary signal with a geometric mean above one requires diagnosis.

Average the primary log ratios within each of the eight shape families across panels and signals. Give all families equal weight. Under independent sign symmetry of centered family effects, enumerate all 256 sign choices to test a reduction relative to one. Apply Bonferroni across precisions. Require an adjusted one-sided probability at most 0.05. Also report the test relative to 0.85. A median of 0.85 by itself cannot establish a 15% population reduction. Invert the sign test for a two-sided 95% interval on the geometric ratio. The upper endpoint also gives a one-sided bound with 95% family coverage across the two primary tests. The sign model is a sensitivity analysis on this fixture design and hardware.

For dense and flat resident cases, and for warm calls across the factorial set, check a geometric mean at most 1.05. Check Tail resident separately against 1.10. Report the upper intervals and individual outliers, including the zero stress cases. Repeat each case with any mode median above 1.25 once for 24 rounds. Keep the original regardless of repetition. Investigate reproducible large regressions before adoption. Report startup costs and any inconclusive control separately. Interpret these thresholds as engineering decisions on measured workloads. Keep the original algorithm if gains depend on invalid rows, uncharged transfers, or hidden changes in the target calculation.

No rule here upgrades generalized tree search, claims a speedup over CPU on all cases, or recommends moving host data to a GPU.
