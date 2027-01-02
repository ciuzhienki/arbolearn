# When does a fixed CUDA graph repay its setup cost?

## Decision before collection

The [transport experiment](../transport/interface.md) found faster predictions on a captured graph after adding new upload and export steps. This development screen asks whether graph replay also helps the existing host representation. It holds the tree out of the measurement and checks every score before making a speed claim. Eligibility here means a reason to test the complete search on independent hardware. It gives no evidence of stronger play or a default for other devices.

Keep the [existing executable and source hashes](../../../../measurements/samples.md) (`worker.json`) for the registered run. Use the GPU on [HW4](../../../../measurements/hardware.md) with exclusive compute access. Before starting the first measured process, verify the source inventory, binary, input hashes and device, then write the clock, CPU placement and schedule digest to `claim.json`. Use one hardware thread for each worker, with one Rayon thread, and another physical core for the board sampler. Inherit the worker mask in child threads. These masks restrict placement without isolating the host. All boards, the schedule and the comparison are public. There is no hidden test panel or external timestamp.

## Work

Reuse the verified [6801 checkpoint and 256 development roots](../endplay/training/README.md) from the `compute-endplay` attachment. They were used in earlier studies. Encode each root once in its original order. For squares 0 through 63, append the mover's occupancy bit followed by the opponent's, each as a little-endian binary32 value. Share this temporary 131,072-byte file between all processes. Verify its digest and discard it after collection. Only the original attachment contains the weights and boards. No fitting, tree expansion, legal masks, targets or new labels enter this test.

Start a new [worker](profile.rs) per arithmetic mode, row count and restart. Use FMA and Winograd at 1 and 32 rows as primary cells. Add 4 and 128 rows for scaling only. Round one uses FMA 1, Winograd 32, FMA 4, Winograd 128, FMA 128, Winograd 4, FMA 32, Winograd 1. Reverse the list for round two. Rotate the first list left by three for round three. Each of the 24 processes loads its own identical weights and panel. Never share a CUDA graph between processes.

For a shape of n rows use six contiguous windows starting at floor(a × (256 − n) / 5) for a from 0 to 5. Large windows overlap. Each process runs six blocks of six triplets. In each block b, order anchors by ascending SHA-256 of ASCII `hostgraph/1/r/n/b/a` with integer indices substituted in decimal. Indices start at zero. Select permutation (a + b + 2r) modulo 6 for restart r. The [schedule](design.py) uses 012, 120, 201, 210, 102 and 021 in that order. Every window sees each permutation once. Each route occurs equally often in every slot, and the two directions of each ordered pair have equal counts. Both modes use the same schedule.

| Route | Call on the same model |
| --- | --- |
| 0 direct | Existing blocking `CudaResidual::predict` with its ordinary shape cache |
| 1 fixed | Exact-shape [batch](hostgraph.rs), host staging, individual forward operations and an explicit completion wait |
| 2 graph | The very same batch, staging, device addresses and wait, with a captured forward pass |

Every call checks inputs, packs the CPU feature layout, uploads all rows, downloads 65 logits and one value per row, checks finiteness and applies CPU tanh to the value. The fixed path also owns an input vector and initializes the output vector before copying. Its explicit wait protects both vectors. **Graph versus fixed isolates forward submission** under the same graph allocation and staging costs. Fixed versus direct combines cache access, staging, allocation and synchronization differences. It cannot time a single copy in isolation. Graph versus direct measures the combined effect on prediction. Both fixed routes hold their buffers alongside the ordinary cache.

## Accounting

Before the triplets, record model construction, first direct prediction, fixed reservation, first fixed prediction, capture and first graph prediction separately, in that order. Use the first window for each dry call. Direct pays for first use of shared libraries. Earlier GPU setup may complete in a later wait. These sequential times describe the measured startup sequence. They cannot establish independent cold-start winners.

Charge each timed call through return of its owned host vector. All three outputs stay live until the triplet ends. Equality checks, output disposal and file writing fall outside the call clocks. There are 864 triplets and 2,592 timed predictions. Including 72 dry predictions, charge 109,890 physical rows, 512 upload bytes and 264 readback bytes per row. Report CPU seconds, peak host RSS, whole-process elapsed time and the residual after subtracting setup and call clocks. This residual includes process creation, reading the same files, checks, serialization and teardown. The feature preparation and temporary write clocks are shared one-time items in `status.json`. Sample board-wide utilization, memory, power and clocks approximately every 100 ms. Samples can miss peaks and include background work. Keep unsampled processes and mark their peak unavailable.

## Checks and stopping

The [synthetic checks](checks.rs) already passed on the registered binary before this plan. They exercised shape lifetimes, invalid rows, a busy cache and recovery after an interrupted upload and graph launch, including unwinding. A checked rebuild repeats them explicitly. Launch failures disable the affected batch. They do not select a different control.

Require identical convolution algorithms and workspace sizes across the two plans in a process. Compare the bits of all 66 outputs on every dry and timed triplet, including pass and illegal logits. Repeated windows must agree. Save one score vector per distinct window after checking every call. Reject nonfinite values, out-of-range values, differing plans or score vectors across restarts of a cell, missing jobs, wrong orders and invalid clocks. Compare all outputs for the first two roots, or only the first root at one row, to the [independent binary64 forward pass](../endplay/training/forward.py). Require absolute errors below 2e−5. Between shapes and arithmetic modes, report the reference discrepancy without assuming bitwise equality.

One registered attempt. Abort collection on a worker error. Preserve available records and the failure, and treat an incomplete collection or failed review as ineligible. No retries, dropped timings or extensions based on the results. A later run must be labeled fresh and use a different output directory.

## Decision rule

Within each cell compare the sums of candidate and baseline call times over all 108 pairs. Report nearest-rank medians and p95, paired slowdowns, worst ratio, ratios by order and separate ratios when the candidate runs earlier and later. Require graph versus fixed and graph versus direct each to meet all three conditions.

1. Pooled time falls by at least 10%.
2. The candidate is faster in each of three processes and in each of six order groups pooled over processes.
3. Its pooled p95 is no larger.

Against an already warm direct predictor, charge fixed reservation and its dry call, then capture and the dry graph call for a graph switch. Against an already warm fixed predictor, charge only capture and the dry graph call. For each process take the ceiling of this extra time divided by the positive mean saving per further call. Report no payback for a zero or negative saving. This is a constant-cost estimate for one unchanged shape and weight snapshot. Changing either starts a new lifetime.

Use `hold` for a failed speed condition. Otherwise use `by32` or `by128` when every process recovers both switch costs within that many additional calls, and `warm` for later recovery. Advance a primary cell only at the corresponding lifetime. A broad follow-up at 32 calls requires all four primary cells to reach `by32`. Keep other findings specific to their shape, math and lifetime. The two scaling shapes cannot rescue a primary failure. Dependence between requests precludes interpreting the counts as independent confidence evidence.
