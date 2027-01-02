# From Paid Replies to a Student

## Decision

Can a client with a policy and a student already on the accelerator benefit from the [pooled estimator](../capacity.md) when its four new ticket lists and the corresponding replies arrive from the host? Require one correct update and a median paired time ratio at most 0.9 against the faster of one and four CPU threads on at least three of four new pages. Require no page above 1.15. Use the Fresh path at 256 roots for this engineering decision. The other paths diagnose where to run a client. Keep the previous gates intact. No inference about training convergence or playing strength follows.

## Inputs and Deliveries

Use the existing [generator](../packets.py) at page indices 9 through 12. Retain all 256 roots and the first root alone. Keep a root's four complete lists in order, including all copies of each action. For each paid index store the integer multiplier and score on the original scale of a billion. Supply normalized positive priors and initial logits as binary64 values. Compare the following four deliveries.

| Path | Inputs Initially at Destination | Work Included |
|---|---|---|
| Host | Quadrature table | Load the dense state, new lists, and paid replies. Construct the layout and compute the target and update. Return the logits and scalar to the host. |
| Fresh | Table and dense state | Load new lists and paid replies. Construct the layout and compute the target and update. Leave the result at the destination. |
| Reuse | Table, state, and fixed lists | Load updated replies only. Refresh the target and update. Use negated scores with new multipliers as the changed replies. |
| Cache | State and signed target from the fixed teacher | Update the student using the original target. Keep a separate copy of that target for reuse. |

All uploads cross the host boundary only on the GPU. Charge actual bytes. Keep the student update at one sixteenth. Time the first construction of the fixed target separately from cache use. Measure allocation, device startup, ticket generation, and conversion of the Python objects to arrays separately. No paid network inference, environment transition, new random draws, or Python object construction belongs inside the timed paths. Host measures the full request from contiguous arrays through a host answer. Replaying one packet supplies repeated timings, never independent labels. For new draws one must pay for ticket generation and the corresponding replies again.

Use the same single-source layout transformation on both machines. Check the reconstructed arrays against the original Python layout. Check both the ordered slots and all missing data. Compare both updated parameters and the signed target with the [independent reference](../packets.py), with absolute tolerance 1e-11. Run the host simulation on synthetic cases before collecting any device results. Include the earlier length boundaries and a changing teacher. Keep a root with more than 256 tickets on the original host fallback. A timed batch with such a root fails the residency test. Report its actual width.

## Timing and Reporting

Use a single thread and four OpenMP threads on one CPU, with a four-CPU affinity limit. Allow the workers to sleep between tasks. Compare both with the resident GPU. Use all six orders and rotate the four paths by order index plus page index. At one root use both orders of one thread and the GPU. Alternate batch order across pages. For each path take a warm call and five individual synchronized calls. Pair the medians within each order and use the median across orders on each page. Keep reset and comparisons outside the timer. Record first use, the time for a group of three operations, and median and tail latency separately. Check repeatability after each set of calls.

Check the [original validation sample](../../protocol.md) separately when available, without performance claims. Use the same CUDA compiler options and telemetry as the [resident test](../protocol.md). Freeze the sources before generating the new pages. Save every attempt. A failure requires a diagnosis and a separate record. Report the relative order results and the cost of returning the whole update even on a pass.
