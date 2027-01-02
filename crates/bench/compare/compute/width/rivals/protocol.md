# Production Candidate on One x86-64 CPU

## Question

The [first study](../sweeps/README.md) established exact replay and favorable timings on AArch64 for the research version. This follow-up tests the proposed integration patch on one x86-64 machine. Model generation, data collection, and all measurements are separate from that study. The [numerical argument](../sweeps/bound.md) still applies. The solver must preserve all values, including zero signs, first maximizing actions, sweep count, residual bits, and errors. A single mismatch stops consideration.

The [proposal](production.patch) keeps the same score and interval arithmetic. It adds fallible reservation of the optional array, checked lookups in the inspection and final projection, explanation of the bounds, and five regressions. The first accepted sweep stays dense. Limits one and two stay dense as an amortization choice. With a limit of two a shortcut on the final check would be mathematically possible. A larger limit permits a cache even if the second evaluation immediately converges.

## Controls and Inputs

Use the unchanged public solver twice, A and D, the exact proposed patch B, and a full-scan control C. C adds `&& std::hint::black_box(false)` to the successful skip predicate. Its inspection, interval, ranking, and stopping logic remain present. Its complete scores update the losing bound for every row. This isolates removing work from changing the scan. Its extra Boolean check and compiler effects preclude exact causal decomposition. Count B in a separate build with inspection counters and the original equivalent direct lookup for a validated law. All inputs and outputs match across variants before acceptance. Replay all states using a separate synchronous loop and `action_value`. The dense replay scores every legal action and compares the resulting first winners, residuals, sweep counts, and values with all variants. No guard uses an oracle score or changes the tolerance.

Use two panels a and b of 32 fresh seed groups each. Draw separate 32-byte random salts locally, commit to SHA-256 of the lowercase hex strings, and lock the protocol, inputs, and programs before timing. The seed is the first eight bytes of SHA-256 of `rivals:v1:<panel>:<salt>:<index>` in little-endian order. Use decimal indices 0 through 31. Reject a collision before starting. There is no external timestamp or independent salt custodian. Time every group with no exclusions or performance-dependent stopping.

Use the width generators, gamma 0.9, tolerance 1e-12, and limit 1,024 except as specified. The same seed supplies all cases in a group, retaining paired conditions. Fitted models sample each legal law 16 times. All arms receive identical tables including the order of outcomes. The periodic model cycles through 96 demand distributions drawn once per world. Each period uses the existing 24 inventory levels, 24 orders, and three outcomes. Copy the existing transition rows through the standard constructor and route each successor to the next period. It has 2,304 states, 55,296 legal laws, and 165,888 outcomes.

| Case | Input | Change | Solves per Interval |
|---|---|---|---:|
| lake | Fitted large lake | None | 1 |
| stock | Fitted inventory | None | 1 |
| dispatch | Fitted dispatch | None | 8 |
| loose | Same fitted inventory | Early convergence | 16 |
| cycle | Periodic inventory | 32 accepted sweeps at most | 1 |
| early | Same periodic inventory | Early convergence | 1 |
| ties | Deterministic 32-state ring | All 32 actions return one and move forward | 1 |
| outlier | Physical inventory | Replace returns on the last order at full stock by −2⁴⁸ | 1 |
| two | Same fitted inventory | Limit two | 16 |

The outlier action is already dominated by ordering zero. The successor law is identical and the order charge is higher. Verify solution equality to an otherwise identical table without the outlier. A single large magnitude can enlarge the rounding margin across the whole model. The early cases set tolerance to 0.95 times the maximum absolute immediate greedy reward over all states. This requires one complete extra inspection of the action scores at zero continuation for benchmark construction. It deliberately forces convergence on the second evaluation. Assert exactly one accepted sweep and charge inspection even when no score can be removed. This is a workload construction rule, with no deployment advice to loosen tolerance.

## Measurement

Take an exclusive timing window on one assigned logical CPU. Record the runtime, binary digests, CPU affinity, load, and available scheduler data. No concurrent experiments on that guest. Warm each distinct implementation once per group and case outside the timed intervals. Shuffle cases with the group seed. Use Williams orders ABDC, BCAD, CDBA, and DACB by index modulo four, offset by one for panel b. Append the reverse of each order. The within-half positions and immediate predecessors are balanced. The middle repeats one method. Effects across cases or external load can remain.

Each timed interval covers validation, allocation, inspection, all updates including the final check, readout, and releasing the result. Construction, repeated generation for the controls, early-case calibration, the outlier check, warmups, counting, and replay are outside the clock. Count raw outcomes touched by scoring and inspection separately for one solve. The additional bound array requests 16 bytes per state including terminals, plus constant metadata. Reservation failure falls back to the ordinary solver. The earlier forced capacity-overflow test and directed regressions cover the fallback. The clock task requires sufficient memory to observe every intended inspection.

Keep every row. An integrity or infrastructure failure retains its evidence and requires an explicit account before any rerun. A failed panel cannot pass. Preserve complete solution vectors in the archive. Check all non-clock fields against an independently launched local replay. No timing claim is made for the replay.

## Decision

Sum the two elapsed intervals per method in a group. Compare B with the mean time for A and D, B with C, and D with A. Lower ratios favor the numerator. For each of 54 panel, case, and contrast combinations take the seventh and twenty-sixth sorted paired ratios as simultaneous median endpoints. Under independent stable groups the union bound is 108 times the chance of at most six heads in 32 fair tosses, below 0.05. Correlated host disturbances can weaken this coverage. Report medians of four successive blocks of eight and flag a speed claim when a block reverses its direction. An A/A interval excluding one marks timing evidence as uncertain.

Require upper endpoints below 0.90 against both original and full scan for lake, stock, and cycle in both panels. General rollout additionally requires upper endpoints at most 1.10 against the original in **every** remaining case, including early convergence, on both panels. Intervals crossing a gate are inconclusive. A lower endpoint above 1.10 identifies a material downside. Report worst paired costs, individual slowdowns of at least 10%, and the actual work and memory tradeoffs. Report conditional results even when a general recommendation fails. Any effort to delay activation or change numerical bounds requires separate evidence.
