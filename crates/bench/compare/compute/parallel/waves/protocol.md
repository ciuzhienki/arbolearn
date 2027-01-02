# Search Execution on a Single GPU

## Question

Can we replace one GPU thread per root with threads per credit without changing any decisions or paying more for the model? Use a CPU implementation as the semantic reference. Separate this scheduling question from replacing the search rule. The latter needs [independent evidence on decision quality](../fronts/protocol.md).

Use [two finite tasks](world.md) at widths 4 and 32. Each panel uses one new map per task, the same ordered roots at 32 and 128 transitions, and prefixes of 1, 64 and 1,024 distinct roots. Derive maps and cell order from two independent 256-bit keys. Publish their SHA-256 commitments and the source inventory before opening either. Finish both panels before analysis. These are new workload keys for hardware testing. They do not constitute additional blind trials of the fixed policies. Development used only seeds 817 and 1974 in these tasks and synthetic smoke tests.

## Candidates

- T16 is the unmodified device default with zero root noise. Also measure C, the fixed [development choice](../../../../measurements/samples.md) (`../fronts/selection.tsv`). In order of increasing width then budget it is P16, T16, T4, T4. Reuse the T16 observation when selected. The device API supports these settings. Verify actions against its host counterpart. Compare with the separate generic search implementation and report discrepancies separately.
- K uses recursive policy improvement at scale 0.25, selected in all four cells. Serial assigns each root to one GPU thread. Waves assigns a thread to each credit and uses a launch boundary at each depth. Block keeps one root in a thread block. All use the [same arithmetic](../segments/kernel.rs), 16-bit offset grid and array order. This isolates scheduling without changing the tree, the penalty, or the output. The grid approximates ideal systematic sampling.
- F4 and F8 allocate independent paths of length four and eight. Include each declared flat configuration. The development winners are F4, F4, F8, F4. The direct prior and exact solver are additional CPU controls, both with a deterministic first maximum. The solver exploits complete knowledge of the table.
- All searches spend exactly the specified number of edges. Count absorbing work. K and tree search use one forecast at the root and one per edge. Flat uses priors along the path and only one final forecast per trajectory. Equal edge counts imply neither equal prediction counts nor equal work. The table already contains every prediction. No network or environmental step runs inside this comparison.

## Correctness

Check every K slot against the host, including the entire integer tree and both depth planes. Start each mode in fresh storage with missing floating results marked by NaN. Require absolute error at most 1e−10 on propagated values and root probabilities, and probability residual at most 1e−11. Check the full output path against the reference after each timed read. Repeated actions must agree within a mode. Reject infinite or undefined outputs, invalid actions, changes to Flat, and K flips outside a 1e−11 posterior tie. Report all flips, their maximum true loss and every disagreement with the host for T16 and C. Any changed action disqualifies exact decision parity for that comparison, even on a true tie. Preserve failed attempts.

## Resident Timing

Time submitted work through return of the results to the host. The table, roots, reusable output allocations, warmup, compilation and external validation lie outside the interval. T16 and C allocate and check a temporary action column on every call, included in their times. Initialization times are host diagnostics in a fixed order and can include deferred work. Every call runs a fresh search. One warm pair uses all outputs. For each of 16 further groups shuffle all modes and repeat in reverse order. Each method returns one word per root for decisions. Time training outputs separately. The device tree returns full columns and decodes them. K returns a normalized policy and two scalar values. These are different supervision signals and sizes. Report rows per second, without treating them as equivalent training progress.

For each shape compare the sum of the two decision times in each group with the corresponding Serial sum. For each of Waves and Block report both panel medians and the median of the 32 ratios. Use order statistics 7 and 26 inclusive for the interval. Under independent signs around a common continuous median the two-sided family bound is `24 × 2 × sum(comb(32,i), i=0..6) / 2^32 < 0.013`. Require both panel medians below one, an upper bound below 0.90 and exact decision parity between the candidate, Serial and host K throughout both panels for a speed result on this host. Correlated clocks and shared maps limit inference. The two panels are the only independent maps per task. Other timing results are descriptive. Discard no slow trials.

## Cost and Decisions

Report median pair times for each method. Keep resident CPU controls descriptive with their first repetition excluded, fixed order, one CPU worker, reused K buffer and per-call tree and Flat workspaces. Report table size, preparation, DP work and the cost of reusing the solved table separately. The clock for a standalone lookup cannot pay for its own construction.

For each shape pool equally sized panels. Measure exact first-action regret, return in ticks followed by optimal play, optimal hits with ties, losses of at least four ticks and paired worst losses against C. Report K's root coverage, loss before and after coverage, reached depths, absorbing padding, and active rows per level. This benchmark has no importance weights. Tree credits are not particle effective sample sizes.

Compare the measured 32 and 128 settings within task and batch size on three descriptive axes.

1. List each GPU decision and its regret when it fits within C's median resident time at a given budget. This is also a common device-time allowance on this card. No interpolation or monetary conversion.
2. At C's observed regret for each budget, report the cheapest tested point per method reaching it, including all misses. Apply a strict quality cap, with zero tolerance. No selection on these two maps establishes superiority.
3. Compare T16 and K against a common tree-payload ceiling equal to C's tree at each budget. Separately constrain isolated runs by the same sampled device-memory ceiling. Report absolute process-independent device readings and pre-run baseline. An observed peak is a lower bound. Never infer equal peak memory from equal payloads.

For both one root and 1,024 roots at width 32 and budget 128 on panel A, measure every GPU decision method in its own process. Verify its answers against the paired run. Warm it up once and run for at least 2.6 seconds, synchronizing every decision. Sample the device every 100 ms with `nvidia-smi`. Exclude the first second from utilization and power to allow the sensor to settle. Use all in-window samples for peak memory. Report process wall time, device utilization, memory, power, and clock separately. This measures busy time across the GPU. It cannot identify instruction occupancy or attribute joules to this process. Record interference or missing telemetry as limitations.

Keep the current CPU and GPU defaults. A favorable result here only qualifies an experimental execution schedule on these shapes. Reconsider the algorithm separately after testing predictive cost, stability, and more than two maps.
