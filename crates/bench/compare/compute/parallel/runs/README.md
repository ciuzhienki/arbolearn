# Sharing Work across Repeated Roots

**Keep the current CPU search path for large tables.** A fixed teacher for a small task can save much more work by reusing labels across calls. The [paired study](protocol.md) separates these two conclusions.

## Where the Work Went

Eight independent seed panels each collect 1,024 decisions from eight runners. A final batch covers the live states the runners missed. Count each panel once in the [work table](../../../../measurements/samples.md) (`tables/work.tsv`).

| Method | Roots Solved | Visits at 32 per Solve | What Must Stay Fixed |
| --- | ---: | ---: | --- |
| A (existing CPU search) | 8,202 | 262,464 | Nothing across calls |
| B (at most half as many distinct states as rows) | 5,415 | 173,280 | The decision for a state within one batch |
| Share every repeated request in each batch | 4,348 | 139,136 | Same condition, optimistic work estimate |
| Lookup (once per live state per collection) | 88 | 2,816 | The teacher, legal actions, and decision rule throughout collection |

The last row works because all 11 labels are needed for the completed fit. All runners face the same model and ordered legal actions. No root has noise or a personal budget. A learner restricted to observed states must still exclude the unvisited labels. Rebuild the lookup after a model, search setting, or action list changes. Large, changing, or partially observed tasks can lose this advantage.

The counts follow the two implementations and the actual request sequences. A repeated output still contains its full visits. Adding those visits would overcharge B. Including all cases and timed repetitions gives 13,570,944 visits for A and 8,946,496 for B per machine. These totals exclude the fixed correctness calls.

## What the Two Machines Support

Ratios are medians of paired elapsed times. The two values in each cell reverse the linked roles and which role goes first. A ratio below one favors the numerator. The first four rows include measured release. The warm screen follows the original comparison through result construction.

| Comparison | AArch64 | Intel CPU |
| --- | ---: | ---: |
| Cold teacher B / A | 0.863 / 1.047 | 0.805 / 1.062 |
| Warm teacher B / A | 0.919 / 0.921 | 0.889 / 0.868 |
| Cold teacher B / lookup B | 3.958 / 4.218 | 3.576 / 4.050 |
| Warm teacher B / lookup B | 8.506 / 8.639 | 9.455 / 9.618 |
| Warm screen, teacher B / A | 0.896 / 0.898 | 0.871 / 0.877 |
| Warm screen, 64 identical roots | 0.096 / 0.097 | 0.076 / 0.077 |
| Warm screen, adjacent pairs | 0.605 / 0.609 | 0.622 / 0.573 |
| Warm screen, same states repeated later | 0.589 / 0.590 | 0.578 / 0.573 |

- **AArch64.** All 13 controls and safety checks passed. The four warm cases above qualified. At two visits the late rejection lost in both orders on seven panels, about 2.4 microseconds per call. Eight distinct four-action roots lost on six panels, about 0.29 microseconds. Neither loss crossed the slowdown rule. See [cases](../../../../measurements/samples.md) (`tables/aarch64-cases.tsv`), [application clocks](../../../../measurements/samples.md) (`tables/aarch64-application.tsv`), and [decision](../../../../measurements/samples.md) (`tables/aarch64-decision.tsv`).
- **x86-64.** Only the eight-row, four-action control passed the stability test. Safety also failed for the late rejection, unique roots at two visits, eight wide rows, and 64 narrow rows. The warm ratios are observations under unstable clocks. See [cases](../../../../measurements/samples.md) (`tables/x86_64-cases.tsv`), [application clocks](../../../../measurements/samples.md) (`tables/x86_64-application.tsv`), and [decision](../../../../measurements/samples.md) (`tables/x86_64-decision.tsv`).
- **Joint result.** Neither host passed the cold teacher rule. The sign changes with order. Lookup always ran after the teacher, so even its large apparent advantage includes a warm process effect. This did not time a full training run, worker startup, or a GPU. It justifies testing an application change separately.

The controls compare the same library at different positions within a block. Their failure cannot identify hashing as the cause. Child CPU time covered 97.7% of elapsed time on the Arm host and 88.8% on the local machine. Scheduling, clock speed, and layout remain possible contributors. The [cost table](../../../../measurements/samples.md) (`tables/cost.tsv`) includes both preflight processes and 16 timed processes per machine. Peak memory is a high-water mark for children with both builds linked. The reported clock resolution is not an error bound.

## What We Tested

[Development](development/protocol.txt) compared grouping [adjacent requests](development/adj.patch) with [indexing each first occurrence](development/map.patch). Their geometric mean ratios to A were 0.700 and 0.535. The [choice table](../../../../measurements/samples.md) (`development/choice.tsv`) includes the final correction as a separate check. Before confirmation we used the caller's block width when bounding the original layout, and stopped indexing before growing the list of first uses beyond half a batch.

The [experimental patch](../../../../measurements/runs.patch) leaves the existing small-table path in place. On a large table it first validates the entire request. It builds the index only on the independent CPU table path when outputs can be gathered and no masks, budgets, or root noise distinguish rows. It keeps the first occurrence order and maps errors back to the caller. Callbacks and recurrent inputs retain their block boundaries.

The CPU solves each row and [decodes errors in row order](../../../../../device/src/results.rs). In both precisions the preflight checked a later failure at row zero against an immediate failure at row eight. An invalid final root also beat an earlier overflow during input validation. This check precedes any grouping. The study used one thread.

Full reports and runner states matched within each process. The independent replay reconstructed the recorded trajectories given the 11 selected actions. All 104 case fingerprints matched across machines. The [difference table](../../../../measurements/samples.md) (`tables/different.tsv`) has only a header. Agreement of these 64-bit fingerprints has less force than a direct comparison of every word. See [reproduction](reproduce.md) for the input locks and offline checks.

## What Would Change the Decision

**Continue** cross-call reuse for a known, fixed teacher. Verify the complete example, including its observation-only audit. **Defer** general large-table sharing. A new case should require repeated roots that cannot use a cross-call lookup, and measure first use independently in each process. Short cases need stable same-library controls. Reopening the question requires those conditions or a cheaper way to detect repeats. No part of this decision changes a tree policy or a learning rule.

## Independent Check of the Clocks

The [second reader](audit/clocks.py) checks both record hashes and assigns clocks from the block schedule. The [audit](audit/check.py) reproduces all 26 case rows, 16 application rows, 104 work rows, and both cost rows. The first command needs only source. Run the second with the paired records from `compute-runs`. Missing data stops the check.

```sh
d=crates/bench/compare/compute/parallel/runs
python3 -BS "$d/audit/test_clocks.py"
python3 -BS "$d/audit/check.py" --records "$d/records/paired"
```

These observations after the screen leave every clock and decision intact.

**Joint rejection.** Each host needs all 52 controls across cases, sources, and orders. If independent controls each falsely rejected a stable comparison with probability `q`, the chance of at least one false rejection would be `1 - (1 - q)^52`. The controls share processes and we have no estimate of `q`. On Intel, 13 failed only the median, five only the panel count, and three both. Of 416 ratios, 76 fell outside the band on Intel and one on Arm. In 56 of those 76, the gap between the largest two clocks on the higher side covered the excess over 1.25 times the smaller sum.

**Elapsed time.** Subtract each process's entire user and system CPU time from the sum of its separate timed intervals. Sum only positive differences. Allowing for clock precision, this bounds time outside charged CPU from below. On Intel all 16 differences were positive, totaling 210.6 milliseconds. Restricting the intervals to calls before release gives a zero bound on both hosts. We cannot assign delays to specific controls.

**First use.** For each panel take the square root of the teacher's B/A ratio in BA divided by that in AB. On Arm and Intel respectively the first call gave medians of 1.143 and 1.165, against 1.001 and 1.020 when warm. Link order and first use vary together. Even the qualifying warm Arm teacher saved only 173 microseconds per collection before release. Test repeated calls without a reusable label table before expanding the CPU path.

That median covers 1,024 choices at 32 visits each. Including release put both warm Arm ratios above 0.90. Lookup used just 11 solves.
