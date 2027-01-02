# Paired CPU Affinity Screen

The question is whether allowing the same worker to use two physical cores reduces the extra time of queue submission relative to replay with a wait on each wave. CPU affinity restricts where threads may run. It cannot establish that they ran concurrently, identify a competing thread, or assign delays to a particular driver operation.

## Units and Pairing

Call `contrasts.tables(processes)` with 16 checked process records. Each has `pair`, `slot`, `cores`, and `records`. Ignore warm requests, including first use. Use every measured request. Within each pair the two processes use the same starts and order. Single-core placement A covers pairs 0, 1, 6, and 7. Placement B covers 2, 3, 4, and 5. The first process uses one core in pairs 0, 3, 5, and 6 and two in the rest. Each round of four pairs balances the four schedules. Use eight individual starts and four 32-root batches per process, schedule, and budget.

For one service and budget, let T be mean elapsed time per request. Subtract root and preparation time from each elapsed time. Let R be the sum of these remainders divided by the sum of the visit budgets. This counts one expansion wave per visit per request, regardless of batch size. R includes the return of the results. Let D be queue R minus capture R in nanoseconds per wave. Subscripts 1 and 2 identify the number of allowed cores. Report D for every pair. Pool equal-sized processes by summing times and counts.

## Mechanism Screen

For each service and budget require all the following.

- At least seven of eight pairs each have positive D1, D2 at most half D1, and strict decreases in both queue T and queue R. In each such pair the fall in queue R alone must cover at least half D1.
- Pooled D1 is positive and D2 is at most half D1. Pooled queue T and R each fall by at least 10%. The fall in queue R alone covers at least half D1, so holding capture fixed would still suffice.
- The ratio of queue R to capture R falls by at least 10%. Capture R may rise at most 5%. This excludes equal proportional gains and large regressions of the comparator.
- The medians of the eight paired ratios for queue T, queue R, and the ratio of queue R to capture R also meet the 10% reduction. The median capture R ratio must stay at or below 1.05.
- D, queue T, and queue R each fall in both single-core placements and both process orders, pooling the four pairs in each stratum.

Require both budgets to pass for a service before pursuing the mechanism. These are descriptive criteria on one machine. They give no sampling guarantee. Report root and preparation times as negative controls because the proposed explanation concerns the expansion waves. Changes in those phases can signal a broader effect. Also show each round separately.

A schedule gains if both its pooled T ratio and median paired T ratio are at most 0.90 with a fall in at least seven pairs. Mark the gain as broad if queue and at least two other schedules meet this standard. A mechanism pass with a broad gain has the label `disproportionate`. Other passes use `specific`. Among failures below the broad threshold distinguish joint queue and capture gains from a queue gain alone or no clear queue gain. These labels describe timing patterns. They cannot establish a cause or equivalence.

## Schedule Comparisons

At each core count, compare queue with capture, capture with eager, queue with host, and capture with host. Use the [resident speed criteria](../resident/protocol.md#engineering-screen) separately for each service and budget. Within one process take the median of matched request ratios for individual requests and the ratio of total times for batches. Also use the ratio of total times for individual requests as a second check. Each series of eight process ratios must have median at most 0.90 and maximum strictly below 1. Require the pooled total ratio at most 0.90 and the ratio of pooled marginal 95th percentiles at most 1.05. Use ascending nearest ranks and the arithmetic mean of middle values for even medians. Repeat every comparison against host after subtracting only complete host padding waves. Require both versions to pass.

The tables cover request timing only. A conditional recommendation for a schedule on this service and placement requires both budgets to pass against its named comparator and the separate decision and work checks to pass. Report comparisons separately. A gain against eager alone cannot support replacing the host tree. First use, setup, and consumption of another CPU core remain separate costs. Test a new workload before adoption.

## Output Tables

- `timing` reports request times by schedule and core count, including stage means and the pooled 95th percentile.
- `pairs` reports the eight paired changes per service and budget.
- `strata` splits those changes by single-core placement, process order, and round.
- `mechanism` gives the pooled checks and the two-budget decision.
- `gates` gives schedule comparisons by core count. The first named schedule is always the numerator.

All thresholds use exact integer or rational arithmetic before rendering. Run `python3 -BS test_contrasts.py` here for synthetic checks.
