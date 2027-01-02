# Repeating the Scheduling Check on Two CPUs

This follow-up starts after the [local screen](protocol.md). Its nine models already informed the decision to repeat. Keep their original solver code, budgets, costs, and tolerance. Check a second architecture and three new deterministic models. There is no training, seed selection, or parameter fitting. The new models are stress tests of the proposed mechanism.

## New Graphs

In Service a machine has 128 wear levels. Stop for a terminal reward of one at any level. Before the last level, operating earns `0.08 (1 − level / 127)`. The machine remains at the same level with probability 0.9 and advances one level with probability 0.1. At maximum wear the owner can pay 0.4 for a new machine. Every live state belongs to one strongly connected component. In Replace offer the same replacement at every level. Many decisions then depend on the same continuation. Discount both tasks by 0.95.

In Dense keep the 128-state two-action mixing rule with 128 outcomes except at state zero. That state can only exit with reward one. Use discount 0.65. This tests the storage and build time of the reverse graph even if dense sweeps resume.

## Paired Timing and Gates

Compile both target binaries from one source inventory. Run a single process on one CPU per host. Keep the first screen separate. Use each of the six orders four times, timing `max(3, 131072 / (n f h))` calls per sample. Use fanout two for both machine models, 128 for Dense, and the previous convention elsewhere. Consume the same solution type for native and candidate timings. The candidate returns an additional diagnostic structure that is discarded before timing the next call. Preserve the native continuation and action bits in the records. Require exact agreement with the candidate on each host and compare native outputs across hosts.

Compute both native to candidate and topological to candidate time ratios in each matched sample. Report medians and the fourth and twenty-first ordered ratios. Under independent draws from a common continuous distribution each median misses this interval with probability `2 × (1 + 24 + 276 + 2024) / 2^24`. Across 12 models, three limits, two CPUs, and two ratios, Bonferroni bounds the joint error below 4%. Repeated timings within one process need not satisfy that assumption. Report the four separate order-block medians and observed ranges. Treat the intervals as sensitivity checks on these hosts.

Consider a general replacement only if all conditions hold on both architectures.

- All exact checks pass. The original definition of one synchronous sweep and its error order remain intact.
- The lower native ratio is at least 1.2 on Service at the full limit and on the eight-by-eight lake at limit four.
- At every budget on both lakes, both original mixing problems, Dense, and Replace, the median native ratio is at least `1/1.05` and its lower limit is at least 0.9.
- The candidate's extra live vector capacities do not exceed the model's estimated table bytes on any case. Estimate table storage by the live lengths of row headers, legal indices, action slots, and outcomes. Exclude allocator headers. Count reverse rows, parent indices, changed indices, queued indices, and flags. Report the separately encoded reverse graph outside the timer.
- No new public configuration, policy special cases, dependencies, or graph retained between solves are needed. A possible implementation must share validation, the row backup, and one synchronous stopping test. The private copy here keeps the original solver available for comparison.

Do not change the gates or tune the scheduling method after inspecting these results. Report all losses and the time and memory of short solves. If a transfer or interrupted job fails, retry the same inputs and report it.
