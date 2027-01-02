# Measuring Bounded Recommendation on One Isolated CPU

## Timing Protocol

Time the actual `SampledPlanner::recommend` and `recommend_bounded` entry points in one optimized Rust executable. Both use the same planner, explicit roots, scenario order, model, terminal callback, and fixed equal quotas. Every planner call starts its own fresh search. Use Sequential only, which requires advancing the dynamics stream across pruned positions. Use batches of one and 32 independent roots in each case. The 32-root blocks start at 28,493,000 and 28,494,000. These were chosen as confirmation data for the earlier correctness experiment. This study measures the cost of those workloads and makes no new policy-quality claim.

* CartPole, eight slots and 16 rounds, whole terminal trials in [1,500].
* Pendulum, eight slots and 16 rounds or 48 slots and four rounds, whole terminal trials in [−3400,0].
* Binary, eight slots and 16 rounds, the safe arm pays exactly 6 and the other pays 0 or 10. Keep this inexpensive case despite a large fraction of omitted visits.
* Tie, eight slots and 16 rounds, every arm pays 0.5 with the same valid loose limit [0,1]. No slot can be pruned at an earlier round.

Reuse the archived fixed-sweep controller formulas and Gaussian proposals without fitting. Check each action outside the timing window. Record actual visits and steps for every root and compare with the archived original-slot replay, including exact equality of both methods in the no-pruning case. No audit accounting inside the clocks.

Run an unmeasured pilot over 32 different roots starting at 28,491,000. Repeat each measured block the same number of times for both methods, targeting 8 ms in the faster pilot arm, capped at 256 passes. Use 24 paired blocks in alternating panels. Reverse order on the second and third blocks in every group of four. The first and fourth run ordinary recommendation first. This gives six pairs per panel and order. Include planning, allocation, producing the action vector and consuming the result. Exclude model construction, root setup, reporting, and validation. Keep trials single-threaded on one pinned logical CPU in a fresh otherwise idle VM. Separate compilation from measurement and retain scheduling outliers.

## Interpretation

We expect the cost of checking exact bounds to pay off on long episode trials. Cheap binary steps and loose bounds expose its cost. The primary effect is median paired block speedup, ordinary time divided by bounded time. Report quartiles, all four panel-by-order medians, query P50 and nearest-rank P95, and aggregate roots per second. A query contains one or 32 roots. A cell passes the central-speed gate only if every panel and order has median speedup above one. Report reversals in tail latency separately. An end-to-end recommendation for a workload requires the central gate and no increase in P95 for its own batch size. Do not recommend a blanket switch. These repeated timings describe one host and a fixed workload. They are not independent environment samples. No measurements from GPU or a learned policy are implied.
