# When Is a Narrower Validation Batch Worthwhile?

Restricting the number of active Search episodes removed all unfinished work and kept the shortest decisive prefix in every replay. On CartPole this saved 10,968 real Search steps relative to a fixed width of 32. It also raised the number of network calls from 770 to 6,221. **Keep full batches available when inference calls are expensive.** Admission limits suit tasks where real or simulated transitions dominate the cost.

We reused all 51 fits from the [original study](../README.md). The pilot stays separate. Each pooled task has 16 fits from panels C and D with 32 validation starts each. There are two distinct sources of evidence. The [measurement plan](MEASURE.md) covers **complete** Direct and Search evaluations on the CPU. The [scheduling plan](PLAN.md) covers **offline** stopping costs at fixed action streams. The [reproduction instructions](../../../../../../crates/bench/compare/learning/replay/screen/README.md#compare-all-widths) include both checks.

## Does Width Change the Controller?

We measured both numerical modes for every width from one to 32 on the dedicated machine [HW1](../../../../../../crates/bench/measurements/hardware.md) core with Rust 1.100.1 and Burn's CPU backend. Each fit trained once. We checked that the two policies exported the same weights. Each pair used the same validation seeds. Width order varied by fit, and the first mode alternated. The timers include trajectory collection and exclude training, cloning the policy, and serialization. The test profile used one worker with optimization disabled. Each fit and width has only one measurement per mode.

Explicit reductions with [`with_reductions()`](../../../../../../crates/burn/src/_network.rs) reproduced every action of the ordinary single-row policy. Search matched across both modes and every width. Ordinary Direct evaluation reproduced the same [three CartPole divergences](../README.md) at **every** width above one. These concern starts 17, 25, and 22 for seeds 9452831, 9453170, and 9453396 respectively. One divergence preserved the episode reward despite changing the actions. None changed the winner. The 93 differences at these widths represent three recurring cases.

The table divides the summed Direct and Search duration with explicit reductions by the ordinary duration. Each panel has 256 matched comparisons per task. The final column gives the median of the 512 individual ratios.

| Task | Panel C | Panel D | Both | Median |
|---|---:|---:|---:|---:|
| Braking | 1.823 | 1.822 | 1.823 | 1.792 |
| CartPole | 1.639 | 1.732 | 1.708 | 1.668 |
| Dispatch | 1.853 | 1.850 | 1.852 | 1.882 |

Explicit reductions took longer in all 1,536 pairs. Excluding all three affected CartPole fits left 416 pairs with identical actions and a total ratio of 1.665. Splitting by which mode ran first gave CartPole ratios of 1.707 and 1.710. The results support an opt-in reproducibility check on this build. They give no release, training, or GPU performance estimate.

## How Many Starts Can Matter?

Complete Direct first. After each simultaneous wave of Search completions, bound the final Search mean over all 32 starts using the [task-wide limits](../PLAN.md). Direct wins a tie. Sum exactly and round once when computing each mean. A fixed width fills all free lanes while the choice remains open.

The second schedule computes **k**, the fewest additional completions that could establish either winner. Consider two alternatives for those completions. Give them all the lowest possible return and test whether the Search upper bound can fall to the Direct mean. Then give them all the highest possible return and test whether the Search lower bound can exceed it. Each completion moves the relevant sum by at most the range of the task. A binary search finds the first possible count. Limit active lanes to the smaller of k and the resource cap. Keep every active episode until it finishes.

Suppose the shortest decisive prefix in the original order contains m starts. Once c of those have completed, finishing the other m − c would settle the result. Thus k cannot exceed m − c, so the scheduler never launches beyond that prefix. After j completions, at least k − j more are still necessary, so the rule never needs to cancel work. At the decisive wave at least k lanes must finish and at most k are active. Every launched episode therefore finishes and the prefix has exactly m starts. This argument requires valid common bounds and unchanged episode streams. It gives no guarantee about an arbitrary subset of starts.

The [replay](../../../../../../crates/bench/compare/learning/replay/screen/width.py) holds the ordinary single-row actions fixed across caps. Direct always finishes. Search can stop for either winner. Each line below sums Search work over C and D in the original order. Partial steps are included in real steps. Calls count batches with at least one live successor. A terminal child still consumes a model step.

| Task | Schedule | Real Steps | Partial Steps | Model Steps | Live Rows | Calls |
|---|---|---:|---:|---:|---:|---:|
| Braking | Fixed 32 | 2,600 | 59 | 7,800 | 7,239 | 131 |
| Braking | Admit k | 2,539 | 0 | 7,617 | 7,057 | 1,279 |
| Braking | Fixed 1 | 2,539 | 0 | 7,617 | 7,057 | 2,539 |
| CartPole | Fixed 32 | 23,026 | 11,030 | 46,052 | 45,352 | 770 |
| CartPole | Admit k | 12,058 | 0 | 24,116 | 23,444 | 6,221 |
| CartPole | Fixed 1 | 12,058 | 0 | 24,116 | 23,444 | 11,722 |
| Dispatch | Fixed 32 | 2,048 | 0 | 5,120 | 4,608 | 48 |
| Dispatch | Admit k | 1,980 | 0 | 4,950 | 4,455 | 264 |
| Dispatch | Fixed 1 | 1,980 | 0 | 4,950 | 4,455 | 1,485 |

The [live width-32 experiment](../batch.md) used ordinary wide actions. It spent 45,960 CartPole model steps. Holding the singleton Direct actions fixed instead changes when Search stops. For seed 9452831 the decision moves from step 81 to 83, accounting for the extra 92 model steps.

Across all caps, all 51 fits, the original order, and 32 paired permutations, admission matched the sequential prefix on 53,856 comparisons. Shuffles reuse the same data. Two examples show why the ordering matters.

- Braking seed 9451701 used 157 Search steps at fixed width 31, including seven unfinished steps. The shortest sequential prefix used 158. Short episodes could finish ahead of an earlier long one.
- CartPole seed 9452718 used 4,367 Search steps at fixed width 24 and 3,884 at width 25. Widening the batch reduced the work.

## What Does an Extra Call Cost?

For a common Direct run, assign unit cost to each Search step and price each nonempty inference call at p steps. Admission competes with every fixed Search width from one to 32. For each rival, multiply the number of extra calls by p and compare it with the steps saved. When pricing several resources separately, use the sum of savings on real steps, model transitions, and live rows at their respective marginal prices. Keep the fixed cost per call separate.

The table gives the largest p at which admission is at least as cheap as **every** fixed width in the pooled replay. The tightest comparison can come from an intermediate width. The range repeats the calculation in 32 shuffled orders.

| Task | Largest Price | Binding Width | Shuffled Range |
|---|---:|---:|---:|
| Braking | 24 / 611 ≈ 0.039 | 4 | 0.013 to 0.052 |
| CartPole | 1,016 / 2,947 ≈ 0.345 | 4 | 0.182 to 0.481 |
| Dispatch | 32 / 177 ≈ 0.181 | 29 | 0.109 to 0.262 |

As an exploratory check, we fitted complete Search duration for each frozen policy to A times calls plus B times real steps across the 32 measured widths. Step totals stay constant within a fit, so B absorbs all other costs including setup. The estimates describe this workload only. The [analysis](../../../../../../crates/bench/compare/learning/replay/screen/width_cost.py) then adds the same hypothetical serial delay per real Search step and sums predicted costs across fits. All times are in microseconds. The final column gives the smallest added delay at which admission matches or beats every fixed width.

| Task | Median A | Median B | Median A / B | Added Delay |
|---|---:|---:|---:|---:|
| Braking | 91.41 | 30.04 | 3.05 | 2,292 |
| CartPole | 112.04 | 22.34 | 5.06 | 305 |
| Dispatch | 112.66 | 25.46 | 4.42 | 598 |

These prices use ordinary Search, whose actions match the fixed reference at all widths. Each fit had a positive slope and intercept with an in-sample R² above 0.996. A narrower schedule changes the mix of batches and live rows. The model also leaves out the cost of the admission check. The added delays are sensitivity estimates for serial work. They cannot predict latency under parallel simulation. A real deployment should measure the cost of its own calls and transitions before choosing this tradeoff.

### Check Against the Live Measurements

We compared predicted Search duration ratios against the [earlier width-32 timers](../batch.md). The shorter runs and their timings played no part in estimating A and B. They used the same policies and starts. For each fit, we divided predicted prefix cost by predicted full cost using the original ordinary wide trajectories. We repeated the comparison using only the ratio of real steps.

In the 12 cases with early savings, the call model gave a closer ratio in 11. The median absolute error fell from 3.25 to 0.30 percentage points and the maximum from 10.52 to 1.31. In the other 36 cases both calculations predicted a ratio of one. The observed median absolute error was 0.86 percentage points with a maximum of 4.00. These differences reflect the order of runs, the cost of checking bounds, and timing variation. This check covers a fixed width of 32 only. The admission schedule remains an offline projection.
