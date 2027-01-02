# Paired Transport Costs

This screen compares six [ways to serve the same requests](interface.md). Keep decision and work checks separate. Only compare speeds after the checks succeed. A speed result can justify a replication on another task. One model and one GPU cannot establish a product recommendation.

## Matched Costs

Keep separate cells for each CPU allowance, service size (1 or 32 roots), visit budget (32 or 128), and number of empty squares (4 or 8). Each cell has six processes per mode. Each process contributes 16 individual requests or two batches at the same starts for all modes. The 96 individual timings or 12 batch timings per mode repeat the same inputs. Use processes as the units for consistency checks. Avoid treating the repeated boards as independent observations.

Within a process match by start. Keep every measured request. Exclude warm requests at starts 0 and 64, including first use. A request runs from root encoding through receipt of all output columns. Report its mean, median, nearest-rank 95th percentile, maximum, and total time. Root and preparation times include work before the expansion loop. The remaining time includes the final return. Divide it by the number of expansion waves, one per visit regardless of batch size. Do not include the root wave in this divisor.

## Primary Comparisons

The left mode is the numerator. Lower ratios favor that mode.

| Cores | Left | Right | Question |
| ---: | --- | --- | --- |
| 1 | capture | replay | Does keeping the tree on the GPU help with the same graph? |
| 2 | queue | replay | Does the queued GPU tree beat the CPU tree using graph replay? |
| 2 | queue | capture | Does the queue beat a wait after each wave? |
| 1 | capture | queue | Does the ordering reverse with a single core? |

Also compare bridge with host, replay with bridge, capture with eager, eager with bridge, capture with replay, and queue with host under each allowance. Count the one-core capture and replay comparison only once. For each shape and input group, show the total time of replay relative to host alongside the two primary comparisons against replay. Improvement over ordinary host prediction can coexist with a loss against the specialized CPU path.

## Direction and Size

For individual service, each process contributes the median of its matched request ratios. For batches use its ratio of totals. For both services also check each process's ratio of totals and the ratio of pooled totals. Use arithmetic means of the two middle values in even medians. Compare exact rational numbers before rendering.

1. Require both process ratios to favor the left mode strictly in every process for consistent direction.
2. To clear 5%, require consistent direction, both medians across processes and the pooled total ratio at most 0.95, and the ratio of the two pooled marginal 95th percentiles at most 1.05.
3. For 10%, replace 0.95 by 0.90. Keep the other requirements. A 9.9% reduction clears only the smaller threshold when all other checks pass.

Repeat each comparison involving a CPU tree after deducting the measured time for complete padding waves from each affected CPU request. Retain partial waves. Require both versions to clear a conservative threshold in that cell. The [joint table](qualification.md) also shows every result for the original charged work. Removing complete CPU waves favors those routes for this sensitivity check. An adjusted comparison changes the inference count. A service clears a threshold only across both budgets and both groups of empty squares. Report every cell even on failure.

Repeat each screen after dropping each process in turn, keeping both modes paired. Report the number of passing omissions and the worst remaining central and marginal tail ratios. These are sensitivity checks. They do not override the full screen. Report slower requests, how many cost over 5% extra, the largest absolute penalty, and the 95th percentile and maximum matched ratios. Flag a two-core queue comparison when its paired 95th percentile exceeds 1.05. A warning leaves the criteria above unchanged. Also flag a matched tail ratio over 1.05 on every comparison, including the one-core services. This diagnostic covers both versions when a route uses a CPU tree. The summary counts for slower requests, excesses over 5%, and worst penalty use full timings. For 12 requests, the nearest-rank 95th percentile is the maximum.

## Mechanism and Scope

Independently compare the one-core and two-core runs in each adjacent pair with the same command order. Let D be queue time minus capture time after deducting each route's root and preparation times, per expansion wave. Report D on both allowances and the reduction D1 minus D2. Count a pair as aligned only when D decreases and the queue's own elapsed time and remainder both decrease. Split the reduction by single-core placement (A on pairs 0, 2, and 4, B on the others) and by which allowance goes first (one core on pairs 0, 3, and 4). Track changes to root and preparation times as controls. Each margin is balanced. The joint counts by single core and allowance order are two and one per row in opposite order. The splits can therefore share an order effect. This comparison can reveal sensitivity to CPU allowance. It cannot identify thread placement, transfer overhead alone, or a driver mechanism.

## Tables

Run `python3 -BS test_cost.py` here for synthetic checks. The [analysis](cost.py) returns four tables from the checked process records.

- `timing` gives absolute costs per mode.
- `contrasts` gives full and adjusted comparisons within each cell. A positive mean saving favors the left mode.
- `screen` counts cells clearing each threshold per service and allowance. The 5% count includes cells clearing 10%.
- `placement` gives paired changes and compares the specialized CPU path with the alternatives.
