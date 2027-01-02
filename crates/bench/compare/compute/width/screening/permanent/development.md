# Development choices before confirmation

The [coverage probe](probe.py) implements a separate class construction by repeated relabeling, enumerates every action value in solver order and never takes a shortcut. It uses the dense scorer and the fourteen discounted cases with a long enough horizon, eight seeds per case. The table gives the median fraction of outcome terms omitted from later score calls at fixed sweep counts. No preparation cost is deducted. The headroom column counts the fraction spent on actions other than the **final** winners. It is descriptive, since earlier winners can differ.

| Case | Global | Closed classes | Added after sweep ten | Final losers |
|---|---:|---:|---:|---:|
| Lake | .502 | .502 | .483 | .750 |
| Stock | .915 | .915 | .091 | .958 |
| Cycle | .000 | .639 | .000 | .958 |
| Ties | .000 | .000 | .000 | .969 |
| Outlier | .000 | .000 | .000 | .958 |
| Storage | .210 | .683 | .683 | .872 |
| Shuffled | .210 | .683 | .683 | .872 |
| Thin | .306 | .306 | .000 | .319 |
| Offset | .000 | .000 | .000 | .938 |
| Variable | .362 | .362 | .362 | .872 |
| Queue | .842 | .842 | .166 | .938 |
| Overhaul | .772 | .772 | .696 | .937 |
| Narrow | .585 | .585 | .585 | .857 |
| Sparse | .615 | .615 | .615 | .854 |

Cycle and Overhaul meet the triggers for partitions and repeated attempts in the [plan](plan.md). Use a streaming union of successor classes with closure on each join. Limit to at most one inspection of the outcome table. The first attempt uses ten accepted sweeps and the next ones double the depth until all multi-action states are proved or iteration finishes. Require more stochastic actions than states and the same memory ceiling as the [preceding revision](../default/revision/protocol.md). Skip the inspection if the last residual times the discount is already at most the tolerance. Any unproved row stays dense. Between attempts use full dense sweeps unless at least one action per state on average can be spared. These are cost choices only.

Use three inputs, seeds 1 through 3, in the 24-case clock with nine paired orders on HW4 to detect implementation costs, separate from the two confirmation panels. Keep one revision for a specific diagnosed problem. Examine the previous, dense and duplicate ratios as well as observed work. No change based on unseen families or confirmation timing.
