# Limit New Visits by Free Node Slots

## Hypothesis

In the [packet experiment](../protocol.md), a second visit sometimes broke an exact tie between visit counts on CartPole under the transition ceiling. The first available sibling could finish an extra cached path before another sibling asked for a new node and hit the ceiling. This hypothesis concerns ordering within a packet. Changing the number of model rows per call did not affect the outcome.

## Intervention

Apply just one change to the suggested per-tree limit. With an explicit node ceiling, compute the number of remaining slots by subtracting the number of stored nodes and flooring at zero. Include visits already in flight. Clamp the usual concurrency bound to the sum of these two counts, with a minimum of one. Leave the serial fast path for known endpoints intact. A tree full of nodes can still finish a cached path or stop on a request for another node.

Repeat the frozen packet panels. Use seeds 44,000,000 and 45,000,000 as a diagnostic replay. Run two new panels starting at 46,000,000 and 47,000,000 under both settings. Retain the ten arms, per-episode pairing, 32 lanes, observation and priority streams, and every other setting. No observations from the new panels may influence this change.

## Criteria

Require exact equality of uncapped arms, Serial, and Split between implementations. Require identical evidence between Wide and Limited within each implementation. The primary contrast is new Pair minus old Pair under the 32-transition ceiling. Record the contrast with Serial at the same ceiling, changes in the recurrent calls and the frequency of count tie breaks at matched prediction totals. Report Wide separately. Compare each panel by paired mean, standard error across eight block means, and counts of losing starts. Look for a change exceeding two standard errors on both new panels of a task. This describes the size of the change without controlling for multiple comparisons.

Do not infer a guarantee across games. If the two-request intervention helps, check for regressions in cached workloads before considering a change to the driver. The same cap can still leave earlier decisions sensitive to simultaneous routing.
