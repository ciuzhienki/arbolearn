# Independent confirmation of permanent screening

Fix the examples and tests before inspecting the candidate's timings or opening this panel to its implementer. The [plan](../plan.md) and [proof](../proof.md) concern a certificate for a single action over many synchronous updates. The two new applications exercise the assumptions about successor classes and changes in the best action. Both are simulated decisions. Their parameters come from this design. Keep the main confirmation and this panel separate.

## Draw and order

The SHA-256 digest of one new 32-byte draw is `d859bce51637b67d3dc855a659485f02ed403ee8263b937d19b3e139be1f4541`. Encode the opening as 64 hexadecimal characters. Hash the decoded bytes followed by the ASCII bytes of `permanent/INDEX`, with unpadded decimal indices 0 through 39. Interpret the first eight digest bytes as a little-endian unsigned integer. Require distinct seeds within this panel and across the two earlier independent panels. Both hosts use the same groups. There is no external custodian.

Use the permutation at zero-based index seed modulo 40320 in lexicographic order with respect to the list radio, route, margin, locate, three, edge, vent, lease. Restart SplitMix64 from the group seed for each model. Take independent successive words for each specified draw. Integer draws from zero through k−1 use the remainder modulo k. All indices below start at zero.

Retain [radio, route and margin](../../default/blind/protocol.md), [locate and three](../../default/blind/revision/protocol.md) and [edge](../../default/blind/revision/amendment.md) with their previous model definitions, horizons, tolerances and numerical checks. Only radio among these six uses a discount below one. The five undiscounted tasks still count in every safety check. They can detect overhead on a path where a permanent certificate would be ineligible.

## Greenhouse ventilation

In vent, a greenhouse chooses one of six fan levels to control heat. A day has four shifts. The 32 states have indices 8h + j for shift h and heat bin j from 0 through 7. Start at state zero. Each shift has a fixed operating cost in ticks from the list [24, 144, 88, 40]. In shift order, draw its heat gain as the corresponding entry of [0, 3, 1, 0] plus a bit, its price per fan level from 3 through 10, then a downward and an upward probability independently from 1 through 3 eighths.

Action a from 0 through 5 gives center j + gain − a. Store outcomes in order of shocks −1, 0, 1. Use the downward probability, the remaining probability and the upward probability. Add the shock to the center and clamp to [0, 7] to obtain bin k. Keep coincident outcomes. Advance the shift by one modulo four. Reward is the negative of the fixed cost plus the fan price times a plus 4(k−3)², all in ticks of 1/32. Use γ = 15/16, tolerance 2⁻³⁰ and limit 448.

Every action in a shift sends all its outcomes to the same next shift. This gives a valid four-class partition even when the heat distribution depends on the action. The shift costs vary together across every heat bin. Report the global and maximum within-shift spans of the check increments at the input after ten accepted sweeps.

Require convergence. Solve the final chosen policy's discounted equations over the rationals. Let e be its maximum nonnegative Bellman improvement over all alternatives. Require the largest absolute difference of the returned continuation from that rational solution plus 16e to be at most 2⁻²². This bounds the absolute error against the optimum by contraction. Record e even when it vanishes. The separate binary64 replay must agree on every final action and output bit.

## Seasonal payment contracts

In lease, a customer learns a broker's offer, selects a probability of the first payment being high, then receives alternating high and low payments for the remainder of the contract. The premium prices the starting phase at its infinite discounted advantage. A finite number of payments breaks the indifference in a direction that changes with the horizon.

Use 41 states and six slots. Begin in state zero. Its sole legal action, zero, costs 1/8 and draws one of 32 brokers uniformly in index order. Broker i is at state 1 + i and represents sector i modulo four. Each sector g has two states 33 + 2g and 34 + 2g for the high and low phases respectively. They pay their current amount and switch to the other phase with certainty on action zero. All other slots there and at the start are empty.

Set γ = 15/16. In sector order draw a low payment b from 3 through 3 + 7/8 in eighths and a scale x from 1 through 1 + 7/8 in eighths. The high payment is b + (1 + γ)x. Then in broker order draw a base fee f from 1 through 16 units of 1/64 and a rotation r from 0 through 5. Each legal choice a from 0 through 5 pays −f − γpx and enters the high phase with probability p = (1 + ((a+r) modulo 6))/8, then the low phase with probability 1−p. Store high first. Use tolerance zero and limit H = 127 + (seed modulo 2).

With t payments remaining the two phase values differ by x(1−(−γ)ᵗ). The score difference for probabilities p and q at that input is −γ(p−q)x(−γ)ᵗ. Require every broker to choose the smallest probability for even t and the largest for odd t at **every** check from 0 through H. This includes 32H changes of the preferred offer. Require H accepted sweeps and a positive residual. Evaluate the finite discounted streams independently using rational geometric sums. Require maximum absolute errors at most 2⁻³⁴ for the returned values and residual. Check both parities in the panel. The finite payment horizon is part of the task.

## Measurement

Use the previous [paired design](../../default/blind/revision/protocol.md) on a pinned CPU on each of HW1 and HW4. Limit wall time to 120 seconds per host excluding compilation and postprocessing. Record process CPU time and peak RSS separately. A diagnosed execution failure allows one complete rerun. A timeout is incomplete. Preserve all observations. No timing-based repeats or exclusions.

Warm each arm once. A and E call the candidate's dense method, B its default, C its explicit screening method and D the previous production default. At repetition j from 0 through 8 use order (group + j) modulo five from ABECD, BCADE, CDBEA, DECAB and EADBC, then its reverse. Record all 90 elapsed intervals on each of 320 rows per host. Each interval includes the complete solve, identical bitwise checks and destruction. Exclude model construction, oracle, warming and output. Verify both full input tables and every result against a synchronous oracle using the public scorer. Rebuild every table and solve independently in Python. Check actions, continuation bits, residual bits, accepted sweep counts and model fingerprints across both hosts.

Keep the previous driver's untimed input and error checks. After the timed rows use the smallest seed to compare all arms with the oracle on lease at limits 10, 11, 12, 19, 20, 21, 39, 40, 41, 79, 80, 81, 126, 127 and 128. Also require a discounted tie reopening the earlier negative zero action at input 14 and a losing discounted score overflowing at input 12. Any failed check rejects the candidate.

## Decisions

Within each order pair add both durations for each arm. Compute 2B/(A+E), B/D, B/C and E/A. Each group supplies the median of nine paired ratios for each contrast. Use the median and ranks 10 and 31 across forty groups. Under stable independent groups the binomial union bound over 64 two-sided intervals is below 0.043492. Serial dependence can weaken the coverage. Measurements within a group and reuse of seeds across families or hosts add no independent groups. Report chronological ten-group medians, duplicate intervals excluding one, counts and maxima at or above 1.10 by group, order pair and individual order. Preserve the rows for every interval.

Require upper endpoints at most 1.10 for both 2B/(A+E) and B/D in every family on each host. For B/D at or above 1.10 require fewer than ten groups among the original five families, fewer than twelve among the original six and fewer than sixteen among all eight per host. Keep the earlier application requirement. On both hosts at least one common application among radio, route and locate must have upper endpoints below 0.90 and all four chronological block medians below one for both comparisons, with the E/A interval containing one. Report vent and lease individually under the same criteria. Neither can rescue a failed earlier requirement. A failure leaves permanent screening out of the default.
