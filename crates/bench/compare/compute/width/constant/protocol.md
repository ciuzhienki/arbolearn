# Does an Exact Tie Cost More?

## Hypothesis and Limits

A weighted arithmetic mean of identical finite observations must return that same observation. Rounding a sum and its reciprocal separately can break this invariant. In an elimination round one bit can decide whether a better continuation receives any more visits. This problem also occurs when a shared edge sometimes ends the game and sometimes reaches a child. Different players can have different returns on the same edge while one player's return stays constant.

The [change](candidate.patch) keeps the original summation for varying coordinates. If a decision's rounded mean differs from a nonzero evaluation, it checks all visited values for that player. A path remembers nonzero coordinates that agree after the first difference in a vector, sharing storage with the existing recovery for overflowing sums. No player receives another player's weight. No tuning parameter, tolerance, or extra model evaluation enters the rule. This protects the input to a mean. It does not undo rounding in a reward, a discount, a chance probability, or a value transform.

Earlier constructed examples and informal local checks motivated this study. They cannot estimate the frequency of wrong decisions in play. Freeze the drivers, production patch, seeds, and analysis below before either timed comparison. The purpose is to rule out an expensive correction in the usual search. This is a numerical regression and cost check. It cannot establish better general play.

## Matched Cases

Build both production libraries as in [build.py](build.py). Link them into one optimized executable. Pin it to one allowed logical CPU on each of Linux x86-64 and Linux AArch64. Use exactly the 16 blocks in [the plan](plan.py), in order, on both hosts. The first eight big-endian bytes of SHA-256 of the ASCII text `arbolearn/constant/1/i` give the seed for block i. Index i runs from 0 to 15 in decimal without leading zeros. Give each block a self-comparison of the reference and a comparison of the change with the reference. Alternate which comparison runs first. Replace a whole run only on a transfer or execution failure, retaining every returned observation.

Use six games in each of four primary cases. Run Othello and five-by-five Hex, first at eight visits per decision, then at 32. Keep the [opening study](../opening/games.md) uniform prior, zero prediction, serial requests, full games, and both players using the same engine. Record every move, the final value, model rows, visits, and graph nodes. Check repeatability, action legality, and terminal values. Count all differences between versions and between machines. Investigate each difference in play.

Two diagnostics use the same seeds for 192 single-root searches each per block. Use 16 actions, 32 visits, a scalar payment, and then a vector with a second player whose return is always 0.3. The supplied root predicts zero for the mover. Each transition pays half its value and discounts the terminal value by half. Require identical decisions, mover values, and work across the two versions and dimensions. Count deviations in the other coordinate. The changed version must preserve 0.3 exactly. Neither diagnostic exercises the allocation of extra path storage. Test the path cases separately.

## Cost Rule

Within each block, use the [collector](collector.rs) to randomize case order and select ABBA or BAAB. First warm each implementation once on its first seed. Sum the two windows for each implementation. Time the complete decisions including search construction, move recording, and release. Exclude seed preparation, buffer allocation, verification, and file output. Retain all times. Require the same decisions and work in both repeats of each implementation, including the first warm result. All reference results in the self-comparison must match the reference in the paired test.

Within each block take the arithmetic mean of the four log time ratios, changed over reference. Report the exponential of the median and of the fourth and thirteenth ordered log values. With 16 independent continuous blocks these limits cover a population median with probability 97.87%. The union bound gives at least 95% over both primary architectures under these assumptions. Shared machine load can violate independence. Report each case and the self-comparison separately. Never subtract the self-comparison.

Accept the cost for the measured workloads if both upper limits are at most 1.05, each primary median is at most 1.08, and both aggregate self-comparison medians fall within 3% of one. These are practical limits on regression for a correctness change. Investigate an inconclusive result separately from a measured regression. Check the two payment diagnostics for overhead exceeding 10% and report it even on a primary pass. No timing claim extends to neural evaluators, many players, or heavy path sharing.
