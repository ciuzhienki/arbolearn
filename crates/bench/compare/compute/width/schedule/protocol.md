# Can a Longer Halving Schedule Improve a Short Search?

## Hypotheses

In the [previous Othello study](../endgame/README.md), equal visits with a longer Sequential Halving schedule gained 0.00797 to 0.00970 in mean payoff over a schedule that ended at the visit limit. That observation came from a shared trajectory with intermediate pauses and a fixed collection order. Use new positions and time each search independently.

The primary question is **attribution**. Does declaring a longer horizon improve move quality at the same visit cap? A second question concerns practical savings. Can the longer schedule beat ordinary full search while using fewer visits? Assess timing and risk separately before claiming a useful replacement. No adaptive allocation, learned forecasts, or tuning enters this test.

For each baseline B of 32 and 64 visits, set S to 15B/16 and H to 3B/2. Keep H fixed when reducing the cap to S. Run four fresh searches per B on every root.

| Name | Declared Budget | Stop After | Purpose |
| --- | ---: | ---: | --- |
| Native | B | B | Ordinary full search |
| Short | S | S | Ordinary reduced search |
| Long | H | B | Change only the schedule |
| Trim | H | S | Reduce visits under that same schedule |

Compare Long with Native and Trim with Short to measure the schedule effect at each cap. Compare Trim with Native to test whether a gain survives a reduction in visits. The remaining differences are descriptive. A comparison of visits alone gives no assurance of equal computational cost.

## Positions and Search

Use two independent panels. Each contains 2,560 pools per Othello size, with nine and ten empty squares, and 1,024 pools of five by five Hex with nine empty squares. Each pool has eight independent games. Hex tests transfer to a different game and remains exploratory. Run Othello with nine empty squares, Othello with ten, and Hex in the first panel. Reverse this order in the second.

Commit the protocol, sources, worker digest, and digests of two new panel salts before either panel. Generate independent streams for drawing games, searching, and evaluating leaves. Exclude all previous endgame streams and reject collisions between streams. Use the same positions and all three streams across both budgets. Keep independently repeated board states and report their frequency. Report how many games have moves with different exact outcomes. Use a separate pilot for costs and variance only.

- Follow the [earlier Othello generator](../endgame/endgame.rs) from the opening through forced passes, drawing a new game after early endings or roots with fewer than two placements.
- Use [Hex](../../../../../../src/_testing/hex.rs) without a swap rule. Player zero connects top to bottom and moves first. Stop after 16 placements and resample any finished game.

In both games select an action by a fresh 64-bit word modulo the size of the legal list in board order. Retain positions even if every move has the same value. Compute all legal payoffs after the searches at each root. Check paths and every payoff independently. Use the mover's win, draw, and loss values of 1, 0, and -1 with optimal continuation.

Use uniform priors, zero noise, stable move order, 16 root candidates, Tracking in the graph, and standardized values. Use one random continuation per state, with the same game key and rollout seed across the eight trials. Keep proofs and disable stopping on a decided recommendation. Begin once and run `single_until` with packet size one to the stated cap, without earlier checkpoints. Read `played_action` after draining. Accept an earlier proof of the best move and let unused visits expire. Require a budget stop for ordinary searches and a pause for longer schedules unless solved.

## Execution and Clocks

Use one pinned CPU worker. Each pool is an independent order block. Permute the eight treatments with a separate random key per pool. In slot i, add i modulo eight to `0 1 7 2 6 3 5 4` before applying that permutation. Each treatment then runs once in each position and follows every other treatment once within a game across the pool. Retain warmup and outliers. Complete both panels before inspecting results. If interrupted without inspection, keep the failed attempt separately and take the first complete valid run of the same jobs.

Start a monotonic clock before setting up each new graph and evaluator. Record time through search, through the chosen move, and through disposal. Use the total for timing comparisons. Exclude drawing games, solving, exporting records, and independent checking. Report actual visits below the root, evaluation rows including the root, and rollout steps including passes. For comparable work require that all three observed totals on each panel are at most 102% of the control totals. If work exceeds this tolerance, report the result as a joint change in schedule and computational work. Savings against Native also require strictly fewer actual visits on each panel. Report the fraction saved.

Let R be the ratio of total candidate time to total control time. Use paired pool totals X and Y. Form residuals `X - R Y` and center separately within each panel. As in the [earlier timing study](../clock/protocol.md), estimate the variance of the sum by adding panel estimates. Within m pools, multiply the sum of squares plus twice the weighted sum of lagged products by `m / (m - 1)`. Use Bartlett weights `1 - h / (L + 1)` through lag L of four consecutive pools. Divide the square root by total candidate time for the approximate standard error of log R. Convert the two-sided normal interval back to ratios with Bonferroni correction across 18 timing ratios at family level 0.05. Report sensitivity at lags zero and sixteen. Require a nonzero variance, upper limits below one at all three lags, and a smaller observed total time on each panel to claim a speed advantage. Slower drift and shared machine load can still affect these estimates.

## Inference and Limits

Average paired payoff gains within each pool, then combine both panels per game size and B. Regret is best payoff minus chosen payoff. Use [paired Student tests](../inference.py) with two-sided Holm correction at 0.05 over 18 comparisons, including Hex. Report marginal 95% intervals. Require a corrected probability below 0.05 and a positive gain on each panel. A constant difference gives no evidence of an advantage. Report conclusions per comparison. To credit a schedule effect at both caps require both comparisons against the corresponding ordinary search to pass.

Retain the [earlier safeguard](../endgame/protocol.md#accounting-and-evidence). Count individual changes from a winning move to a losing move and the reverse. Flag a severe loss pool only for a change from win to loss in at least one of its eight games. Count pools with reverse recoveries separately. Report both individual rates. With independent games of identical risk, 5% per pool corresponds to about 0.639% per game. Report the worst loss. Require the one-sided exact binomial upper bound for the loss event below 5%, using a separate Bonferroni family of 18 at level 0.05. This allows at most 213 affected Othello pools out of 5,120 or 75 Hex pools out of 2,048. Gains cannot offset this event. To support replacement by Trim require the gain against Native, the work and savings conditions, the speed advantage, and the safeguard. These tests do not change any default.

The earlier Othello pool differences between the two full searches had sample standard deviations of 0.132 to 0.147. At the first Holm threshold, 5,120 pools give approximate 80% power for an individual gain of 0.00706 to 0.00789. At true severe pool risk of 4%, the chance of passing the risk check alone is about 73% for Othello and 24% for Hex. Power for Trim against Native, timing, and joint decisions is unknown. Failure to pass any check alone does not establish the opposite claim.
