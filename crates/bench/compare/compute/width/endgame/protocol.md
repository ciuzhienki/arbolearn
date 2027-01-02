# Which Othello Positions Need More Visits?

## Question and Sample

Can uncertainty during a short search identify which of eight independent Othello positions will benefit from further visits? The unit of allocation and inference is one pool of eight games. Each game has its own search graph. The pool has a common number of empty squares. Use the same games and random streams at budgets B of 32 and 64 visits per game.

Play uniformly from the usual start with the [comparison rules](../../../src/othello.rs), including forced passes. Draw a fresh line if play ends early or the root has fewer than two legal placements. Reject the run on a repeated root or reused line seed. Retain roots where every move has the same exact outcome. Keep all paths, with squares numbered 0 through 63 in row order and 64 for a pass.

Use 128 development pools and 128 validation pools with eight empty squares. Test transfer to nine and ten empty squares separately. For **each** test size use two independent blind panels of 2,048 pools each. Before development, commit the protocol, sources, executables, and digests of four independent panel salts. Draw a separate stream per game and purpose from the salt, empty count, pool, and slot. A pilot with unrelated seeds estimates variance and cost only.

## Search and Allocation

Use uniform priors, zero root noise, stable move order, Sequential Halving with 16 candidates, Tracking inside the graph, and the standardized value transform. Keep graph sharing and proof bounds. Disable stopping on an unchanged recommendation. Each evaluated state gets one uniform random game to the end. As in [the move order study](../../../examples/decision_order.rs), mix the state key into the game's private rollout seed so that evaluation order cannot change a prediction. Reuse the same search and rollout seeds across methods.

Begin one search per game with horizon H equal to 3B/2. Use `single_until` with packet size one. Pause at B/4, B/2, B, and H cumulative visits below the root. Read each drained outcome after the driver returns. Keep the graph, evaluator, and halving schedule intact. No policy sees a later snapshot when allocating.

Give all eight games B/2. Among unfinished games, give four an additional B, or give all unfinished games that amount if fewer than four remain. Use this fixed priority order.

1. First take roots with unvisited legal moves at B/2. Count a move with no value as unvisited. The cap covers all placements here. Keep this rule as a fallback and count how often it applies.
2. Within each group, prioritize roots whose `played_action` changed between B/4 and B/2.
3. Prefer the smaller difference between the two highest visited move values at B/2, in the mover's coordinates. Round values to the nearest millionth, with half steps away from zero, before subtraction. Fewer than two estimates give a missing gap, which has priority over any measured gap.
4. Break remaining ties by earlier slot in the pool.

Compare this rule to five policies. Preserve the full family even if two controls coincide.

- **Shuffle** permutes the same number of long assignments uniformly among unfinished games using an independent ordering.
- **Legal** gives the same quota to roots with the most legal moves, breaking ties by earlier slot.
- **Equal** reads each H search at B. This isolates moving visits under a common schedule.
- **Native** starts each game with budget B and the default width of 16. Halving quotas depend on the declared budget, so an H prefix cannot replace this control.
- **Tuned** also starts with B. For each budget rank widths 2, 4, 6, and 16 by mean exact regret on development. Select between the top two by validation regret. Favor the wider cap on either tie. Freeze both choices and the development and validation records before opening either blind panel. Smaller caps retain the first legal moves in board order.

Use `played_action` throughout. A solved root has a proved best decision. Carry forward its action and cumulative costs unchanged. All unused visits expire, including any unassigned surplus and visits left after a later proof. No policy borrows future savings. Allow an unfinished intermediate snapshot and a budget stop at the declared horizon. Reject other stops, missing actions, or inconsistent visit counts.

## Accounting and Evidence

Report cumulative visits, evaluation rows including the root, and rollout steps including passes. A policy pays once for the chosen endpoint, including its prefix. Charge the actual collection for extending all H trajectories and searching distinct native schedules. On development and validation run only the four native caps. On each blind panel run H and the two frozen native controls. Share native runs whose caps admit the same actions. Measure generation, offline solution, and each increment of search separately. Include setup and recommendation in search time. Exclude file operations, data export, offline allocation, and verification. Times reconstructed from shared increments are estimates for separate policies. They do not measure deployment latency.

After search, score each legal move once with [the exact solver](../../../src/othello/solver.rs). Independently replay every path and verify every move label with a second solver. With optimal continuation, a win pays 1, a draw 0, and a loss -1 for the mover. Regret is best payoff minus chosen payoff. Report mean payoff, optimal frequency, proofs, move coverage, and counts of better, tied, and worse choices.

Average control regret minus proposed regret over each pool. Combine the two panels within each empty count and budget. Use [paired Student tests](../inference.py) with marginal 95% intervals and two-sided Holm correction at 0.05 over 20 comparisons. Assign probability one to a constant sample. Require a corrected probability below 0.05 and a positive mean gain on each panel. For a matched cost claim also require that each of the three work totals exceed its control by at most 2% on each panel. This practical tolerance applies to observed counts only.

Count a severe loss when the control preserves a win and the proposal chooses a losing move. Any such change flags the entire pool. Treat a probability of 5% or higher as unacceptable. As a separate safeguard require the one-sided [exact binomial upper bound](../benefit/evidence.py) below 5%, using Bonferroni correction over the 20 comparisons at a family level of 0.05. Report the worst regression and count reversals in both directions. A setting passes only if all five comparisons meet the gain, cost, and risk requirements. A positive result on one setting gives no guarantee on other games or budgets.

## Sensitivity

A separate pilot used 32 pools per size at eight through ten empty squares. At nine and ten, the paired pool standard deviations ranged from 0.0806 to 0.2093, with median 0.1547 across both budgets and the seven distinct possible controls. To detect a gain near 0.01 at that median, increase the original plan of 1,024 pools per panel to 2,048 before opening development. With 4,096 pools per comparison the normal approximation at the first Holm threshold gives about 80% power for a gain of 0.00934 at the median, ranging from 0.00486 to 0.01264 across the pilot deviations. This calculation covers one test alone.

The risk safeguard permits at most 166 affected pools in 4,096. The exact probability of passing that check alone is about 58.9% at true pool risk 4% and 8.8% at 4.5%. Failure to clear the safeguard does not establish risk above the threshold. Even zero events would give a simultaneous upper limit near 0.146%. These probabilities concern a pool, with dependence allowed among its games.
