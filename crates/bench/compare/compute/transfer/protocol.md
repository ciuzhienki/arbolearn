# Can Several Skills Survive a Changing Opponent?

We test whether transferring several commands and learning how much recent evidence to trust improves mean return against a hidden guard. The [corridor study](../../../../../docs/performance/generalization/transfer-budget/slippery/adaptive/shift/refit/protocol.md) transferred one repeated action. The [two-stage game](../../../../../docs/performance/generalization/replication/allocation/multistage/protocol.md) kept the hidden law fixed. Here the learner observes local labels, sampled transitions, a public cue, and its own delayed reward. It never observes a physical key, the guard, a change point, a payoff table, or a transition probability.

## Histories and Correspondence

Each history contains 24 three-step attempts in one source graph. Keep eight demonstrations each from a noisy instructor, a reward learner, and uniform exploration. The instructor picks a lane uniformly and chooses its rewarding route with probability 0.90 in even histories or 0.35 in odd ones. Otherwise it chooses a route uniformly within the lane. The learner repeats its best plan by empirical success rate when positive, otherwise trying an unvisited plan. It breaks ties by local index. Charge every attempt including failures. A delivery fails independently with probability 0.15, allowing identical routes to earn +1 or −1. Misses score −1. Use Arbolearn's `Skills::discover` with two slots. Keep only commands that can run from reset to a terminal along the observed graph. Record empty libraries, the number of distinct routes, and the source outcomes by collector.

The binary tree has a root, two lanes, four gates, and five terminal labels. The four gates in lane order lead to pairs `AC`, `CD`, `BC`, and `DE`. Only A and B pay in training. Independently permute observations and each node's two action labels in source and target. Probe each of 14 edges seven times on each graph with resets to any live state. Sample flips independently at the same rate as in play. These 196 draws reveal successors and terminal flags. They omit all rewards and guard actions. At the last move, an action can flip. The source flip rate is zero. Use a fresh target permutation per history, shared across target laws.

Match routes by the incoming degree of each terminal, then by recursively sorting the two child signatures at each parent. Use the modal successor per edge. Abstain on incompatible graphs or equal child signatures. An empty skill library also gives no transfer. Keep every history. Test raw action strings under the new labels as a control. Only the evaluator can check correspondence against the hidden permutation. This assumes shared topology and a reset interface.

## Hidden Guard

At each stage a fair public cue highlights a root action. The guard privately protects the highlighted lane with probability `p`, otherwise the opposite lane. Choose a three-action string before observing the outcome. Deliveries pay +2 when free and −1 when guarded. A miss pays −2 and leaves the guard hidden. After delivery, the player can infer whether the cue was correct from its own choice and reward. Random tapes pair the cue, guard, and last-action flip by stage across every method.

Run 12 or 48 stages in thirds, resetting the predictor at the start of each tape. Use eight independent tapes per history and condition. Development and validation use a stationary guard at 0.75 and one reversal at (0.85, 0.15, 0.15), both with a flip rate of 0.05. The blind tests use the following opponents.

| Opponent | Guard Probabilities | Flip Rate | Deliveries |
|---|---|---:|---|
| Stable | 0.75 throughout | 0.05 | A and B |
| Drift | 0.90, 0.10, 0.70 | 0.13 | A and B |
| Shift | 0.65, 0.25, 0.85 | 0.09 | A and E |

Stable changes histories and seeds. Drift also changes the dynamics. Shift moves a delivery to a different route. No source demonstration contains the guard game. These are variants of one task family.

## Policies and Costs

Rank all eight strings at every stage. Predict a delivery from its empirical rate with two prior trials. The prior rate is half, or one for a transferred string. Add an exploration bonus of `c / sqrt(1 + attempts)` to the delivery estimate. Multiply the result by the expected improvement over missing, `4 - 3 * protection probability`. Prefer the lowest local string on ties. One target outcome updates only the chosen string unless pooling by terminal.

Estimate cue accuracy with one success and one failure plus the last 1, 4, or all revealed outcomes. The adaptive predictor mixes the same three estimates with weights proportional to their cumulative predictive likelihoods, starting equally. Update only on revealed outcomes. Every method scores eight plans and executes exactly three primitives per stage. The mixture makes three cue forecasts instead of one. Only a delivery updates them. No method uses model calls.

Share the 72 source and 196 probe steps across all policies for a given fit. This setup costs more than the longest target tape. Compare the following menus under each predictor and also report the steps needed in isolation.

- Primitive plans need no setup. The terminal control uses just 98 target probes. It shares counts and rewards between plans with the same final label under modal transitions.
- Raw transfer reuses strings from both slots, requiring 72 steps. All other menus require 268 steps and revert to primitive plans on failed correspondence.
- Match one slot, both slots from successes alone, or both slots from all paths. Call the last menu Full. Also try Full with equal prior rates of half and a preference for transferred strings on exact ties only.
- Direct transfer sets the prior rate from all source outcomes on the matched string. Add one prior success and one prior failure.

For each menu and horizon, select a fixed window and `c` in {0, 0.25, 1} by validation mean across both laws. Use the bonus selected for fixed Full in every adaptive menu to isolate menu effects. Resolve ties by shorter window then smaller bonus. Keep all 96 configurations. Keep development for implementation checks. Freeze the selection rule before validation.

## Freeze and Review

Use development seeds 6510000 through 6510015 and validation seeds 6520000 through 6520127. Freeze the protocol, collector, and reviewer before validation. Freeze validation choices before opening two panels of 256 new histories each. Generate a panel's first seed from its 32-byte local draw as the first seven bytes in big-endian order times 256. Increment by one per history. The local commitments are SHA-256 digests of the raw draws. There is no external custodian.

- A uses `c78a88c8891646cf299814b0dae544d6fd92dc519839348c0764477f52c2b690`.
- B uses `f5d598b80f4c82a2ce289c69c85c48d2a7ada5daa279a5d9447eba316902a50b`.

For each blind law and horizon compare adaptive Full with nine controls. Use the tuned fixed predictors on primitive plans, terminal pooling, direct transfer, and Full. Use the same adaptive predictor on primitive plans, terminal pooling, direct transfer, one slot, and Full with equal priors. Average return per stage over paired tapes within each history. Pool the 512 independent history differences for approximate two-sided normal intervals with Bonferroni correction over 54 comparisons at family error 0.05. Require positive lower bounds with nonzero variance and positive means on both panels.

Call a paired loss severe if it exceeds one point per stage averaged over eight tapes. Within each instructor quality use a one-sided exact binomial upper bound on this rate at error `0.05 / 108`. Require both bounds below 5% in every comparison before broader trials. Keep the methods experimental. Report paired history wins, ties, losses, worst losses, severe tapes, free deliveries, misses, each third, and failures to match. Treat other comparisons as descriptive. Reconstruct all scores and costs independently from saved action strings and seeded tapes. Verify the decisions of all configurations on the first tape of every condition.
