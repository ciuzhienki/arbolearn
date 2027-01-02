# Equal Priors in Othello Endgames

Freeze this protocol before the first search. Test the effect of `Config::shuffle_equal_priors` on the quality of one decision.

## Positions and Paired Searches

Start [random lines](../../src/positions.rs) at consecutive indices from zero with seed 37,841,000. Keep the first 512 distinct positions with ten empty squares, at least two legal placements, and at least two different [exact move values](../../src/othello/solver.rs). Discard early finishes, forced turns, duplicates, and positions where every move has the same result. Identify a position by both disc planes, player, and pass count. Keep positions with multiple equally good moves. This sample measures decisions where a mistake can change the outcome.

Use four repeats per position. Draw one search seed and one leaf seed per repeat, in that order, from `Rng::new(37_842_000)` in position order. Reuse the pair at 32 and 128 visits. For each budget start two fresh searches differing only in the flag. Use uniform priors in increasing square order, zero root noise, default sequential halving and tracking, one visit per packet, and the game's normal proof bounds. The flag permutes ties at every new decision, including the root. Check both legal sets against the solver.

Estimate each leaf by one random game to the end. Derive its stream from the leaf seed and the entire board key, so a different arrival order leaves its prediction unchanged. Keep all eight paired rows per position, including unchanged orders, early proofs, and regressions. Record errors and fail the run if any pair is incomplete.

## Comparisons

Regret is the best exact result minus the played result for the mover on the −1, 0, +1 scale. The primary contrast at each budget is shuffled minus stable regret. Average the four paired differences within each position. Report the mean of those 512 averages. Their sample standard deviation divided by √512 gives the paired standard error. Use the same pairing for optimal hits, completed visits, evaluations, rollout moves including passes, and graph nodes. Count improvements and regressions both per repeat and after averaging within position.

Treat a mean regret change beyond two paired standard errors in either direction as a descriptive signal at that budget. Retain both budgets. No combined test or claim about full games, other priors, or elapsed time follows from this screen.
