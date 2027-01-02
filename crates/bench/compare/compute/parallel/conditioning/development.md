# Improve One Bounded Payoff

## First Screen

Keep the [four scored draws](../gradients/README.md) and their entire paid set fixed. Change only the additional scalar. Compare squared errors against the full posterior expectation of the raw score. All expectations condition on fixed prior weights and replies. Precision, query count, and action distribution must be preserved.

Use only the 48 old validation positions. Replay 128 independent packets per position using the original generator and the SHA-256 digest of the ASCII string `envelope-value-dev-1` followed by the validation key. Call the original planner and evaluator once each, in that order. Score every estimator on exactly that packet. Do not discard long lists, repeats, or extreme scores. Report the mean of the 48 position risks, the worst absolute error, the number of estimates outside the observed range, and the number of positions beating the original anchor. Use a tolerance of 10⁻¹¹ in the range checks. No blind inference.

Keep the original ticket estimator, imputation from the paid union, and signed correction as controls. The primary comparator is the anchor with pilot hits and ticket order integrated. Compare three ways of processing the same observations.

1. Average over the cuts within pairs or average over all cuts and origins on a circle. These are conditional expectations of the anchor. Keep all four actions in their original order. Full averaging given the counts alone is an exponential reference.
2. Balance the last and earlier releases of each outside ticket against the pilot mean. Limit the control before computing the contributions so that every payoff stays in the global score range. A payoff may leave the paid interval.
3. After a first outside action, move its reply to the pilot for the suffix. Evaluate in the original order and after averaging cyclic rotations and their reversals within each list.

A mean risk reduction of at least 10% against the original anchor, with a strict win at half or more positions, warrants further investigation. Prefer a proof of improvement when costs and errors are close. A narrowly missed threshold limits this implementation. Neither a development pass nor an arbitrarily small strict inequality implies a change to the search library. Freeze a separate test before any fresh collection.
