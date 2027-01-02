# Does a Smaller Backup Correction Call for a Weaker Prior?

Freeze this single candidate before collecting results. The [readout study](protocol.md) motivated the question. All six of its panels, including the four selected Cliff examples, count only as diagnostics. Repeat the panels starting at 31834000, 31835000, 31843000, 31844000, 31845000, and 31846000. Reserve 31849000 and 31850000 for two new panels of 256 consecutive fits per task on Lake, Cliff, and Contracts. Keep the original calibration, training, 128 visits per nontrivial root, and zero root noise. Each fit is a paired observation.

## Measure the Correction on One Fitted Tree

The calibrated prior and the first action estimate F both use the fitted dynamics and the same critic. Applying a lambda backup to the original child prediction reproduces the ordinary one-step estimate. A later correction can shrink while the initial residuals stay similar. The correction measures sensitivity to the backup. It does not measure independent prediction error, missing outcomes, or prior reliability.

Take the current action values M and the actual play multiplier from a completed mixed tree. During inspection replay ordinary and mixed rewards and discounts together on that very tree. Keep its predictions, chance probabilities, and visits. Check the mixed replay against every stored action value within 1e−9. Call the ordinary replay A*. Never substitute values from the ordinary pilot. For F apply the root transition to the child's initial evaluation, retaining the afterstate expectation at chance and the true payoff at termination. Check that applying the mixed transition gives the same first estimate within 1e−9.

For each root use the actions tied for most visits. Let D(X) be the population standard deviation of X − F across those actions. This removes any correction shared by all leaders. Set r to the smaller of one and D(M) / D(A*). With one leader or a zero denominator use one. The candidate MD maximizes `scale × M + r × ln(prior)` among the leaders. Preserve stored edge order on ties and the actual play MP when r equals one. Require positive priors and complete action coverage. No truth labels, fitted thresholds, or additional model predictions enter this decision. Do not adjust allocation or training targets.

## Evaluate Every Fit

Keep AP from the ordinary pilot. On the mixed tree retain MP, MD, greedy M over all actions (MQ), greedy M among leaders (MV), and greedy A* over all actions (MA). For greedy controls use the lowest action ID within 1e−9 of the maximum. Compare every overlapping complete action string and reset return with the [previous readouts](../../../../../../docs/performance/returns/search-plan/readout/README.md) and [crossover](../cross/protocol.md). Check recurrent work and all previously recorded mixture weights. Count the edges traversed for replay separately. Retain the leaders' evidence for every changed decision and every root of the four earlier Cliff examples.

Use true expected returns over 512 decisions from reset with discount 0.9. Check every return independently. Report differences on each task and panel, sample standard errors of paired differences, gains and losses beyond 1e−9, mean shortfall including zeros, and every losing seed. Count both avoided and newly introduced losses against AP. Keep changes at unreachable states.

Use the same descriptive replacement screen as before. In each of the six new comparisons the mean of MD − MP must be at least −2 paired standard errors. Both the frequency of MD losses against AP and the mean of `max(0, AP − MD)` must be at most their MP counterparts. Passing cannot establish population safety or justify replacing ordinary search.
