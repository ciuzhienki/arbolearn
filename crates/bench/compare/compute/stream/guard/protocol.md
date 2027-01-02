# Test a Fallback for a Last-Step Reset

The [earlier diagnosis](../../../../measurements/samples.md) (`../checks/resets.tsv`) found a concentration of severe losses when the last read reset a stability window. This suggested one new rule. The earlier groups depend on training outcomes. A new test must use unconditional paired comparisons on new trajectories.

## Single Intervention

Start with the [CPU study](../protocol.md). Keep Huber alone and the same three tasks, replay sizes, optimizer, target period of 28, and horizons of 768 and 1,536 updates. Keep the same early checkpoints, nine equally spaced reads from one third of each horizon through the last update, and first legal maximum. Use the [integer predicate](../sensitivity.md) in every stability schedule. On the third and later reads, reset when the current number of reversed action pairs strictly exceeds the previous mean count. Retain the whole change history across resets.

Maintain both the ordinary stable window and a uniform average of all nine reads. Choose uniform if and only if the stable window contains only the last read. Otherwise choose the stable window. Use no minimum length parameter or other contingency. The decision uses probe rankings alone. True task probabilities and rewards enter offline scoring only, apart from the learner's sampled transitions.

## Comparisons and Selection

Use four new panels with distinct replay and initialization bases [committed locally](commitment.sha256) before development. Use disjoint blocks of 10,000 outside the previous study's blocks, adding offsets starting at one. Reserve 96 seeds for development, 96 for validation, and two blind panels of 512 each. Keep each adjacent pair of seeds together within each task and panel. Share training histories and short prefixes.

Compare the protected readout to five controls per task and horizon.

- Tune one fixed readout over all individual checkpoints and eight fixed means. These are the uniform mean, exponential averages with incoming fractions 1/8, 1/4, and 1/2, and averages over the last two, three, five, and seven reads.
- Tune a second fixed readout over the seven exponential and late averages alone.
- Always take the uniform mean.
- Always use the unprotected stability window.
- Apply the paired trajectory's complete protected schedule to the current trajectory's own parameters. This preserves the distribution of final coefficients. Exchange both the reset decisions and the fallback.

For each tuned control take the best two development means and keep the better validation mean. At each choice treat scores within `1e-10` of the remaining maximum as tied. Prefer later checkpoints, then the means in the order above. Freeze those choices and the analysis before running either blind panel. Check only execution status, counts, and costs until both finish. Report failures. If a change to a frozen numerical rule becomes necessary, start a separate study with new seeds.

## Outcomes and Inference

Score each policy by exact expected return over 256 discounted steps from each live state with discount 0.95. Average uniformly over live starts. Compare protected minus control on every seed. Treat differences up to `1e-10` in magnitude as zero throughout. Require evidence against both the unprotected rule and the fixed alternatives to pursue the fallback. Also test whether using the current trajectory beats exchanging schedules. All 30 contrasts count even if references coincide.

Average adjacent differences within each panel before inference. This gives 512 independent clusters of two fits. Use two-sided Student intervals with 511 degrees of freedom and tails of `0.05 / 60`. Cross-check with 200,000 common bootstrap draws of 512 whole clusters, using the [previous generator](../intervals.py) and the empirical percentiles at the same tails. Require nonzero standard error and positive means in both panels and both lower bounds above zero for a gain. Report a supported loss symmetrically. Other results can be inconclusive. The procedures remain approximate, particularly for sparse events.

Count severe losses exceeding 1 on cliff or inventory and 0.05 on lake. Form an exact one-sided binomial upper bound with tail `0.05 / 30` on the probability that either partner loses severely. Require this below 5% for every contrast as well as gains on all 30 for a positive recommendation. The two interval families each have a separate error budget. A single test has roughly 80% power at a difference of 0.178 cluster standard deviations under a normal approximation. Eleven affected clusters pass the risk threshold, twelve do not. At 1.5% true cluster risk the single-test chance to clear it is about 91%. Neither calculation gives joint power across all cells.

Report wins, ties, losses, worst loss and location, severe counts, and the mean of the worst 5% of differences, using the lowest 52 of 1,024. Also report reset return, action regret, concordance, optimal-action fraction, absolute gap error, and late training loss. The split into forecasts that used the fallback and those that did not is descriptive. Report both groups alongside unconditional effects.

## Cost and Scope

Use the same replay and all scheduled probes for every control. Charge the collection's additional model calls, the two calibration panels, and the partner dependency. The fallback selects an already evaluated model. For independent use, count probes and extra retained model and probe bytes separately from single-state inference. A fixed checkpoint can stop at its selected update. A deployed fallback needs two accumulators and one inference model. Include wall and CPU times. No speed claim, new task, or change in public defaults follows from this test.
