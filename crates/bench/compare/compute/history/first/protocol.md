# Choosing a First Policy

## Scope

Can one fixed, small learner earn an independent confirmation study when no policy is in service? The [retrospective replacement test](../fitted/README.md) remains closed. Do not train or time H14. No result can change a default, qualify a policy for serving, or authorize replacing an existing policy. This is a new screen with a single decision rule for six fixed methods.

The earlier [linear screen](../lspi/protocol.md) supplied the shared fitted Q rule and two tasks. We knew the past results and checked the new laws analytically before registration. Freeze this protocol and two fresh seed commitments before sampling. Freeze the executable inputs, tests, and reader before the first registered draw. Process both blocks without reviewing outcomes. Seal their files before inspecting rewards. No tuning, extra draws, adaptive routing, or second attempt.

## Environment

Reuse Recovery and Throughput exactly as [defined previously](../lspi/protocol.md#matched-histories). Add Buffer, where current payments are deterministic and actions change the probability of having stock next period. Each task has three stages t from zero, binary condition s, three legal actions, discount 0.95, and a fixed coordinate x throughout an episode. An outcome y is one with probability p. The next condition is y. After stage two the episode ends.

| Buffer Action | 100p | Reward in Cents |
| --- | --- | --- |
| 0 Sell | 6 + 12s | s(12 + 18t) − 24(1 − s) |
| 1 Hold | 8 + 68s + 12x | 2s |
| 2 Buy | 55 + 15s + 25x | −9 − 10s |

Only the generator and evaluator use these laws. Training uses source dynamics. Score the same deployed policy at source and under a change that independently flips y with probability 0.10, so the new probability is 0.10 + 0.80p. The changed outcome determines both reward and successor where applicable. Give the learner no notice or new data. This tests one kind of change.

Evaluate at x = (2k + 1) / 16 for k = 0 through 7. No current or successor training state can reach these coordinates. Use exact expected discounted return R over the 16 equally weighted stage-zero starts. Also report the mean over all 48 starts, the largest loss to optimal play at any stage-zero start, and optimal action hits over the 48 states. Use backward induction and verify forward occupancy to 1e−10. Let G be optimal minus uniform legal return for each task and dynamics. Define Z = (R − uniform) / G. High regret means optimal return minus R is at least G / 2. Also report regret frequencies at 0.025 and 0.05 in original units.

## Observations

Two independent blocks A and B each contain 80 histories per task. Use a fresh root of 64 lowercase hexadecimal characters followed by a line feed per block. Reuse the [unbiased generator](../lspi/collect.py) with prefix `first-policy/1/{root}/{task}/{i}/`, excluding the line feed, lowercase task, and local index i from 0 to 79. Use its layout, mask, and draw streams and omit the stop stream. For each i, combine the three independent task histories into a triplet.

Choose 1 or 7 with equal probability. Add the result to the list 0, 2, 6, 8. Sort the five anchors and divide by eight. Each stage and condition has a fresh permutation of anchors and of actions. In anchor permutation position j give the state actions at positions j and j + 1 modulo three of that action permutation. The primary log shows only the first action for 256 sweeps. The wider log alternates both actions for 128 observations each. Share the first 128 draws of the first action across logs. Each sweep visits 30 states. Give the fits only anchors and cumulative observed counts, rewards in cents, and counts of live successors in condition one. Stop once at sweep 256. All actions remain legal. Neither laws nor test positions enter fitting.

## Six Fixed Methods

Use binary64, actual maxima for backups, and the lowest action within 1e−10 of the maximum for decisions. Retain the [original numerical gates](../lspi/protocol.md#readouts). Fit once per log. The resulting model must handle new coordinates.

1. **FQI** uses the original [worker](../lspi/worker.rs). For each action use (1, X, S, T, XS, XT) with X = 2x − 1, S = 2s − 1, and T = t − 1. Add the unit penalty to the cumulative Gram matrix including intercepts. Start at zero, reuse a single factorization through eight simultaneous fitted Q iterations, and deploy the last coefficients without clipping.
2. **Local** completes reward and successor means by linear interpolation between donors for each stage, condition, and action. Hold donor endpoints constant. Plan backward on the five anchors and interpolate the resulting Q values at a new coordinate.
3. **ModelLocal** interpolates those empirical reward and successor means first and plans backward directly at each new coordinate.
4. **Quadratic** projects the five Local values for each stage, condition, and action onto 1, x, and x² by unweighted least squares. Use that polynomial at a new coordinate.
5. **Pooled** plans from counts pooled over all coordinates by stage, condition, and action.
6. **LinearModel** fits reward and probability separately with the FQI features and unit penalty on cumulative sums. Use all rewards and only live transitions for the successor regression. Project probabilities onto [0, 1]. Plan backward at each new position. A model holds 36 coefficients.

Reconstruct both masks and sampled counts independently. Check the fitting equations and scores by 44-digit arithmetic to 1e−8 and require identical greedy decisions, including all eight FQI rounds on the anchors. Stop on any failure. Account for sample reuse, solves, and model storage. Time the collection pipeline solely to account for resources.

## Distribution and Paired Checks

In every task, coverage, and deployment cell retain each method's mean R, standard error, two block means, worst history, and mean of its own bottom tenth. Take 16 histories of mass, sharing any boundary weight equally among ties. Also report each block's bottom eight. Tails measure variation over possible training logs. One history already integrates all deployment randomness.

For all 15 pairs report the paired mean, standard error, wins, ties, losses, worst change, mean of the lowest tenth of paired changes, and differences of the two own tails. Count improvements and declines of at least 0.025. Show the separate counts, intersection, and union for the two dynamics settings. Show the overlap of tail weights by summing the smaller weight in each history and cross-tabulate high regret. Treat absolute paired differences through 1e−10 as zero. Give ordinary and Bonferroni-adjusted two-sided 95% paired Student t intervals for the 180 cell means.

Resample 160 whole triplets with replacement 2,000 times with a common draw across methods, tasks, coverage, and dynamics. Use the A root, task `bootstrap`, index zero, and role `resample`. Recompute each own lower tenth. Use zero-based sorted ranks 50 and 1,949 as descriptive 95% limits for tails and tail differences. Ties and the 16 effective observations per tail can make the intervals unstable.

## Decision for Further Research

For each of the six methods apply all requirements to the primary log with one action. No method can choose a different comparator per history.

- Average Z equally across the three source tasks within each of 160 independent triplets. Against each fixed opponent require a mean improvement above 0.02, a positive paired one-sided Student t lower limit with 159 degrees of freedom and tail 0.05 / 6, and both block means positive.
- Separately in each of the six primary cells require mean Z within 0.02 of every opponent or better. Require its own bottom tenth of Z within 0.05 or better. Allow at most 0.025 more high-regret probability by observed frequency than any opponent.
- In each cell require the exact one-sided binomial upper limit for high regret with tail 0.05 / 6 below 0.10. At 160 histories this allows at most seven events. The absolute limit with zero events is approximately 0.0295.

The source advantage and absolute risk tests each require intersection across their respective comparisons and use a correction for six possible winners. This relies on independent histories and approximate t inference. The other practical margins are screening checks without joint coverage guarantees. Distinguish observed reversals from insufficient precision. Apply the cell safeguards separately to wider logs to describe scope. They cannot rescue a failed primary decision. If no method qualifies, stop here. A qualifying method may justify an independent confirmation. Neither outcome recommends serving a policy.
