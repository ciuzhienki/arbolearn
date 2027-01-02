# Can One Extra Successor Preserve the Training Path?

An exploratory look at the [previous panels](../margins/README.md) found that all 56 runs with a cross-CPU label difference first differed at a single live successor. The duplicate Arm read agreed with the x86-64 value at those steps. This observation motivated the experiment. It is outside the new evidence.

## Hypothesis and Controls

Use new [seed panels](../../../../measurements/samples.md) (`seeds.txt`), one process per panel per CPU. D is for debugging, V checks the frozen program, and A and B hold 16 independent seeds each. Draw unsigned 64-bit seeds with Python's `secrets.randbits`. Reject duplicates and overlap with the preceding panels. Use the same seeds on both processors. Keep the four [workloads](../margins/protocol.md), all 64 updates, the four original optimizer rows per batch, and the seven-step target schedule. The first three tasks use sampled outcomes. The control always has one live successor. These are new seeds on known tasks.

Start four learners from the same initial state. Rotate their execution order by the seed position within its panel modulo four.

1. Native calls the ordinary public update.
2. Repeat calls the same update again on its own learner.
3. Detached uses ordinary targets and complete returns on every update.
4. Guard counts live successors. With exactly one it appends that transition only to the target read, discards the extra label, and learns from the original four rows using complete returns. Otherwise it uses the ordinary update.

There is no probability oracle or tuning. The decision to duplicate depends only on the batch continuation flags. Guard and Detached include the cost of retrieving host labels and passing them back to training. Every Guard intervention evaluates one extra live row per network. Neither control adds a gradient sample. Detached isolates the ordinary host label path at a fixed batch size. Guard versus Detached also changes routing when a step has a different number of live successors.

After the timed arms, replay a fifth Native learner for 64 updates. At every single live successor compare three label reads at fixed weights. The first has the original four rows. The others append a terminal row or the single live row. Both additions return five labels. The terminal addition leaves one live successor. Retain only four labels. Check the original read against Detached and every loss and final state against Native. Charge these 64 updates and three diagnostic calls per exposure separately. This replay measures a grouping effect at a given step. The target paths need not remain aligned across CPUs after training diverges.

## Measurements

The primary outcome per seeded run is any disagreement between CPUs in the 64 loss words, the 64 update and copy reports, or the states at steps 31 and 64. Compare the online and target tensors, both Adam moments, and each parameter clock. Order records by parameter name and tensor shape, excluding generated parameter IDs. Compare SHA-256 digests of these records. The controls compare tensors directly on each CPU. Compare digests across CPUs. This does not compare unrecorded intermediate tensors. Record the earliest difference in Detached labels and Native losses separately. Count first label differences at single successors and report the paired and terminal reads there. Show the maximum absolute loss and label differences alongside the exact bit criterion. Compare the final greedy action at each live state using one full batch. Keep decisions separate from the state criterion.

Require Repeat and Detached to match Native on each processor. Guard must leave unexposed runs unchanged. For the three distinct arms, serialize a checkpoint immediately after update 31, three updates after the fourth copy. Restore into a fresh learner. Check all state at the cut, every subsequent report, and all final state against the uninterrupted run. The recovery comparison is local to each CPU. It does not transfer checkpoints between machines. Invariant failures stop the study. A difference across processors is a result. Keep failures. Only transport errors before measured work permit another attempt.

Report the matched difference in mismatch counts per task and both discordant directions. Use an exact two-sided paired sign test on discordant seeds between Guard and Native, with a Bonferroni factor of four including the control and all tasks without exposure. At least eight discordant pairs in the same direction are needed to pass with no reverse differences. A task supports the repair only if Native diverges in both panels, Guard has zero mismatches, and the adjusted probability is at most 0.05. Report the simultaneous one-sided 95% upper bound on the unconditional Guard mismatch probability per task by inverting the binomial lower tail at 0.05 divided by four. Report exposure separately. The control is separate from sampled workloads. Zero observed differences are insufficient for a general guarantee.

## Cost

Time each public update including the selection, host transfers, and duplication. Sum over 64 updates. Exclude diagnostics, checkpoints, and recovery from that sum. Count their work in total process time. The first update of each arm is included. Each case has 256 timed updates, 99 resumed updates, and 64 witness updates. Process time includes startup and checkpoint checks. Worker time includes the local pipe for tensor words. Measure host parsing and digest generation separately. Reject any diagnostic text on the error stream. Retain status and used time on a failure or 180-second timeout. Charge validation and development separately.

On reserved Arm use one thread. Require process CPU time at least 90% of elapsed time in each blind panel and paired median Repeat divided by Native in [0.9, 1.1] for each task and panel. Otherwise report affected times descriptively. Shared x86-64 times are descriptive. Compare Guard and Detached to the mean of the two ordinary times for that seed. Show both panel medians, extremes, and position sensitivity. Report the Guard to Detached ratio separately as a descriptive comparison. Use 32 paired ratios and simultaneous two-sided sign intervals at ranks 8 and 25 for the eight Arm comparisons. Call overhead above 10% material only when both panel medians and the lower limit exceed 1.1. A smaller effect is unresolved. The timing inference assumes comparable load across blocks.

Keep both blind panels sealed until both processors have run. Retain all attempts. Missing or malformed records fail review. A fresh run uses no archived data.
