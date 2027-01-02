# Does the First Round Save Time in Complete Games?

This conditional check follows the [synthetic timing screen](protocol.md). Its outcome is unknown at registration. Use the same two compiled libraries and one pinned CPU per machine. The new driver runs standard Othello and five-by-five Hex from their opening positions to termination. Each decision creates a fresh search. Play both sides with the same engine, a shared seed schedule, the public single-search driver, and the default halving rule. Use uniform priors. Compare equal visits under both engines. Inexpensive leaves return zero. The rollout case plays one uniformly sampled continuation per leaf, including forced moves.

Use cases 0 to 9 in pairs, Othello first. Use (visits, packet width) of (8, 1), (32, 1), (128, 1), (32, 8), and (16, 1). Only the last pair uses rollouts. All 24 blocks include all ten cases in pseudorandom order. Use six games per case and block, a single warmup game per engine outside the clock, then the same randomized ABBA or BAAB design. Start indexing at 6000000 on x86-64 and 7000000 on Arm. Retain every timing. Check the complete move sequences, terminal outcomes and total model rows for equality among the four repeats. Report games, moves and rows for one repeat. Measure complete play including setup, generation, evaluation, move logging and release. Exclude verification and compilation from play times.

The primary contrast is the equally weighted mean log ratio per block across cases 0 through 3. For each architecture separately report the order statistic interval and exact one-sided sign test in the first protocol. Require a saving of at least 3% with p below .05 for each architecture, and a median slowdown no larger than 3% in each case, to recommend integration on the two tested targets. This is a joint requirement. Separate case estimates are descriptive. If cost differs between architectures or evaluators, explain which settings benefit. No change in playing strength is expected or claimed. Do not tune the patch on these results.

Reproduce from the source checkout, using the output of [build.py](build.py) and a logical CPU available to the process.

```sh
d=crates/bench/compare/compute/width/opening
bash "$d/games.sh" "$work"
taskset -c "$cpu" "$work/matches" 6000000 6 24
```
