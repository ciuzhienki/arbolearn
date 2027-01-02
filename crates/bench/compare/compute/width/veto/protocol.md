# Can a Past Game Help Veto a Costly Switch?

## What Can the History Tell Us?

Under the [earlier scheduler](../evidence/protocol.md), the board, search, and uniform verification games have the same joint distribution under either later rule. They cannot identify which rule the players will follow. A stricter acceptance threshold alone can reject more proposals. It cannot estimate the identity of an independently assigned later rule.

Study a setting where the service also supplies a recent game from the same population. The two possible populations use uniform play or prefer legal border squares whenever available. Both players follow the indicated law and break ties uniformly. Edge is a preference. Its strength against an opponent has not been established. This study does not simulate a single stronger opponent. The measured payoff is for one decision with a specified continuation.

## Common Decisions

Use two independent new panels of 24,576 pools. Each pool contains eight positions and counts once per comparison. Draw the same Othello distribution with 24 empty squares and at least two placements. Use the earlier frozen regression and Evidence index, including the original 32 and 48 visit recommendations, five checks, gate at 160, and a hard verification cap of 16,384 moves per pool. Regenerate the model and read the public [table](../../../../measurements/samples.md) (`../evidence/trained.tsv`). Count every verification move, including an incomplete final batch.

Freeze the resulting set S of accepted changes. Only these positions can change under any policy. Every veto restores the 32 visit action. Every other decision remains unchanged. All comparisons count all pools, even when S is empty. Test each pool under both later rules, sharing the same original decisions. Never count the two scenarios as independent units.

## A Paid Veto

For each nonempty S, give the service one prior game per scenario with an independent tape. Play from the start under that scenario for 24 moves or to termination, whichever comes first. Identify the first two turns where border and interior moves are both legal. Predict Edge if both exist and both choose the border. Otherwise predict Uniform. This is the sole cue. The decision routine receives neither the scenario label nor access to the current players.

Simulate a recheck from the test board under a specified hypothesis about future play. A block spends exactly 1,024 moves including both actions and passes. For each pair use one new tape to play out the original and proposed moves separately. Record complete pairs only. Discard the partial pair when the balance runs out and start each new block independently. The difference is the payoff of the proposed action minus the original action in the original player's coordinates. Payoffs are 1, 0, and −1 for a win, draw, and loss.

Use the following policies.

- Base keeps S and Tight retains only original acceptances with mixture value at least 640 at the first passing check. Neither pays for another game.
- Uniform and Edge use four blocks from their respective simulators.
- Split alternates Uniform and Edge, in that order, for two blocks apiece.
- Adaptive uses Uniform then Edge. It gives the last two blocks to the simulator with the lower mean over its paid block. Prefer Uniform on ties.
- Cue spends all four blocks under the predicted law.
- Shuffle reassigns the two history cues by a fair independent permutation within each pool. Swap always exchanges them to model a change in preference. Permute only the Boolean cues for every pair, including histories of different lengths. Withhold length, law, and the actual moves from this control. No current outcome enters the permutation. Both controls are offline diagnostics that require the paired scenario.

All seven recheck policies retain a switch only when the pooled difference across complete pairs strictly exceeds −0.10. Use common observations for equal block numbers under the same simulator. All pay the same original search, uniform verification, history charge, and 4,096 additional moves per member of S. Require exact equality in each pool under the common service. Report separately the savings if a policy that ignores history can omit it. Each scenario pays for its own prior once per nonempty pool. Permuting the cue changes no acquisition charge. Report incomplete histories and the actual number of completed pairs as well. Denote separately the cheaper Base and Tight policies and the cost of collecting both counterfactual simulators and both histories. The order and number of model calls stay fixed. Equal move counts give no latency guarantee.

## Earlier Development

The earlier 8,192 pools had 3,010 switches in 2,810 pools. The Edge audit recorded 14 pools with certain severe harm and 57 with possible harm. Thirty pools had a last estimate at or below −0.25. A new pilot used four blocks per simulator and candidate, plus two histories where needed. Pilot words started at 97,000,000 with stride 128 by pool. We considered retention thresholds −0.15, −0.10, −0.05, and 0, and a further variant giving three blocks to the cue. Their use ends with development. The chosen threshold balanced uniform retention and a clear difference against Split in severe cases.

At the chosen threshold Cue had 1 certain and 6 possible severe pools under Edge. For Uniform, Edge, Split, Adaptive, and Shuffle the counts were 9 and 40, 1 and 6, 6 and 18, 4 and 13, and 6 and 23. Cue matched always using Edge in nearly all Edge scenarios. The separate uniform comparison below checks whether the cue helps beyond always simulating Edge. On uniform play Cue lost 0.000145 versus Base with paired standard deviation 0.00212. It gained 0.000078 versus Edge with standard deviation 0.00323.

## Independent Audits

Only S needs auditing because every other decision has zero paired change. For each member of S and each rule use a fresh independent stream. Use only the first 1,024 pairs for mean payoff. The two scenarios have their own history and independent audit tapes. No score influences policy, quota, or sampling outside that audit.

Define severe harm as an expected payoff decline of at least 0.25. Continue through 4,096, 16,384, 65,536, 262,144, and 1,048,576 pairs while the interval of radius √(200 / n) still touches −0.25. A strict upper limit below −0.25 gives certain harm. A lower limit at or below −0.25 gives possible harm. The simultaneous Hoeffding error is at most 393,216 × 2 × 6 × 2 × exp(−25), below 0.001.

A pool is harmed if any retained switch is severe. For an Edge comparison write C for switches retained by the control and T for switches retained by Cue. Give a pool a favorable vote only if C contains a certain severe switch and T has no possible harm. Give it an adverse vote if C contains no certain harm and T contains a possible severe switch outside C. Score all remaining pools zero. This takes the smallest possible control harm minus Cue harm under any completion of unresolved labels. In particular a common retained switch cannot cause a vote against one side by itself.

## Tests and Limits

Use five one sided tests with error 0.049 / 5 each, reserving 0.001 for audit classification. Require all five to claim the proposed advantage.

1. On Uniform, Cue minus Base must exceed −0.0003 payoff per decision. This allows about 6% loss of the earlier uniform gain.
2. On Uniform, Cue minus always using Edge must exceed zero.
3. Under Edge, require fewer harmed pools than Uniform rechecking.
4. Under Edge, require fewer harmed pools than Split.
5. Under Edge, require fewer harmed pools than Shuffle.

For the first two use the paired normal lower bound over all pool means. Require positive variance, at least 32 unequal gains, and both panel means and the pooled bound strictly above the stated margin. For each other test require positive vote balance on each panel and a one sided exact binomial probability below the stated error, conditional on the total nonzero votes, with null success probability one half. Use probability one for no votes. Replacing an uncertain vote by its least favorable value cannot improve the test. Retain all five comparisons even if controls coincide. Report absolute differences, unresolved cases, switch counts, per panel signs, and worst initial cases.

For a separate descriptive risk screen compute one sided upper exact binomial limits over all pools and over pools with a retained switch. Use the possible harm count and 0.049 divided by 36 across nine methods, two laws, and two denominators. Require both limits strictly below 5% under both laws for an operational recommendation of Cue, as well as matched charges and all five primary tests. An empty denominator is unresolved. The two error families together can cost up to 10%.

Pilot favorable and adverse counts against Uniform were 9 and 3. Against Split and Shuffle each had 5 and 1. In 100,000 multinomial simulations at the proposed size and these frequencies, the individual vote tests passed in 97% and 96% of draws respectively. With 5 and 2 per 8,192 pools the latter probability fell to 63%. These are planning scenarios without correction for selection. Joint power could be lower than the weakest individual power. Failure can leave an effect unresolved. Use a fixed sample with no extension after inspection.

## Execution

Before collection bind the protocol, sources, worker digest, and two local seed commitments. Check new job words for duplicate streams including previous studies. Precompute the original accepted sets and hash the task lists before collecting the independent audits. Send only a stripped executable and synthetic task rows if a second machine is used. Read neither panel's scores until both finish. Infrastructure retries must use the same rows. Changes to analysis after opening require fresh panels. Check a backup and independently recompute samples of games, charges, decisions, and tests.
