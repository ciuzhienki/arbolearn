# Allocating Opening Visits under a Changing Prior

Can recent mistakes tell a player which history window to trust when allocating search visits? In the [two-round game](../../../../../../docs/performance/generalization/replication/allocation/multistage/README.md), the reporter lost on 356 of 512 paired seeds under a reversed prior. The [summary](../../../../measurements/samples.md) (`../../../../../docs/performance/generalization/replication/allocation/multistage/summary.tsv`) shows that changing just the opening split accounted for most of the average deficit. Test this mechanism in a new game with a fixed opponent. The change in payoffs prevents direct claims about the earlier game.

## Four Simultaneous Decisions

A reporter privately receives a bit X. A guesser privately draws an opening guess G independently. They act simultaneously four times. After each of the first three rounds both see a new public cue. Conditional on X the cues independently equal X with the same probability. The guesser follows the majority of cues so far and uses G on ties, including the opening. The guesser scores one point for guessing X. The reporter earns 0.75 for matching the guess and 0.25 for telling the truth. Subtract 0.125 whenever the reporter switches. Average over four rounds. Both awards can apply. A likely mismatch can make a lie attractive.

The reporter sees X, all preceding cues, and its own reports. The guesser sees G and the preceding cues, which also determine its past guesses. Neither sees the opposing move, the other player's private bit, or any reward until the game ends. A fixed guesser has a single prescribed move in the simulator. The reporter never searches against a player given access to X.

Each stream has eight batches of eight games. Allocate visits and fit the policy **before** the current batch begins. No feedback arrives within a batch. A completed logging game supplies X, the three cues, the reporter's own actions, and its four stage payments. The logging reporter always tells the truth. The first payment is 1 for a match and 0.25 otherwise. This uniquely recovers the opening guess after the game. More generally subtracting the known truth award would recover the match for either report. Neither the cues nor the guesser's policy depends on reports. The same completed histories therefore support all candidate policies.

After n completed games, estimate the chance of G being one by `(1 + recovered ones) / (2 + n)`. Estimate cue accuracy by `(1 + correct cues) / (2 + 3n)`. Both start at one half. These estimates alone parameterize the search simulator. A separate forecast of X uses only earlier X values and the initial population forecast of 0.8. It affects only the opening visit split. No method receives the population schedule, current batch observations, actual cue accuracy, actual guess bias, future random stream, or exact evaluation. Calibration consumes 56 completed games before the final batch. Log all 64 games. Validation also scores the last eight. Blind scoring integrates the actual law independently of those last eight observations.

## Opening Budgets and Controls

Use [sampled search](../../../../../../src/sampled.rs) with a separate portable session for each information set, simultaneous EXP3-IX, joint range from −0.125 to 1, and empirical mixed policies. Under a given reporter key, sample G from the fitted model and draw future cues from its fitted reliability. Normalize the remaining payoff by the number of remaining rounds at the root. Each simulation runs through the end. Include all earlier cues and own reports in every key. Freeze the same eight visits at every later key, even if unreachable. Only the two opening roots vary. Opening simulations use the tree policy inside that session for later moves. Actual scores use the independently fitted later strategies. This common approximation can limit the value of deeper opening search. EXP3-IX sets its learning rate from local visits independently of the total budget. Check each shared prefix against its own fresh session with the same seed and corresponding visit limit.

Give both opening roots a combined budget of 128 or 256 visits. Round the forecast to the nearest eighth with ties upward, clipped to the interval from 2/8 to 6/8. Spend that share on X equal to one and the rest on zero.

| Allocation | Forecast or Rule |
|---|---|
| Equal | 0.5 |
| Old | 0.8, giving a three to one split |
| Static | A constant share chosen from 2/8 through 6/8 in steps of 1/8 |
| History | All earlier bits with one extra count per outcome |
| Window | A trailing window of 4, 8, 16, 24, or 32 games with one extra count per outcome |
| Decay | Discount both observed counts after each game by 1/2, 3/4, 7/8, 15/16, or 31/32 before adding the next bit. Add one extra count per outcome at prediction time. |
| Adaptive | Choose a window using its most recent prediction errors |
| Greedy | No search. At every key maximize the estimated immediate reward using the same guess model. Break ties with report zero. |
| Plan | Solve the fitted model by dynamic programming. Use expected immediate reward plus the expected optimal continuation conditional on the next public cue. Break ties with report zero. |

All four history methods forecast 0.8 with no observations. Otherwise divide the smoothed count of ones by the smoothed total. At the start of each batch predict X from each window. For Adaptive alone, freeze each prediction for all eight games. At the end store the sum of the eight squared errors. At each new batch boundary choose the window with the smallest sum of errors over the last 1, 2, 3, 4, or 7 completed batches. Use every available item if fewer exist. Prefer the longest window within `1e-12` of the minimum. This updates the window without using rewards from unplayed actions.

## Costs and Scoring

Each stage contributes one simultaneous transition and each cue costs one chance transition. Per batch the 8, 32, and 128 later keys require 1,344 model draws for 2,112 transitions. Each opening visit adds one model draw and seven transitions. Thus each search policy spends 3,008 or 3,904 transitions per batch. Greedy evaluates two immediate actions at 170 keys without a rollout. Plan reuses these 340 scores and adds 168 continuation lookups at 42 keys. Under the fitted model, the private opening guess is independent of all reporter observations, so its fitted marginal suffices to score each report. Record fitting, forecasting, selection, model draws, and simulator transitions separately. Include the cold start, logged games, and earlier validation work. Share the two opening prefixes up to 192 visits per bit and all later searches across controllers. The collector pays for 1,728 draws and 4,800 transitions per batch. This sharing gives paired random numbers. It does not make a deployed suffix free.

Use development for implementation checks. For each budget select one candidate for each of Static, Window, Decay, and Adaptive by the best equal-weight validation mean over the first three schedules. Each family gets five choices. Within `1e-12` prefer the earlier listed parameter. Score validation by integrating the reporter's mixed choices on the actual completed games, using the legally recovered opposing moves. Freeze choices before either blind panel. For blind scoring integrate both X values, both opening guesses, all cues, and all reports under the actual law. Verify the budget and recompute scores independently. No realized game, model draw, or search visit counts as an independent stream. Static can coincide with Equal or Old. Keep all named controls and show any overlaps. Count no overlap as a replication.

## Conditions and Commitments

| Schedule | Probability of X Being One in Each Successive Batch |
|---|---|
| Stable | 0.8 throughout |
| Sudden | 0.8 for four batches then 0.2 for four |
| Gradual | 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15 |
| Return | 0.70, 0.70, 0.20, 0.20, 0.20, 0.85, 0.85, 0.85 |
| Noisy | Same as Return |

Return and Noisy appear only in blind evaluation. Noisy repeats Return with cue accuracy 0.65. Every other condition uses 0.75. The first three schedules test new seeds of familiar changes. Return tests a new trajectory. Comparing Noisy with Return holds the trajectory fixed. G equals one with probability 0.75 for even seeds and 0.25 for odd seeds. Balance both strata in every panel. Within each seed pair schedules by the same random numbers for observations and searches. These related conditions are not independent replications.

The speed pilot used a separate stream starting at 19002101. Development starts at 19100000 for 32 seeds and validation at 19200000 for 128. The two blind panels each have 384 consecutive seeds. Use the first six bytes of each local 32-byte draw as a big-endian integer times 65536. The two strings below are SHA-256 digests of the raw draws. Keep the draws outside the source tree until both panels finish, then reveal their hexadecimal form for reproduction. Verify disjoint ranges before collection. Stop and recommit on a collision.

- A uses `18ad1e223f92631bd6742649efc6a4dae822285747574f271e4d0f4560c01565`.
- B uses `18608ac72a439c79655c76b1d6c0e452ddf4b8f60b2122b99c04ab59c6440c83`.

These commitments have no external custodian. Lock sources before validation. Do not inspect either blind panel until both complete. Check only elapsed time and status. Preserve partial runs. An interruption allows an unchanged restart in a new directory. Record any restart count and reason. No sample extensions, omissions, or data-dependent stopping. Label any further analysis exploratory.

## Decisions

Subtract each of the eight alternatives from Adaptive. Also subtract Equal from Old to isolate the initial mismatch. For each of five schedules and two budgets this gives nine contrasts. Average the eight paired batch score differences within a stream. Report means, wins, ties within `1e-12`, losses, and worst streams. Across all 90 comparisons use two-sided normal intervals with Bonferroni error `0.025 / 90` each. Stratify by guess bias. Within each panel A or B there are 192 streams per bias. Pool the 768 streams by bias. With two groups of 384, the variance of the mean is the sum of their sample variances divided by 1536. Require positive standard error, an interval strictly above zero, and both the A and B means positive for a gain. Apply the same rule in reverse for a loss.

Call a stream severe if in **any** batch the first method loses more than 1/32 point per stage in expected score. This equals one extra switch penalty over a game. Use a tolerance of `1e-12`. Report the worst batch and the lowest batch mean per comparison. For each guess bias separately use an exact one-sided binomial upper bound at error `0.025 / 180` per event rate. At most five severe streams per stratum can meet the 5% ceiling. The mean and risk families nominally share a 5% error budget. This assumes independent streams within each bias. A normal approximation can miss rare extreme losses.

Require gains against Equal, Old, Static, History, Window, and Decay on both Sudden and Gradual at both budgets. Require the same gains on Return and Noisy for transfer. On Stable require the same lower limits and both panel means above −1/256 against all six controls at both budgets. This margin spreads one switch penalty across eight batches. Allow a zero-variance exact tie only for that stability check. Require all corresponding severe upper bounds below 5%. Report each gate separately. Compare with Greedy and Plan to check the value of searching. Even if allocation succeeds, do not recommend search without beating both and meeting the same risk bound on all schedules and budgets. A failed gain or risk test does not establish harm. There is no default change.

As descriptive diagnostics, also report the changes excluding the first batch and the observed allocations. The initial 0.8 forecast matches Stable and Sudden but Equal uses no initial preference. During offline scoring alone, compare the same simulation prefixes at the share obtained from the true population probability and at the highest scoring of the five shares for each batch. The former can lose even with perfect information. The latter is an optimistic reference confined to the tested visits and draws. Neither enters a live policy, validation, or a decision gate.

## Review before Validation

The original proposal had SHA-256 `2d4aaadab53add7b6027b56cb6c383dbc91b31f7b6dba70f1c00071e18017616`. After two reviews, we separated the trajectory change from cue noise, used batch predictions to choose the window, removed the duplicate full-history option, added Plan, adjusted the error family, and clarified the controls. The two commitments stayed unchanged.
