# Where the Search Budget Went under Drift

**Adapting the opening split beat a fixed prior and a uniform split on Sudden and Gradual. A tuned fixed window won at 256 visits on Sudden, Return, and Noisy.** The largest gains came from changing the three later decisions. In this four-round game a greedy policy using the same observations scored 0.806 to 0.834 per stage. Adaptive search scored 0.510 to 0.521. Keep the allocation experimental.

## The Question

In an [earlier two-round game](../../../../../../docs/performance/generalization/replication/allocation/multistage/README.md), giving more visits to likely histories hurt the reporter on 356 of 512 paired seeds when the prior was wrong. Changing just the opening split accounted for 86.5% and 86.0% of the mean loss in the [two panels](../../../../measurements/samples.md) (`../../../../../docs/performance/generalization/replication/allocation/multistage/summary.tsv`). That comparison changed the policies of both players.

This [new game](protocol.md#four-simultaneous-decisions) fixes the guesser's policy and changes the reporter's incentives. Matching the guess earns 0.75 and telling the truth earns 0.25. Switching reports costs 0.125. A sufficiently likely mismatch can justify a lie. These results address a mechanism in the new game. They leave the earlier game unresolved.

Only the reporter observes the bit X. Before **any** current game, allocate visits between the two possible private opening states. The guesser starts with a private draw and then follows the majority of the public cues so far, reverting to its draw on ties. Each player remembers its own moves. All payoffs arrive at game end. On a completed game the reporter knows whether it earned the truth award. Subtracting that award from the opening payment reveals whether its report matched. This recovers the guesser's opening move without revealing anything about the next game.

Each policy estimates the guesser's bias and cue accuracy from completed games. A separate forecast of X determines the opening split. Every search uses the same continuation policies at all 168 later information sets. Greedy chooses the best immediate report from the fitted model. Plan solves the fitted model by dynamic programming. The guesses and cues used in scoring come from the true law. No search or predictor receives that law.

## Opening Allocation

Each stream has eight batches of eight games. Adaptive chooses the history window with the lowest forecast error over recent completed batches. It freezes each prediction for a whole batch. The [validation grid](../../../../measurements/samples.md) (`grid.tsv`) gives each tuned family five choices. The [selected fixed window](../../../../measurements/samples.md) (`selection.tsv`) spans 16 games at 128 opening visits and eight games at 256 visits. The selected exponential discounts are 0.9375 and 0.875. Adaptive uses only the last batch to judge its windows at both budgets. Old always gives 75% of the visits to X equal to one. The selected constant share was 62.5% at 128 visits and identical to Old at 256 visits. Repeated controls count as separate requirements without supplying independent evidence. On validation at 256 visits, Adaptive scored 0.521110 against 0.521086 for Window. That small lead did not carry over to any blind schedule.

The table reports differences in **thousandths of a point per stage**. The first column of differences tests the fixed prior against a uniform split. Each remaining column subtracts the named control from Adaptive. The last column includes the adjusted interval. The [full matrix](../../../../measurements/samples.md) (`contrasts.tsv`) uses points and gives all intervals, panel means, changes excluding the first batch, and losses.

| Schedule | Visits | Old − Equal | Equal | Old | Decay | Window and Interval |
|---|---:|---:|---:|---:|---:|---:|
| Stable | 128 | +0.886 | +0.733 | −0.153 | −0.079 | −0.055 [−0.113, +0.002] |
| Stable | 256 | +1.266 | +1.062 | −0.203 | −0.018 | −0.036 [−0.084, +0.012] |
| Sudden | 128 | −0.439 | +0.484 | +0.923 | +0.178 | +0.034 [−0.047, +0.115] |
| Sudden | 256 | −0.646 | +0.602 | +1.248 | +0.079 | −0.103 [−0.173, −0.033] |
| Gradual | 128 | −0.453 | +0.321 | +0.774 | +0.132 | +0.024 [−0.058, +0.107] |
| Gradual | 256 | −0.640 | +0.350 | +0.990 | +0.017 | −0.048 [−0.117, +0.022] |
| Return | 128 | −0.060 | +0.054 | +0.114 | +0.123 | +0.102 [−0.009, +0.214] |
| Return | 256 | −0.072 | +0.117 | +0.189 | −0.070 | −0.303 [−0.408, −0.198] |
| Noisy | 128 | −0.061 | +0.057 | +0.118 | +0.046 | ≈0.000 [−0.104, +0.104] |
| Noisy | 256 | −0.162 | −0.005 | +0.157 | −0.097 | −0.269 [−0.371, −0.167] |

Two blind panels each supplied 384 new streams. Each schedule and budget reused the same 768 seed draws. Histories, batches, and actions within a stream are dependent. The [protocol](protocol.md#decisions) allocates 2.5% family error across 90 paired normal intervals and 2.5% across 180 exact upper bounds. The normal approximation assumes enough independent streams within each guess bias. A gain also requires a positive mean on both panels. Unclear differences do not establish equivalence.

- **Known changes.** Adaptive beat Equal and Old under both budgets on Sudden and Gradual. At 128 visits on Sudden, Old scored lower than Equal in 390 streams. Adaptive scored lower than Equal in 269. Adaptive gained 0.000484 [0.000295, 0.000673] against Equal, or 0.000514 after dropping the first batch. It cleared 19 of 24 [gain checks](../../../../measurements/samples.md) (`decisions.tsv`) against the six allocation controls. It never cleared the comparison with the tuned fixed window.
- **Transfer.** Return reversed the prior and then restored it. Noisy repeated Return with cue accuracy reduced from 0.75 to 0.65. The four gains in 24 tests all came against full history. Neither schedule gave a clear gain against Equal or Old. In batch six, the probability of X being one jumped to 0.85. Adaptive still assigned a mean 28.8% of opening visits to that bit. In batch seven it assigned 51.3% against 73.3% for the eight-game window. The [visit shares](../../../../measurements/samples.md) (`tracking.tsv`) match across Return and Noisy because the same type history drives them. At 256 visits on Return, Adaptive lost to Window on 465 streams and had its worst mean deficit in batch seven.
- **Stable prior.** Adaptive stayed within the allowed deficit of 1/256 against all six allocation controls at both budgets. Old beat Adaptive at both budgets. Its initial probability forecast of 0.8 was correct throughout Stable.

## Opponent Bias

The sign of the benefit can depend on the opponent. These descriptive differences show Adaptive minus Old in thousandths of a point per stage. The percentages give the probability of an opening guess of one. Each column uses 384 streams. The registered mean gives the two groups equal weight.

| Schedule | 128 Visits, 75% | 128 Visits, 25% | 256 Visits, 75% | 256 Visits, 25% |
|---|---:|---:|---:|---:|
| Stable | −0.468 | +0.162 | −0.591 | +0.184 |
| Sudden | −0.700 | +2.546 | −0.971 | +3.467 |
| Gradual | −0.891 | +2.438 | −1.243 | +3.223 |
| Return | −1.833 | +2.062 | −2.426 | +2.804 |
| Noisy | −1.786 | +2.023 | −2.336 | +2.650 |

At a guess bias of 75%, reporting one has an immediate expected advantage of 0.625 when X is one and just 0.125 when X is zero. A forecast of the bit frequency alone misses that difference. These margins omit later switching costs, so they cannot establish an optimal allocation. On Gradual the direction against Equal also depends on the bias at both budgets.

## Severe Losses

A severe stream has at least one batch with an expected deficit above 1/32 point per stage. This equals the cost of one extra switch over four rounds. It measures expected policies on a batch, so it cannot bound individual game losses.

Adaptive passed 57 of 60 [risk checks](../../../../measurements/samples.md) (`risks.tsv`) against other allocations. All three misses involved Noisy. Against Old, in the stratum with a 75% chance of an opening guess of one, the counts were 7 and 8 of 384 streams at the two budgets. The upper bounds were 5.74% and 6.15% against a 5% limit. Static at 256 visits repeats Old exactly. Counting each repeated comparison once leaves 53 of 55 risk checks, 17 of 22 gain checks on known changes, 4 of 22 transfer comparisons, and 11 of 11 stability checks. These descriptive counts retain the original thresholds. Failure to clear a bound leaves risk unresolved. Against Old on Noisy at 128 visits, the worst stream lost 0.0101 on average and the worst single batch lost 0.0608.

## Why Direct Decisions Won

In all 20 comparisons against Greedy or Plan, Adaptive lost on every stream. Every stream also crossed the severe threshold. Both direct policies exploit the known reward formula and the fixed rule for guessing. Plan optimizes a fitted model, so estimation error can leave its true return below Greedy. Even picking the highest scoring of the five opening shares in hindsight reached at most 0.524. The [return table](../../../../measurements/samples.md) (`summary.tsv`) reports this optimistic reference under `best`. The `informed` column gives the score under a visit split computed from the actual prior. Both use the stored simulation prefixes only during offline scoring. Per batch, Greedy evaluates 340 immediate action scores. Search uses 3,008 or 3,904 simulated transitions. These operations have different costs.

A **post hoc diagnostic** combined the opening from one policy with all later reports from the other. We held the draws and fitted model fixed. No new games entered the comparison. These results for Sudden with 128 opening visits are descriptive. The [other assignments](../../../../measurements/samples.md) (`hybrids.tsv`) give the same ordering.

| Opening | Later Reports | First | Second | Third | Fourth | Mean | Final Mismatch |
|---|---|---:|---:|---:|---:|---:|---:|
| Search | Search | 0.528 | 0.480 | 0.490 | 0.570 | 0.517 | 36.55% |
| Greedy | Search | 0.669 | 0.481 | 0.489 | 0.570 | 0.553 | 36.52% |
| Search | Greedy | 0.528 | 0.878 | 0.840 | 0.942 | 0.797 | 0% |
| Greedy | Greedy | 0.669 | 0.884 | 0.840 | 0.942 | 0.834 | 0% |
| Search | Most visits | 0.528 | 0.561 | 0.591 | 0.796 | 0.619 | 14.16% |

Replacing the three later decisions alone gained 0.280 here. Replacing the opening alone gained 0.036. These changes need not add up because the first report affects switching costs and later histories. Search sampled reports from the empirical frequencies of just eight visits at each later key. Using the most visited report, with a fair draw on ties, recovered 0.102. This change leaves both the opening and the underlying samples intact. It says nothing about changing the opening choice rule. Switching to Greedy also changes the value estimator and the horizon. We report no intervals or tests for these combinations.

In an [independent check](trace.rs) of 5,184 simulated games, every root mean agreed with its undiscounted per-stage return to within `1e-12`. The guesser kept its private draw throughout each simulation. The visit fractions matched the reported mixed probabilities. This synthetic check tests the bookkeeping. It cannot establish convergence or verify the cue distribution.

Three public cues always determine the final guess. Matching it gains 0.75, which exceeds the largest possible combined truth and switching benefit of 0.375. At the final decision, evaluating each report once would suffice. Greedy can exploit this directly. Eight visits often leave votes for both actions. With five votes for the better report and three for the worse, sampling still errs 37.5% of the time. Taking the majority gets that case right but still misses 14.16% overall on Sudden at 128 visits. In addition, opening search uses its own tree and random playouts for later actions. Scoring uses the separately frozen later strategies. The diagnostic cannot separate every effect of limited visits, the internal continuation, and the final choice rule.

The fixed opponent and cues never respond to a report. The report only affects future rewards through switching costs. This structure favors Greedy and limits extrapolation to responsive opponents. A follow-up should compare uniform trials of both actions, vary the choice rule, and align internal play with deployment at equal simulation cost.

[Reproduction and costs](reproduce.md) cover the toolchain, offline checks, collecting from source, and the separate diagnostic.
