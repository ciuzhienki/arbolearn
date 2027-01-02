# A Response to an Announced Reporting Policy

This is a **post hoc stress test** of the [four-round comparison](../continuation/README.md). The original panels have already been inspected. Reuse their two blind files, fitted policies, complete streams, schedules, and budgets. Collect no new games or trials. This exercise supplies no independent confirmation of the earlier findings.

## One Deployment after Fitting

For each batch, take the reporter's policy table fitted before that batch. In the announced conditions, give the guesser the whole table, including what the reporter would do after each possible private history. Never reveal the actual private bit X, actual reports, internal random state, or random choices. The table covers both bits and every history. The reporter sees its own bit, its own reports, and the preceding public cues. The simultaneous players never see the other's current choice. Payoffs arrive at game end.

The reporter planned for the original fixed opponent. It does not know that the guesser may use a different predictor at deployment. In particular the announced policy cannot react to the opponent's chosen response or to the chance of facing it. Even with announcement, the guesser never observes which table entry the reporter uses. A fresh mixed choice uses independent randomness. Any dependence on the reporter's earlier private choices remains in the table.

Keep the original calibration histories. Score each batch as a separate deployment under alternative opponents. Never carry a hypothetical payoff back into calibration. This isolates the immediate exposure of frozen policies. It cannot measure online adaptation or performance against an opponent encountered throughout training.

## Six Opponents

- **Original** follows the public cue majority. A tie uses the same private guess G throughout the game. Reproduce the original scores before interpreting any other result.
- **Fitted** uses the announced table and estimates the probability that X is one and the probability that a cue matches X from previously completed games. Add one count per outcome. At the cold start both estimates are one half. The guesser knows its own past opening guesses and whether each earned a point for matching X. Those two values recover each past bit without observing the reporter's private history. Cues in those games were public. Choose the guess with the lower predicted chance of matching the next report. On a tie use an independent fair draw.
- **Worst** gives an offline lower bound for the reporter. Evaluate the least possible matching probability given the actual distribution of X and cues. No online policy receives the true probabilities. In particular Fitted uses no information from Worst.

Use three controls without an announcement. They know the public cues and the calibration rules. In calibration every report was truthful. They do not know the deployed policy or observe its actions.

- **Forecast** uses the same estimates as Fitted. It guesses the more probable X given the preceding public cues to maximize its own chance of guessing X.
- **Reverse** uses those estimates and assumes that reports remain truthful. It guesses the less probable X to minimize the predicted matching probability.
- **Oracle Reverse** repeats Reverse using the actual distribution only for offline evaluation.

Each of these three controls uses an independent fair draw on a tie. Forecast and Reverse differ in their objective. Comparing Reverse with Fitted holds that altered objective and the fitted distribution fixed. Comparing Oracle Reverse with Worst does the same under the actual distribution. These contrasts identify the value of knowing the table relative to a specific belief in continued truthful reporting. They do not measure all possible responses without an announcement. The direct comparison with Original combines changes in information, objective, prediction, and tie handling.

## Calculating the Response

Fix the batch, stage, and preceding public cue sequence C. Let `M(b,C)` denote the joint probability of reaching C and reporting b next. Sum over X and every private report prefix, including correlations induced by the policy. Conditional on X, earlier cue outcomes have their usual independent probabilities. Use the fitted distribution to choose the Fitted guess and the actual distribution to score it.

The contribution to the worst matching probability at C is `min(M(0,C), M(1,C))`. Sum these minima over the public prefixes at a stage. The opponent's own past guesses and G are independent of private reports given the public cues and announced policy. No guessing decision affects later cues or reports. Truth and switching payments also ignore the guesses. A separate minimizing action at each public prefix therefore attains the lower bound. Minimizing after revealing X or the report history would give the opponent extra information.

Keep the original rewards. Average 0.75 per match plus 0.25 per truthful report minus 0.125 per switch over four rounds. Integrate the decisions exactly. Verify the lower bound against a separate enumeration of all 32,768 deterministic responses on small examples. Include a case where X is predictable but private.

## Controls

Use the original Mixed, Mode, Mean, Greedy, Plan, and Wide tables. Include two policies that need no fitted model.

- **Coin** draws one private fair bit and keeps reporting it. The bit is independent of X and every public cue. Its repeated reports cannot be observed, so matching and truth each have probability one half whatever the bit frequency. There are no switches. Every opponent gives a return of 0.5.
- **Fresh** uses four independent private fair draws. It retains the same matching and truth probabilities. The three possible switches each cost 0.125 with probability one half. Its return per stage is 0.453125.

These two values require private reports and no information about earlier matches until game end. If the first report became public, a guesser could oppose Coin on the next three rounds. The average would fall to `(0.5 + 3 × 0.125) / 4 = 0.21875`. This change would require a different game and a different response tree.

The original calibration and simulation costs remain those of the [earlier comparison](../continuation/reproduce.md#accounting). Count the additional evaluation work separately. Use all frozen policies with no validation or selection in this analysis.

## Fixed Comparisons

Use all six opponents, both schedules, and both later visit limits. Compare Mean, Mode, Greedy, Plan, and Wide against Mixed. Compare these five and Mixed against Coin. Also compare Greedy against Mean. This gives 12 contrasts in each of 24 conditions. Greedy, Plan, Coin, and Fresh repeat across budgets. Repetitions are dependent.

Also hold the reporter fixed and compare Forecast minus Original, Reverse minus Forecast, Fitted minus Reverse, and Worst minus Oracle Reverse. Use the six saved policies on both schedules at both budgets. These 96 contrasts bring the total to 384. A negative difference means the change of opponent reduced the reporter's return.

Within each of the 768 paired streams average its eight expected batch differences. Give the original guess biases equal weight. Estimate the variance by summing the two sample variances and dividing by 1536. Report a normal interval with error `0.025 / 384`, both panel means, both bias means, wins, ties within `1e-12`, losses, the worst stream, and the worst batch. Count a stream as severe if any expected batch deficit exceeds 1/32 per stage with tolerance `1e-12`. Give each bias its own exact one-sided upper bound with error `0.025 / 768`. Report first-batch sensitivity. These descriptive intervals allow for this fixed comparison matrix only. They cannot adjust for designing this follow-up after seeing the original results or bound individual games.

Also consider a hidden draw of the opponent once per game. If a fraction p uses a response, the mean difference is `(1 − p) times the original difference + p times the response difference`. Report the crossing fraction for each sign reversal. Give separate estimates for Fitted and Worst. Values are descriptive estimates under this mixture. No policy chooses a rule from those crossings. There is no default decision or claim of equilibrium.

## Changes before Evaluation

The first draft had SHA-256 `103cecb6f0c61effcf7d42cba57bff281edd67c96bb92f634d5a166a07c5835c`. Before applying a changed opponent to the saved policies, we added three controls without policy knowledge, expanded the comparison family, and clarified the boundary on observing earlier reports.
