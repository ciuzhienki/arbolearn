# Should an Alarm Gate a Change in Search?

This development screen asks whether requiring a warning improves a concrete move over predicting directly from the very same history. The earlier [alarm](../alarm/protocol.md) controlled false warnings against uniform play. It gave no guarantee on the quality of actions. No decision in this screen changes a library default.

## Histories and Moves

Use Othello with its standard opening. Draw the opponent's seat and a change time C by reducing separate 64 bit words modulo two and nine. Our player acts uniformly except for one root decision. The opponent acts uniformly for its first C opportunities, meaning turns offering at least two legal moves. It then follows one stable rule. Draw one coin and one choice word for every ply, including passes. Choose uniformly among ties by taking the choice word modulo their count in row major order.

Use seven scenarios for the main population. Give the always uniform scenario weight one half. Give each of the six familiar changes weight one twelfth. They prefer the border, prefer the interior, maximize friendly neighbors minus opposing neighbors, minimize Manhattan distance from the last placement, maximize captures, or choose the neighbors rule on half of turns. Use the exact [earlier definitions](../alarm/protocol.md#scenarios).

Make the sole decision immediately after the opponent's twentieth turn, counting forced moves. This is after 39 or 40 plies. The opponent uses the assigned continuation throughout the future simulation, even if the opening had fewer than C opportunities. Record any such shortfalls. A finished game or fewer than two legal placements means zero difference and no search. Keep every game in the denominator. Report any unexpected engine failure and stop.

Use a 32 visit Sequential Halving search, Tracking, Standardized values, uniform priors, no root noise, and the [previous regression](../verify/model.rs). The two candidates are the recommendation and the highest valued other visited action, with the lowest square first on ties. If solved early or lacking a rival, keep the recommendation. Search only once per root and charge its full realized visits and model calls to every method independently.

## Opponent Predictions

Online predictions can use only the public moves, player identities, and the boards and legal sets derived from them. They receive no hidden start, rule, private random tape, outcome, or future sample. Use the following methods.

- **Raw** keeps the recommendation and spends nothing on comparing moves.
- **Uniform** assumes uniform continuation.
- **Changed** draws one of the six familiar alternatives with equal probability.
- **Prior** uses the stated population weights.
- **Tuned** takes the best of Uniform, Changed, and Prior on separate tuning streams, in that tie order.
- **Cue** checks the first two opponent turns offering both border and interior squares. Predict border preference only if both turns exist and both choices are on the border. Otherwise use Uniform.
- **Direct** predicts from the entire history. For each familiar alternative average its likelihood over all nine starts. Divide by the likelihood under uniform play, using the exact action masses for modulo selection before floating point arithmetic. Multiply the resulting ratios by the population weights and normalize. Under weak preference average the two action masses before multiplication. Use no search outputs to estimate these predictions.
- **Alarm** uses Direct with the same prior and the same entire history if the frozen Mix detector ever crossed 40. Otherwise use Uniform. The detector releases capital over the nine starts and stops on its first crossing. It observes only opponent opportunities.
- **Known** uses the actual future rule at equal simulation cost. This diagnostic has privileged information. Its finite sample performance gives no upper bound.

For each complete comparison pair, draw the opponent rule once from the prediction and use it throughout both continuations. Draw a new tape per pair. Use the same tape on both moves and the same indexed draws across methods. The first ply is the candidate itself. Count every ply through the second pass. Our own later play stays uniform. Choose the rival only if its net payoff advantage over complete pairs is strictly positive, with payoff 1 for a win, 0 for a draw, and −1 for a loss.

The hard allowance for each compared method is 4,096 plies per active root, including the opening history H and exactly 4,096 − H simulated moves. Discard any incomplete last pair and charge all its moves. Use no comparison budget on inactive roots. The opening is required to reach the root even for a method ignoring history. Keep prediction effort and clocks separate. Do not infer equal time from equal plies. Collect all fixed options but charge Tuned only for the selected option at deployment.

## Samples and Decision

Use disjoint words from the first 64 bits of SHA256 of `respond:v1:stage:index:scenario:purpose`, with stage tune or probe. Purposes are seat, onset, opening, search, comparison, and audit. Check uniqueness and exclude earlier alarm words. Group cases by index. Each index has independent inputs per scenario, with pairing only across methods within the same game.

Use 64 indices per familiar scenario to select Tuned by the weighted mean change from Raw. Lock that selection and its records before the probe. Evaluate 256 further indices per familiar scenario and keep every result. Include two additional stress scenarios only in the probe. Diagonal is the earlier preference for the three central diagonals. Reset plays Near in the opening then reverts to uniform exactly at the decision. Neither enters tuning or the main score. The experiment is exploratory and uses public development draws. It has no confirmatory panels.

For each active root, even if all methods agree, audit the two actions using 1,024 new paired continuations under the actual future rule. The audit tape is independent of all online draws. Report paired mean differences and descriptive standard errors across index averages. A drop of at least 0.25 on this audit is a severe point estimate. Include all roots and conditional switch counts. Show worst declines, false alarms against uniform, alarms before the change, the shortfall count, disagreements, and stress results. These labels have sampling error. Include a simultaneous sensitivity check over all active roots using a Hoeffding radius √(8 log(2 × 2,752 / 0.05) / 1,024) for differences in [−2, 2]. This can leave many cases ambiguous.

Advance only if Alarm clears **every** development condition below.

1. Its population mean exceeds Raw by 0.005 and each of Direct, Cue, Tuned, and Uniform by 0.001.
2. It makes at least 24 different choices from Direct on the 1,792 main probe games.
3. Its mean on uniform games is within 0.005 of Uniform or better.
4. The excess of its estimated severe rate over Direct, each relative to Raw, is at most two percentage points on the main population and on each stress scenario separately.

These are screening thresholds for deciding whether to invest in independent panels. A failure ends the proposal in its current form. Report every comparison without further tuning or selecting among outcomes. No claims of efficacy, equivalence, safety, or improved match win rate follow from this screen.

## Review Additions Before Any Study Draws

Keep all of the preceding conditions. Add a single **Half** control. Use the same posterior as Direct. If its total weight on changed rules strictly exceeds that on the uniform rule, use Direct. Otherwise use Uniform. Charge the posterior computation, threshold comparison, and one full continuation budget. Rotate the physical order of the eight simulations by index. The simulations retain the same job words.

For each gain comparison, report the mean on games where the choices differ and a paired interval. In the main population use a weighted ratio of sums and estimate its standard error across indices from the paired influence values. A zero denominator is unresolved. Report total differences as well. A conditional difference cannot establish an improvement for the full population.

As a further check before considering a new study, report estimates plus and minus 1.96 paired standard errors over indices. These are planning diagnostics without a joint error claim. Require the relevant end of this range to clear each earlier gain and severe rate margin. Also require the lower end to exceed 0.001 against Half on the main population. On each stress scenario compare Alarm separately with Raw and Uniform. Require the lower end for mean difference to reach −0.005 and the upper end for added severe point estimates to stay at or below 0.02. If the paired variance vanishes, a screening interval is unresolved and cannot support advancing. This sensitivity screen can only stop development. No additional draws or model changes are permitted after inspection.

The main population gives Direct the correct family of rules and prior, up to the tiny difference between uniform start weights and modulo reduction. Under the ideal mixture and exact expected values, choosing the better of the same two actions by its posterior mean is optimal. A gain from imposing a warning requirement here would concern finite simulation, timing, or model mismatch. Diagonal is the only new direction. Reset probes a different limitation, a change in future behavior that the prefix cannot reveal.

Reconstruct all 2,752 histories, posteriors, cues, and crossing times independently. Check the first complete online pair for each method and the first audit pair every 32nd index for each available scenario. The 1,024 audit pairs apply in both stages. The severity margin is narrower than the simultaneous radius. A severe point estimate can remain unresolved.
