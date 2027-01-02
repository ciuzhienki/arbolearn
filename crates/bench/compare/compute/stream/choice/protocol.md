# Choose One Model with Sampled Replay

The [last-step study](../guard/README.md) showed that reacting to a change in rankings could repair an unstable rule yet still lose to a fixed average. Test a different signal. Can the transitions used in training distinguish the resulting policies well enough to choose one fixed average per fit?

## Intervention

Use the [same three tasks and CPU learner](../protocol.md) with Huber, 768 and 1,536 updates, and nine scheduled reads from the first third of each horizon. Every update consumes one complete shuffled sweep over legal state-action pairs. Keep the eight fixed readouts in [their original order](../records.py). These are uniform, exponential averages with incoming weights 1/8, 1/4, and 1/2, then the last two, three, five, and seven reads. Use each readout's greedy action in the original legal menu order.

The anchor is the full fixed choice selected in the [preceding study](../../../../measurements/samples.md) (`../guard/selection.tsv`). Each of its six winners is among these eight readouts. Freeze them all. Within each trajectory put odd and even sweeps up to the current horizon in separate tables. Use only the state and action identifiers, sampled rewards, next states, and discounts from training. Never expose target values, true transition probabilities, or exact policy scores to the selector. Repeated observations of an identical outcome contribute their count.

Estimate each policy's mean return separately in both tables. Starting from zero, perform 256 synchronous backups over live states. Each backup averages the sampled reward plus the recorded discount times the previous value of the successor for the chosen action. Take the unweighted mean across live starts. For each candidate subtract the anchor's estimate within each table. Maximize the lower of the two differences. Keep the anchor unless that score exceeds `1e-10`. For a positive maximum choose the first candidate that also exceeds the threshold and lies within `1e-10` of the maximum. Deploy one model.

The two tables share a fitted learner. They are neither independent validation samples nor evidence of generalization to unseen states. The method needs a small state space with observations for every legal action.

## Feasibility before New Training

Reuse only the preceding 96 development and 96 validation fits per task. Reconstruct sampled transitions from their committed inputs without retraining. Bind both sets of measured predictions to their published hashes. Independently verify the fixed choices, empirical estimates, winners, and complete coverage. Require exactly half the scheduled sweeps per legal pair in each table. Stop if a check fails.

Count adjacent seed pairs with at least one nonzero change in exact mean return against the anchor. A cell has useful variation with at least six such pairs out of 96 across calibration. Proceed only if these cells span at least two task families and cover both budgets. Use neither the sign nor the size of the nonzero changes to select cells. Run all six or stop. This screen targets roughly 24 affected pairs in a new panel of 384 pairs. It supplies no guarantee of statistical power.

## New Panels and Controls

The [local commitment](commitment.sha256) covers independent replay and initialization seed bases for two new panels of 384 seeds. Use offsets starting at one, with bases on disjoint blocks of 10,000 outside both preceding studies. Use the same trajectory for both budgets and all methods. Pair adjacent seeds within each panel for the exchange control. Freeze code, controls, and analysis before either blind run. Check only status, counts, and timing until both finish. Report any failure. A numerical change requires new seeds.

Use five controls for each task and budget.

- Use the frozen anchor selected over all checkpoints and fixed averages.
- Use the frozen winner among exponential and late averages alone.
- Always use the uniform average.
- Use the same candidates and anchor but maximize the improvement on a single pooled empirical table. Apply the same tolerance and preference.
- Exchange the selected model indices of adjacent fits. Use the recipient's own parameters throughout. This preserves the distribution of choices.

Charge the matched experiments for all eight averages, all model evaluations, both empirical tables, and the pooled comparison. Report measured construction and scoring times, additional memory, calibration cost, and the partner dependency. Distinguish the matched experiment from deploying one rule. A standalone fixed mean needs one accumulator and no probes. A deployed selector needs eight accumulators while training and one model thereafter. All deployment choices use one forward pass per new state.

## Test and Interpret

Use the original exact 256-step discounted return averaged uniformly over live starts. Report reset return separately. Compare the selector minus each control. Set individual differences within `1e-10` of zero to zero before clustering. Average adjacent differences for inference. Use 384 independent two-fit clusters, Student intervals with 383 degrees of freedom, and a separate percentile check from 200,000 common bootstrap samples of whole clusters. Use the [previous generator](../intervals.py). Both tails use `0.05 / 60`. Use the 167th sorted draw from each end. Count all 30 comparisons even when controls coincide.

Require nonzero standard error, positive means in both panels, and positive pooled lower bounds from both procedures for a gain. Define supported losses symmetrically. Count individual wins, losses, severe losses, the worst change and its location, and the mean of the lowest 39 changes. A severe loss exceeds 1 on cliff or inventory or 0.05 on lake, either on the live mean or from reset. A cluster is affected if either partner incurs one. Use the exact binomial upper limit with one-sided tail `0.05 / 30`. Require this below 5% as well as a gain to pass. The mean and risk families have separate error budgets. Sparse effects can defeat approximate mean intervals.

Within a cell, evidence for choosing per fit requires passing against the anchor and exchanged choices, with no supported loss to uniform or the restricted fixed winner. To claim a benefit from splitting replay also require passing against pooling. Recommend broader experiments only if evidence for per-fit choice spans at least two tasks and both budgets, risk clears the anchor comparison in all six cells, and no cell shows a supported loss to the anchor. These trials cannot change a public default. Report negative and inconclusive results, action regret, ranking concordance, optimal action hits, and gap error.
