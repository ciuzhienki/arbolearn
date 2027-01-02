# Shared fitted Q at unannounced stops

This is a retrospective spending screen. The [Triangle results](../triangle/)
and the [earlier fitted Q comparison](../lspi/) were known when the question
was chosen. Freeze this plan before reading individual archived outcomes for
the comparison. Freeze the reader and inputs before computing paired scores.
Only the existing compute-triangle records enter. Use no new observations,
fresh H14 training, tuning labels or hyperparameter search.

## Identical evidence

Use all 224 histories per task in their committed order. Follow the original
[Triangle protocol](../triangle/protocol.md) for the fixed action mask, five
anchors, stopping dates, H14 controls and exact evaluation. Each sweep reveals
one action and binary outcome per state. Retain all three legal actions for
backups and decisions. Recover reward in cents from each logged outcome using
the [original payoff coding](../lag/replay.rs). Stage two has no continuation.
Use the archived layouts and draws throughout. Layout alternates with offset
in this archive. No earlier LSPI histories or stream assumptions carry over.

At each stop apply exactly the [FQI rule](../lspi/protocol.md#readouts).
For each action fit (1, X, S, T, XS, XT) with X = 2x − 1, S = 2s − 1 and
T = t − 1. Use eight simultaneous fits from zero, unit diagonal shift on
cumulative sums including intercepts, discount .95 and no clipping. Greedy
actions use the lowest index within 1e−10 of the maximum. The assessor alone
uses transition probabilities. H14 retains its single-precision training
inputs and exact tie order. These are comparisons of complete procedures.

Recompute FQI using 44-digit arithmetic on three action blocks. Cross-check
against the registered native implementation on these same inputs before
reporting. Require identical greedy decisions on every round, coefficients
and final scores within 1e−8 and the original numerical gates. Reproduce
control means to 1e−10 and verify policy returns by both backward induction
and forward occupancy. Stop on any mismatch or missing fit.

## Spending rule

The primary reference is **Triangle**, the H14 online average that receives
no deadline. Report two descriptive references fixed for their entire cells.
Best uses the archived choice with advance knowledge of the horizon.
Quadratic had the highest published planner mean in every cell. Retain their
archived greedy decisions. No control is selected per history.

Take FQI minus each control in exact mean discounted return over all 30
observed starts. Treat absolute differences up to 1e−10 as zero. Report the
paired mean, standard error, means of consecutive halves, wins, ties, losses,
worst difference, mean of the lowest twelve, and count at or below −.025.
Count histories affected at either stop and both stops. Report action regret,
optimal hits and decisions without local observations. Early and late stops
share their history and give no extra independent replicates.

Adopt Triangle's development rule. Both half means must exceed −.0005 and
the full mean must exceed −.0005 by more than one paired standard error.
Flag gains separately at +.0005 by the same rule. Allow at most two severe
losses per cell. Only if **all four** primary cells pass both the mean and
risk rules should a new paired timing and qualification study be considered.
Show the other contrasts without allowing them to change this decision.
No outcome here establishes formal superiority or a bound on population risk.

## Engineering scope

Count each prefix once through the late stop, including both fitted readouts.
Separate sample counts, H14 optimizer steps and target copies, FQI solves and
deployed parameter bytes. The two historical clocks used different hosts
and scopes. This comparison cannot measure an end-to-end speed ratio.
A new study would require fresh pairs, one host, equal thread budgets,
matched data, and separate measurements of accumulation, training,
readout, export and prediction. There is no held-out coordinate test here.
