# Test Variation Near Its Threshold

The [last comparison](../README.md) never observed a disagreement count between 143 and 308. Variation needs 198 to enable Escape. Test seven new target laws around this gap. Keep every decision rule frozen. The study measures where Variation activates, what it gains, and what it gives up.

## Fresh Panels

Use intended motion probabilities 0.88, 0.86, 0.85, 0.84, 0.83, 0.82, and 0.80 in this order. Use histories 2000 through 2095 and 2200 through 2295. Keep the [original design](../protocol.md) with 12 offsets, three menus, and both caps of 96 and 768 calls per state. Include identical libraries and unchanged policies. The collector replaces only the law array in a temporary copy.

Use the same 1,184 calibration draws per history and law for all rules. Record minimum and maximum disagreements and the fraction of calibrations meeting the exact condition `6 * disagreements >= 1184`. Count each calibration once, regardless of the number of search offsets, caps, or menus. Distinguish passing the threshold from actually changing a command.

## Paired Outcomes

Compare Escape, Fall, and Variation with Guard. Compare both restrictions with Escape. Report results separately by panel and law, by cap, and over the full grid with equal weights. Keep all starts in the 37-state average and report reset at state 36 separately. Compare return, completion, and probability of any fall over 64 steps. Compute paired standard errors over history means. Count wins and losses at tolerance 1e-8.

Retain the severe reset threshold of expected return below −1,000. Also report the probability of staying at reset for the entire horizon, including falls that lead back to reset. A fixed primitive with one-step probability `q` of remaining there has probability `q^64` of staying throughout. Use the exact transition law only in evaluation. Report wins and losses forgone, and the cost of blocked substitutions at reset.

Check whether both panels contain laws with partial activation and whether either restriction produces losses to Guard. A zero count applies only to these histories. Do not adjust the threshold or pick a new rule from these outcomes.
