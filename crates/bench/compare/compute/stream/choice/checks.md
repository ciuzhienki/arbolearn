# Diagnostic Controls before Calibration

The [primary protocol](protocol.md) specifies the 30 comparisons, the coverage and variation screen, and every decision criterion. These additional diagnostics follow independent protocol review. They have no effect on the screen or primary decisions. Run and report them regardless of the signs of any effects.

## Can the Same Data Avoid Training?

Pool the two empirical tables. Starting with zero values, run 256 synchronous value iteration steps on all observed legal actions. Each empirical action backup averages the sampled immediate reward plus the recorded discount times the current successor value. At the last update take the first legal action within `1e-10` of the maximum in each state. Evaluate this stationary policy like every neural policy. It requires no fitted weights, no neural evaluations, and no selection data. A stored action per state suffices for deployment. Report the cost of replay construction and tabular planning separately. This comparison applies only to these small tasks with full coverage.

## Is the Split a Conservative Threshold?

Writing the lower of two estimated gains as their mean minus half their absolute difference shows why this rule can favor a low-variance candidate. It can miss a better, noisier model. The mean of two fitted returns can also differ from the return under pooled transitions.

For each task and budget, count how often calibration chose a different model index from the anchor. Using only the pooled estimated gains on the same 192 calibration fits, find a nonnegative threshold giving the closest switch count. Count strict increases over `1e-10` and over each distinct larger observed gain. Break count ties by the larger threshold. Keep the pooled choice exactly when its maximum estimated advantage exceeds that threshold. Otherwise keep the anchor. Save all six thresholds before opening the new panels. Report the realized switch frequencies again on those panels. Reusing calibration data cannot guarantee matching frequencies out of sample.

## Risk and Variation

The risk unit is an adjacent pair of fits. A loss crosses the threshold if either the uniform live-state mean or the return from reset falls by more than 1 on cliff or inventory, or by more than 0.05 on lake. Use the union within each seed, then within its pair. The one-sided limits at zero, seven, and eight affected pairs out of 384 are approximately 1.65%, 4.83%, and 5.22%. Seven pairs pass this gate. Eight do not.

The calibration screen protects against spending a new panel on identical decisions. It does not guarantee power. Even 24 nonzero cluster differences of equal magnitude, with 18 positive and six negative, yield a Student statistic of about 2.5. Report the number of nonzero pairs and the single-fit standard error on the non-exchange comparisons as descriptive checks. The primary calculations use adjacent pairs throughout. Failure to pass does not establish equivalence or inferiority.

Report the full experiment cost separately from standalone deployment. Calibration rebuilds the replay from its original seeds and reads existing forecasts. Only the two new panels train models. A fresh checkout can recreate the calibration inputs with the preceding [driver](../guard/README.md). The two tuned controls share fitting and validation costs. Do not add those costs over controls or prefixes.
