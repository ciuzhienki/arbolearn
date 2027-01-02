# Which Estimators Merit a Larger Test?

This is an exploratory screen. It cannot establish a benefit or supply confirmatory observations. Keep the design, candidate menu, and pass rules fixed before running the two screen panels.

Use independent fitting and screening samples of 256 [site laws](../sites/protocol.md#what-can-be-observed) per family each. Use the [fixed schedule B](../../../../measurements/samples.md) (`../sites/selected.tsv`) and the same data for all estimators at each budget. Always score the original policy outside the open interval affected by the change as well as over all positions. Also set the shift to zero, sample again with the same uniforms, refit, and evaluate over the entire resulting smooth law. This is an extra evaluation expense. It provides no deployment labels.

The event of interest is a local regret of at least 0.10 at any deployment position, measured against the exact legal optimum and averaged over six starts there. Report it separately over all positions, outside the change, and on the smooth law. Weight the two families equally within each budget.

## Candidates

Use the original B estimator as the reference. Compare a tuned single scale F, an equal mixture E, and a mixture M weighted by evidence in the samples. The latter two mix local effects before planning. No estimator knows the law family, width, center, or sign.

For F include B, triangular radii 0.06, 0.09, 0.12, 0.18, and 0.24, the two previous covariance smoothers, a linear trend, and the four individual Gaussian scales described below. Fit the ordered action effects in [the earlier planner](../sites/protocol.md#empirical-planning). Regress the site effects for rewards and transitions separately on an intercept and linear trend with sweep weights. Use reward effect plus 0.2 times transition effect to score a localized change. Allow a bump of either sign at each of the 42 deployment coordinates, with standard deviations 0.018, 0.035, 0.070, and 0.14. Remove a fitted line from each bump too. Compare fitted squared errors assuming amplitude 0.11. Use a prior mass of one quarter for no change, uniform over the other possibilities. Tune working noise over 0.10, 0.14, and 0.18 and fitted bump multipliers over 1, 1.4, and 1.8. Use reward and transition amplitudes 0.086 and 0.12. Retain the linear trends in every fit of this model.

## Gates

1. Within each budget and class admit a candidate for ranking on the fitting sample only if none of its three mean returns trails B by more than 0.0005, and neither its outside nor its smooth event rate exceeds B by more than one percentage point. Choose the lowest overall event rate, then the highest mean return, then the earliest index. If no candidate qualifies, keep the best by that order as a diagnostic and mark the class ineligible.
2. Apply the same return and risk limits on the independent screen to each chosen candidate. Also require the overall event rate to fall by at least one percentage point against B. Make no change to any tuning choice based on screening.
3. Proceed only if a class clears both gates on at least one budget. Retain both budgets and families in any larger study. If only F clears, make improvement over B the main question. Treat E and M as tests of additional value over a tuned single scale. Include every failed gate in the report.

The two samples size the larger study and screen ideas. Use new roots and freeze a separate protocol before any formal development, validation, or blind data. The original development and blind samples from the site experiment supply no observations.
