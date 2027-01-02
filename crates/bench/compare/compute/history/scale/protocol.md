# Can a Mixture of Scales Reduce Local Regret?

The [sites experiment](../sites/README.md#where-did-the-losses-occur) found large errors at narrow changes even with samples in every affected region. Hold the observations fixed and test whether estimating a spatial effect at multiple scales reduces large local errors without sacrificing the return or the smooth regions.

## What Survived the Pilot?

The [screen](screen.md) fixed the candidates, sample sizes, and eligibility rules before the two pilot data sets. The fitting and screening sets each contained 256 independent laws per family. Only the evidence weighted mixture at 140 sweeps cleared the screen. It reduced the event count from 91 to 77 among 512 laws. On smooth tasks the count rose from three to eight, just inside the allowed increase. At 280 sweeps the original event count rose from 37 to 40. Neither the single scale search nor the equally weighted mixture passed at either budget. See [all gates](../../../../measurements/samples.md) (`screen.tsv`).

Use new development, validation, and blind roots. Keep both budgets. Compare the surviving class against the earlier fixed rule and a new tuned single scale baseline. Preserve the pilot choices separately. Do not use any pilot law for inference.

## Observations and Outcomes

Draw [the same two families](../sites/protocol.md#what-can-be-observed), including the independent random sign, center, and radius. Keep the [original dynamics](../sites/dynamics.rs), 21 ordered sampling sites, 42 other deployment positions, three stages, two conditions, three actions, and discount of 0.95. One direct sweep at a site buys 18 labels. It samples each state and action once. Use [fixed schedule B](../../../../measurements/samples.md) (`../sites/selected.tsv`) at 140 and 280 sweeps. This gives five or ten sweeps per site plus seven further batches of five or ten chosen by variance reduction using site counts alone. Use the [same indexed uniforms](../sites/protocol.md#what-can-be-observed) for all methods and both budgets. Each fit sees just the observations of its own task and budget. No family, width, sign, or peak location is available to the estimators.

Measure three outcomes per law and budget.

1. **All positions.** Train on the perturbed law. Evaluate under that law at all 42 deployment positions.
2. **Outside.** Evaluate the same fitted policy at deployment positions outside the open interval affected by the change. This tests spillover from a real change.
3. **Smooth.** Set the change to zero everywhere. Draw labels using the same uniforms, refit from scratch on those observations only, and evaluate at all 42 positions. This tests spurious responses to sampling noise.

At each position compute exact discounted return averaged over the six starting states. Average over the included positions within the law. Local regret is the difference between optimal legal return and the method's return at a position. The primary event is regret of at least 0.10 at **any** included position. Count a law once per method and outcome. This event can miss harm to a single starting state. The number of outside positions varies across laws. Weight laws equally.

## Model

The [screened menu](screen.md#candidates) uses the [earlier empirical planner](../sites/protocol.md#empirical-planning). For each site i and each of reward and transition probability, estimate an ordered action effect from half the difference of actions two and zero, averaged over the relevant states. Use six states for reward and the four with successors for probability. Regress each effect on an intercept and position with weights n equal to the site's sweep count. Let z be the residual in reward effect plus 0.2 times the residual in probability effect.

Consider a Gaussian bump with peak one, center at any deployment position, and standard deviation 0.018, 0.035, 0.070, or 0.14. Remove its linear trend using the same weighted projection on the sampling grid. Call the resulting function h. For each sign s compute a working log score with a noise parameter q.

```text
score = [0.11 s sum(n z h) − 0.5 (0.11)² sum(n h²)] / q²
```

Compute exp(score − maximum score), including a zero score for no bump. Within each width use prior mass 1/4 for no bump and 3/4 divided equally among 84 centers and signs. Average the signed residual function using these normalized weights. M combines the four width estimates with weights proportional to the total prior weighted likelihood at each width. E weights the four estimates equally. This is a working model for a single localized change. The score ignores differences in noise variance and the true changes have compact support. Centers lie on a known deployment grid. No inference covers locations between those positions. Use log sums with the correct reference score for each width. The common normalization cancels between widths. A zero residual gives zero signed estimate at every width. Weakly observed bumps can still carry substantial weight in noisy data.

At each deployment position keep the fitted linear slopes for rewards and transitions, centered at the weighted mean site. Add the estimated residual times the gain and respective amplitudes 0.086 and 0.12. The scoring amplitude 0.11 is the reward amplitude plus 0.2 times the transition amplitude. Apply these changes times action minus one to the corresponding pooled empirical means. Clip probabilities to [0, 1]. Solve by backward induction in double precision with lowest action index on ties. No evaluation reward enters the decision.

## Development

Tune separately by budget on the two families with equal weight. Use the same [screen ranking](screen.md#gates) on the new development laws. Filter on overall, outside, and smooth mean return within 0.0005 below B and outside and smooth event rates no more than one percentage point above B. Among eligible choices prefer the lowest overall event rate, highest overall return, then lowest index. If none qualify, keep the best unfiltered candidate and mark it ineligible for a recommendation. Use the following indices.

- **B** is index 0, the prior fixed planner at the current budget. Its triangular radius is 0.18 at 140 and 0.12 at 280.
- **F** selects from 0 through 44. Indices 1 through 5 are the triangular smoothers in [screen order](screen.md#candidates), including a duplicate of B. Indices 6 and 7 are the earlier covariance estimators. Index 8 fits only the linear trend. Indices 9 through 44 use one of the four Gaussian widths, in increasing order. Within a width the noise parameter runs over 0.10, 0.14, 0.18 and within each noise level the gain over 1, 1.4, 1.8.
- **E** selects from 45 through 53 and **M** from 54 through 62. Each uses the same nine noise and gain pairs.
- **Q** uses equal weights with M's noise and gain. **C** selects one Gaussian width at M's noise and gain with the same eligibility filter. **R** selects like F without any eligibility filter. **P** uses the pilot M indices 55 and 59 at 140 and 280 respectively.

Search the full menu once on development. Retain all scores and charge every candidate. Hold the chosen indices fixed on both families in validation and in both blind panels. Only M against B and M against F enter formal decisions. Retain both comparisons in the correction even if F selects B. All other contrasts, splits by width, individual cases, and tails are descriptive. Comparisons with B and F test complete estimators. Q holds the noise and gain fixed to examine how the mixture weights matter.

## Separation and Failure

Use [four locally committed roots](commitment.sha256) with the [pilot stream format](pilot.py). For each panel, family, zero based index and role take the first eight SHA-256 bytes of `scale/root/panel/family/index/role` starting with the least significant byte. The roles are `law`, `replay`, and `order`. Reject duplicate streams including reuse of pilot streams. These are internal commitments without external custody. The pilot screen served only to decide whether a larger test was worth the cost. A difference of five events out of 512 is just inside the pilot risk guard. The screen could admit a noisy winner.

Freeze the source inventory before development on 2,048 new laws per family. Lock choices by digest before validation on another 256 per family. Use validation for integrity checks only. Run two independent blind panels of 8,192 laws per family each. Keep outcomes sealed until both finish. Monitor completion, elapsed time, and checksums. Require every planned law, exact counts, and finite results. Preserve incomplete runs. A technical interruption before inspection permits a fresh directory with the same seeds and frozen inputs. A reproducible failure invalidates the panel and joint claims. Changes after outcome inspection are exploratory. New confirmation requires fresh roots.

## Decisions

The unit is one independent sampled law with its original and smooth observations, both budgets, and all policies. Within each family and budget pool the two blind panels equally to give 16,384 laws. Register eight pairs covering two families, two budgets, and two comparators. For each pair measure the three outcomes above. Keep all 24 comparisons despite shared draws.

Use 2% family error for 24 two-sided paired normal mean return intervals with probability 0.02 / 48 in each tail. Treat absolute return changes through 1e−10 as ties and leave zero variance mean comparisons unresolved. These intervals are approximate and conditional on development. Allocate the remaining 3% to exact binomial bounds for 48 discordant event rates, with 0.03 / 96 in each tail. For each outcome report the four paired event counts. Bound the risk reduction by subtracting the upper limit for new events from the lower limit for avoided events and conversely. The resulting simultaneous intervals are conservative. This correction does not require independence across outcomes or budgets. Give the paired risk difference standard error as a descriptive sensitivity check. It cannot alter the decision.

A useful reduction requires all of the following for each comparator.

- The lower limit on the overall event rate reduction exceeds one percentage point, with positive observed reductions on both panels.
- Outside and smooth risk reductions each have a lower limit above minus one percentage point.
- The lower mean return limit exceeds −0.0005 on all three outcomes.

Report separately when an upper limit excludes the required reduction or shows a violation of a return or risk guard. An inconclusive guard cannot establish harm. Require gains against both controls and eligibility on development to recommend M for a setting. Require all four settings to recommend across these distributions.

For planning, at paired standard deviation 0.003 the mean half width is about 0.000078. If 5% of laws avoid an event and 2% gain one, a first order approximation gives a conservative risk difference half width near one percentage point. For 492 avoided and 164 new events among 16,384 laws the exact adjusted lower limit is about 0.01272. For 500 avoided and 250 new it is about 0.00731. Much smaller gains, or guard effects near one percentage point, can remain unresolved. Power to pass all guards and settings can be much lower than the power of one test. Report the worst changes in return, the mean of the worst 820 changes, and the largest local regrets. Also report the number of outside positions and largest regret at an individual starting state descriptively. The results do not establish safety at every position or on other distributions.

## Costs and Checks

Report data generation, extra smooth tasks, model search, fitting, planning, exact evaluation, and deployment work separately. Use one local CPU worker. Measure component costs separately from collection and review. Fit times include planning. Count planning actions separately. Development shares work across candidates. Later panels fit each method separately, even for duplicate indices. A single deployment uses only 2,520 or 5,040 labels. Match samples across estimators. The search has 45 indexed entries for F including B and its duplicate, and nine each for E and M. Q uses the same four widths and M's hyperparameters. F can cost less to fit. After planning, each policy needs just one action lookup per state on the grid. Validate the chosen schedules, predictions, and returns by independent calculations for the first law of each family on every panel. Check all policy values by forward occupancy and backward induction. Preserve the original records, verify a separate backup, and reproduce deterministic outputs from a clean source copy.
