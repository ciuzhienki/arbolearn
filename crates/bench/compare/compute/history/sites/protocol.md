# Where Should the Next Observations Come From?

The [center probe](../twins/README.md) used a known peak. Here the location, direction, and width of a local change are unknown. Does using observations to choose the next sampling sites improve actual return over a tuned design fixed before observing this task? Does it matter which task supplied the sampling schedule?

## What Can Be Observed?

Use the [Ramp and Load laws](../twins/protocol.md#worlds) with their four independent coefficients and the same three stages, two conditions, three legal actions, and discount of 0.95. Replace the change in transition probability at location x by

```text
sign × 0.12 × (action − 1) × max(0, 1 − ((x − center) / radius)²)².
```

Draw the center uniformly in [0, 1), the sign uniformly from {−1, 1}, and the radius uniformly from {0.045, 0.18}, independently. Keep the truncation at the boundaries. Each task uses just one sign. Neither the family nor any hidden parameter enters a deployable decision. All algorithms know the ordered coordinate and action numbers. They can revisit any site and observe all actions. This setting tests where to sample with a simulator that accepts direct queries.

Offer 21 sites at (2j + 1)/42 for j from 0 through 20. Deploy at 42 other positions (2j + 1)/84 for j from 0 through 41. No policy observes a label at a deployment position. The narrow change reaches only one or two candidate sites. A seven site floor can miss it altogether. One sweep samples each of 18 state and action pairs at one site once. Record reward and the next condition except at termination. An allocation buys exactly 140 or 280 sweeps, or 2,520 or 5,040 labels. Pair the draw for sweep i at site j and row k by the [indexed generator](../task.rs) at (21i + j)18 + k. Use separate streams for the task, the independent donor, and the random site order. Budgets share prefixes at a given site. Recompute each budget's schedule from scratch.

## Empirical Planning

Use double precision throughout. Estimate reward and probability of condition one from observed means. Ignore the terminal successor. Solve by backward induction, choosing the lowest index on ties. Test six planners in this order.

1. Pool counts across the sites for each state and action.
2. Fit the same means locally with a triangular kernel of radius 0.18. Multiply site counts by max(0, 1 − distance / radius), then normalize. If no weight remains, use the nearest sampled site.
3. Use the shared action effect below with a triangular kernel of radius 0.12.
4. Use the same effect with radius 0.18.
5. Use the same effect with covariance smoothing at length 0.075 and noise 16.
6. Use the same effect with covariance smoothing at length 0.12 and noise 6.

For the shared effect, at each site take half the difference of action two and action zero, averaged over the six states for rewards and four states with successors for successor probabilities. Subtract the corresponding pooled effect. Smooth the two residuals separately. At prediction time add (action − 1) times each fitted residual to the corresponding pooled mean, clipping probabilities to [0, 1]. This model assumes that the ordered actions share some spatial structure across states. It does not know the family or peak.

Use a working covariance between x and y of 16 + 12(x − 0.5)(y − 0.5) + exp(−0.5((x − y) / length)²). Start each residual estimate at zero. Condition on each sampled site's residual in increasing site order using the noise divided by site count as observation variance. For a conditioning site j, divide covariance column j by the sum of diagonal j and observation variance. Add this vector times the prediction error to the estimated means. Subtract its outer product with covariance row j from the covariance. The working covariance provides a score for design and smoothing. It ignores variation of the Bernoulli variance with the unknown probabilities. It gives no calibrated guarantee about the data.

## Choosing Sites

Use one random permutation per task for extra sweeps and random subsets. Sort the 21 indexed draws from the order stream. Cycle a grid evenly, assigning remainders to earlier sites in its order. The four basic fixed schedules are as follows.

- Sample the centers of seven consecutive triples of sites.
- Sample the other 14 sites.
- Sample all 21 sites in the permuted order.
- Spend half on the seven centers and half on the first seven sites in the permutation.

Four other fixed schedules minimize a variance criterion greedily. Start with seven centers or all 21 sites, spending half or three quarters of the budget evenly. Add seven equal batches. Recompute the working covariance C over the sites with length 0.075 and noise 16 after every batch. For batch size b, choose site k maximizing the sum over j of

```text
weight(j) × C[j,k]² / (C[k,k] + 16 / b).
```

Use unit weights for these four schedules. They depend only on counts. Among scores within 1e−10 of the maximum, choose the site with highest order draw. Choose the first site on a remaining tie.

Cross the two initial grids and two budget fractions with four ways to adapt. Each keeps the seven equal batches and reads only the observations already purchased. Write r and p for the fitted effect residuals at a site.

1. Fit residuals with triangular radius 0.10. Choose k maximizing (1 + 30 |r + 0.2p|) divided by one plus its sweep count plus the sum of counts weighted by max(0, 1 − 0.4 |j − k|).
2. Use the covariance criterion weighted by estimated ambiguity with scale 0.03.
3. Use ambiguity with scale 0.012.
4. Use the covariance criterion with weight (1 + 50 |r + 0.2p|) / sqrt(C[j,j]).

For covariance scores fit the effect using the design covariance. For ambiguity, solve the fitted table at site j. For each state and each action other than the best, let d be the distance between their indices and g the gap in fitted action value. Set s to the scale times sqrt(C[j,j]). Sum d × exp(−0.5(g / (d s))²) across these alternatives, add 0.1, and divide by sqrt(C[j,j]). This favors sites where more data might change a close decision.

## Selection and Controls

Tune separately for each budget, averaging the two families equally. Use the mean exact return on development at all 252 deployment starts. Break ties within 1e−10 of the maximum by design order, then planner order. For initial designs use seven centers before all sites, half before three quarters, then the listed score order.

- **B** selects the best fixed schedule and planner jointly from eight schedules and six planners.
- **A** selects the best of the 16 adaptive schedules with B's planner. This holds smoothing fixed for the primary comparison.
- **D** uses the same rule as A on an independent donor task drawn from the same family. Share only the order stream, keeping the starting allocation and tie breaks identical. Transfer the donor's final site counts and buy those observations from the primary task. Deploy B's planner on these primary observations. D requires the donor draws and work in addition to the primary budget. A against D tests matching to this law and its random observations together.
- **X** uses a donor with the same law as the primary task and fresh observations. X and D share the same donor uniforms. A versus X tests matching the observation noise at a fixed law. X versus D changes the donor law while holding its uniforms fixed. Both use the same order stream and final planner as A. Each donor needs extra labels through the sixth batch to choose the seventh. Count that cost separately.
- **R** keeps A's schedule and tunes its planner. **T** tunes adaptive schedule and planner jointly.
- **K** knows the hidden center and spends half evenly across all sites and half at the nearest site to the peak, tuning its own planner. K is a diagnostic. The exact optimal legal policy supplies the upper bound.
- Score the four basic fixed schedules, the variance schedule with A's initial design, and the first adaptive rule with that same initial design, all using B's planner. Also score pooling and local smoothing on B's schedule.

Report all development scores, chosen settings, and validation results. Only A against B and A against D enter decisions. All remaining comparisons are descriptive. This limits the scope of the conclusions to these choices, including any selection error. If B selects pooling, redistribution still changes the empirical means, but no fitted action can vary by location.

## Separation

Two exploratory samples of 256 and 384 laws informed the menu and power estimates. Use [four new roots](commitment.sha256). For each panel, family, index, and role, take the first eight SHA-256 bytes of `sites/root/panel/family/index/role` starting with the least significant byte. Use roles `law`, `replay`, `other`, `donor`, and `order`. Reject duplicate streams. Draw the seven law variables in the order u, v, w, z, center, radius, sign using the indexed generator. The lower half selects the smaller radius and negative sign.

Freeze the source inventory and protocol before formal development. Use 512 fresh laws per family for development. Lock the choices by digest before 128 further laws per family for validation. Inspect validation only for integrity. Follow with two independent blind panels A and B of 4,096 laws each per family. These panels have fresh laws from the same two distributions. They do not test transfer to a third family. Keep all blind outcomes sealed until both panels finish. These are local commitments without an independent custodian.

Require the entire fixed sample, finite results, exact budgets, and complete records. Preserve failures. A technical interruption before outcome inspection permits a fresh directory with identical seeds and frozen inputs. A reproducible failure invalidates the panel and joint conclusions. Changes after inspecting blind outcomes are exploratory. Any further confirmation requires new roots.

## Decisions

The unit is one sampled law with its primary and donor observations and both budgets. Score expected discounted return under the true primary law. Average equally over six starts at each position, then over the 42 positions. For each pair collect the difference in overall return and the worst decline across the 42 position means. Check both directions. Count a severe decline of 0.025 or more in overall return and a local decline of 0.10 or more at any position separately, at most once per law for each criterion and direction. The latter threshold is four times the overall margin and protects against a large concentrated loss. Neither criterion protects every individual start.

Each of eight comparisons uses 8,192 paired laws pooled equally over panels. Treat absolute differences in overall return through 1e−10 as ties. Compare losses directly to the two risk thresholds. Allocate 2% family error to eight two-sided paired normal mean intervals and 1.5% each to overall and local risks. Use exact binomial intervals with 0.015 / 32 in each tail for each risk in both directions. Keep all comparisons in the correction despite shared budgets and controls.

Require a lower mean limit above 0.0005, positive means on both panels, and upper risk limits below 1% overall and 5% locally for a useful gain. Reverse for a useful loss. Require the mean interval strictly inside ±0.0005 and both risk limits below their thresholds in both directions for practical equivalence. Equivalence here allows rare local losses and says nothing about safety at a particular position. For example, a loss of 0.10 at one of 42 positions on 4.5% of laws with no other changes would cost about 0.000107 on average. A zero sample variance leaves the mean undecided. Report separately when the upper mean limit is below 0.0005, or a risk lower limit exceeds its threshold. A failed upper risk gate alone does not establish unacceptable risk. Recommend adaptation across these settings only for eight useful gains. Report worst cases, means of the worst 410 changes, absolute regret against the legal optimum, and results by radius descriptively.

Normal intervals are approximate and conditional on the frozen choices. At a paired standard deviation of 0.009 the mean half width is about 0.000301. A true gain of 0.000884 gives about 80% power on the mean criterion. At zero difference the mean equivalence criterion alone has about 95.5% power. Upper risk gates allow at most 53 overall and 345 local events. Lower limits identify excess risk from 114 and 477 events respectively. Joint power can be lower. These tests can miss smaller gains and losses, effects in subgroups, and failures between deployment positions.

## Costs and Verification

Report sweep and label counts, allocation rounds, planner calls, exact scoring work, and timings separately. The paired harness generates shared indexed draws ahead of time. Each learner can use only the purchased prefixes. Time panel collection separately from the components. Retain the original records and check an independent backup. Require a fresh replay to reproduce deterministic records and decisions. Check every policy value by both forward occupancy and backward induction. Independently check selected jobs from every family and panel against the written laws, observations, allocations, and exact returns.
