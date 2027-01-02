# Does Holding Out Transitions Pay for Itself?

In the [missing region study](../regions/README.md), ranking averages on the learner's own samples gave optimistic estimates. Independent observations could improve ranking, but reserving them reduces training. Test both effects at a fixed total transition budget. No rule may inspect outcomes in the unobserved region.

## Budget and Data Flow

Use the two [nonlinear tasks and layouts](../regions/protocol.md) unchanged. Each fit samples five anchors at 0, 1/4, 3/4, 1, and either 1/8 or 7/8 with equal probability. One sweep collects one transition for each action at each observed state, or 90 transitions. Withhold the entire open interval from 1/4 to 3/4. Only offline scoring uses its 16 midpoints and 96 starts. Both tasks are known from the previous experiment.

Reserve one quarter of the budget, fixed before collection. This gives three training sweeps per reserved sweep and keeps both endpoints on target copies. Do not tune the fraction. For a given task and layout use independent training and validation streams X and V. At each budget use V only after capturing all candidates for the reduced fit.

| Total Sweeps T | Training Sweeps N | Reserved Sweeps | Training Transitions | Reserved Transitions | Total Transitions |
|---:|---:|---:|---:|---:|---:|
| 336 | 252 | 84 | 22,680 | 7,560 | 30,240 |
| 672 | 504 | 168 | 45,360 | 15,120 | 60,480 |

At each budget, train on the first N sweeps of X. The full learner consumes that prefix followed by the first T−N sweeps of V in order. Its parameters, optimizer, target, and averages stay separate from the reduced fit after branching. The short full branch cannot affect the long X prefix. The two budgets share prefixes of both streams. Across both budgets each paired job samples 672 distinct sweeps and performs 504 + 84 + 168 = 756 learner updates.

Reuse [Huber training](../learn.rs), Adam at 0.004, and target copies every 28 updates. For endpoint M in {N, T} read nine checkpoints at `M/3 + jM/12` for `j = 0..8`. At the reduced endpoints, six of nine reads with spacing 21 and four of nine reads with spacing 42 fall outside target copy steps. Full fits use spacings of 28 and 56 after copies. This keeps relative checkpoint times fixed. The difference between fixed choices at N and T includes training length, target phase, the absolute averaging window, and potentially different development winners.

## Choices and Controls

Use the same [seven averages](../average.rs) in order. Average all nine uniformly, apply exponential averaging with incoming fraction 0.25 or 0.5, or average the last two, three, five, or seven. Freeze a fixed choice separately by task, budget, and endpoint using the largest mean exact return on observed development starts. Prefer the first within 1e−10 of the maximum. Validation and blind fits cannot change these controls.

For any per-fit choice, score all seven greedy policies on the same 30 observed starts. Run backward induction using only pooled sample means of rewards and successor counts in the designated sweeps. Prefer the corresponding fixed choice within 1e−10 of the best estimated return. Otherwise take the first within tolerance. Neural actions use single-precision scores and lower-index tie breaking. No online choice sees a true probability or test outcome.

The candidate H ranks the reduced fit on all reserved sweeps V. Compare H against nine controls on each task and budget.

- **Matched reuse** ranks the same reduced candidates on every third sweep of X, starting with sweep three. This uses exactly as many observations as H and spans the full training period.
- **Pooled reuse** ranks the reduced candidates on all N training sweeps. Compare also against the reduced fixed winner and uniform average.
- **Full training** uses all T sweeps for updates. Compare against its separately tuned fixed winner, uniform average, and ranking by pooled reuse of all T sweeps.
- **Local and quadratic tables** use all T sweeps to compute empirical optimal Q on the anchors, then apply the [same interpolation rules](../regions/protocol.md) as before.

All reduced methods share the same training data, reserved observations, and candidate predictions. Methods that ignore reserved samples still pay for them in the matched comparison. Full methods spend them on training or planning. All neural options deploy one forward pass per state. Report standalone costs when fixed methods omit probes and unused samples. Every selector uses the development winner to break ties and shares that development expense. Charge development, validation, sampling, training, candidate evaluation, selection, deployment, offline scoring, and review separately. Reusing stored predictions avoids duplicate calls in paired comparisons. Rotate neural inference order and alternate which table runs first using layout bits above the support bit.

## Separation and Commitments

Commit the source digest and four independent random 128-bit roots before fitting. For each job take the first eight SHA-256 bytes in little-endian order over `holdout/root/panel/task/index/role` with roles `training`, `reserved`, `initial`, and `layout`. The low layout bit chooses the right extra anchor when set. Reject repeated 64-bit streams across roles, tasks, panels, and earlier history studies.

Use 64 new development fits per task to lock both sets of fixed controls. Record their digest before the independent validation panel of 64 more fits per task. This panel checks observed-state estimates and procedures with no retuning or stopping. Neither panel produces any missing-region scores. The validation panel is separate from the per-fit V stream. Collect two blind panels of 1,024 independent pairs per task with two local workers. Inspect only timing, status, and hashes until both finish. This is an internal blind. Release the roots with the results.

## Inference and Interpretation

Use exact discounted return averaged over the 96 unobserved starts. All changes are H minus the control within a fit. Differences within 1e−10 of zero count as ties. Decompose the net effect against full fixed training into `H − fixed(N)` and `fixed(N) − fixed(T)`. Report the same components against pooled reuse. Report training and missing-region returns, stage-zero returns, optimal-action regret, hits, selection frequencies, signed estimation errors, severe declines, and worst cases. Independent V makes each candidate's estimate independent of its training draws conditional on the fitted policy and layout. Selecting the highest estimate can still be optimistic.

Pool 2,048 paired fits, conditional on the fixed development choices. No control exchanges information between fits. Apply the [36-comparison rule](../shrink/stats.py) with family error 5%, half on two-sided normal intervals and half on 72 one-sided exact risk limits. Add paired percentile intervals from 131,072 bootstrap draws with equal panel weights and 1,024 fits sampled within each panel using common indices from Python `Random(8417)`. Inverse empirical percentiles at the same mean adjustment give the 46th smallest and 46th largest draws. Budgets and controls are dependent. Mean coverage is approximate.

A useful gain requires both mean lower limits above 0.0005, both panel means positive, and a severe loss upper limit below 1%. An absolute decline of at least 0.025 is severe. At this sample size at most six severe losses can pass. Apply the reverse rule for losses. Require both intervals inside ±0.0005 and both risk limits below 1% for practical parity. Retain repeated controls in the adjustment if development selects uniform. Flag mean wins, losses, or parity that miss their risk thresholds. Among remaining cases, label upper limits both below the useful margin as no useful gain. Leave the rest open.

Descriptively count declines of at least 2.5% of the difference in expected return between the best and worst policies. Compute this range offline on the four common anchors with equal weight on the three stages and two conditions. Also report observed-state ordering accuracy, best-candidate hits, and top-action ties. Keep these diagnostics outside the decision rules.

The earlier [intervals](../../../../measurements/samples.md) (`../regions/contrasts.tsv`) imply planning standard deviations around 0.003 to 0.005 for differences against fixed averages and 0.006 to 0.009 against tables. This uses the reported normal half width times √2048 divided by 3.227, assuming independent fits and excluding exchanged indices. With standard deviations of 0.006 and 0.012 here, adjusted half widths would be about 0.00045 and 0.00090. Approximate 80% power for one normal mean gate requires true gains near 0.00106 and 0.00162 respectively. Joint power and power after risk checks can be lower.

Require gains in all four cells over matched and pooled reuse to support independent ranking. Require gains over both reduced static choices and all three full neural controls to justify reserving observations for neural selection. Also require gains over both tables everywhere before recommending the extra neural computation in this setting.

Conclusions concern a quarter held out with these checkpoint schedules. Smaller effects and different splits may need a separate experiment.
