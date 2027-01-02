# Learn When to Bootstrap

A prediction at the end of one observed edge can be badly biased. Following a longer path can add noise or model error. [`ReturnFit`](../../src/rl/returns/_adaptive/_fit.rs) uses separate reference outcomes to learn how much weight to put on each stopping depth. The caller provides the task discount and a limit on available decisions. There is no additional exploration rate, smoothing constant, or fixed trace decay.

## Freeze Weights Before Labeling a Batch

1. Start a fit with `ReturnFit::new(limit)`, where `limit` is a `NonZeroUsize`. Freeze the policy, critic, and model. The first `fit.freeze()` gives a one-step plan.
2. Save `plan.forecast(&rows, gamma, value)?` for each calibration start. The [forecast](../../src/rl/returns/_adaptive.rs) includes the target computed at the time and all candidate estimates. Use one independent episode per start where possible.
3. When a reference arrives, call `fit.observe(forecast, reference)?`. Use an exact value or a separate rollout from the same start under the target policy. Match the first action for an action value. If no independent reference exists, retain the current plan.
4. Freeze the fit again and run `plan.targets(&rows, gamma, value)?` on fresh chronological data before shuffling. For one start, read `forecast.target()`. A new observation cannot change an existing plan or its labels. Refit when the prediction or data distribution changes.

A time limit preserves the actual final observation. A terminal reward closes the path. Only the caller knows whether a reference is independent. Comparing each horizon to the completed **same random path** can give its longest forecast zero error even when its variance is large. The [regression tests](../../src/rl/returns/_adaptive/_tests.rs) include an independent fair sign for which the shorter estimate is exact in expectation. Treat overlapping starts from one episode as a group when splitting data.

## Estimate Correlated Errors

The candidate horizons are powers of two up to the limit, plus the exact limit. A cut shortens all longer candidates to the same available path. For each start, let `e[i] = G[i] - reference`. For scalar rewards the fit tracks the population mean `b` and covariance `C` of these paired errors with an online centered update. The mean squared error of a nonnegative mixture `w` with unit total mass is

```text
loss(w) = (wᵀ b)² + wᵀ C w
```

For several players the fit averages this loss across fixed player coordinates. The diagnostics `scaled_bias()` and `scaled_covariance()` share one error scale to keep products finite even near the limits of `f64`. An independent, conditionally unbiased reference adds its variance to the loss of every mixture. A biased reference changes the optimum.

The solver separately accumulates the terms that distinguish candidates. For each player and start, choose the error `r` closest to zero and form differences `d[i] = e[i] - r` directly from the forecasts. The matrix entries `d[i] d[j] + r (d[i] + d[j])` remove a common `r²`, a constant because the weights sum to one. An identical error at every horizon contributes nothing to this matrix or its scale. This protects a preference learned from errors [1, 0] when the next errors are both as large as `f64::MAX`. The [numerical tests](../../src/rl/returns/_adaptive/_tests/_extreme.rs) cover both sample orders and a large error shared by one player.

The fit first checks the best single horizon. If moving weight to any other horizon has a nonnegative directional derivative, convexity guarantees that the single horizon already minimizes the estimated error. Otherwise the fit compares every pair, then refines the mixture with a bounded number of transfers. If the solver reaches the final transfer, it can also adjust one horizon from the previous pair. It keeps the joint step only if all weights remain nonnegative and the estimated loss falls further than with the pair alone. Singular cases keep the ordinary pair update. The numerical solver can stop short of the exact optimum. With `K` candidates, the fit stores `O(K²)` numbers and processes a scalar reference in `O(K²)` work.

A [sparse example](../../src/rl/returns/_adaptive/_tests/_extreme.rs) repeats a terminal forecast with errors `[1, -1, 0]` 256 times and adds one live cutoff with errors `[0, 1, -1]`. Both errors vanish at equal weights. When two longer horizons reach the same cutoff, only their combined weight matters. The [fixed-policy comparison](../performance/returns/solver.md) checks how the final transfer affects prediction on fresh paths.

[Research on compound returns](https://proceedings.mlr.press/v235/daley24a.html) compares variance at matched contraction. [Stochastic ensemble value expansion](https://papers.neurips.cc/paper_files/paper/2018/hash/f02208a057804ee16ac72ff4d3cec53b-Abstract.html) combines different model rollout depths. Our plan learns one mixture for a distribution of starts using measured joint errors. Its objective permits the effective bootstrap discount to change. These results give no universal policy improvement guarantee.

## Use the Same Edges as Search

`plan.edges(path)?` accepts pairs of [`Backup`](../../src/utility.rs) and leaf value. Include all task and learner discounts in each edge. Stop the iterator before reset. A simulated edge may follow an observed edge directly.

| Path | Edge | Value at a Live Cut |
|---|---|---|
| TD or a sampled search path | `step.backup(gamma)` or the model edge | Successor prediction |
| Tree Backup or Retrace | `Trace::edge` with unit trace decay | Recorded successor Q, cancelling the sampled correction at that depth |
| V-trace | Apply [`VTrace::edge`](../../src/rl/returns/_vtrace.rs) to `step.backup(1.)`, then multiply the resulting discount by `gamma` | Next state value |
| Centered advantage | `trace.advantage_edge(step.backup(1.), gamma, next)` already includes `gamma` | Zero residual |

For an action trace with no recorded successor at the final cutoff, pass the original final edge with its successor value. The [existing correction rules](equivalence.md) still determine which policy an estimate describes. Combining horizons does not remove the need for behavior probabilities.

`plan.n_step()` selects the single candidate with lowest calibration loss. For a path mixture, `plan.lambda(d)` gives the conditional probability of continuing past depth `d`, equal to the mass strictly after `d` divided by the mass reaching `d`. Reset depth to one for each new start. `forecast.bootstrap()` gives the weighted sum of the actual continuation discounts. It measures sensitivity to a unit shift of all leaf predictions with fixed edges.

All forecast paths reduce the continuation discounts with the same weighted mean as the targets. This preserves an identical live discount when every horizon reaches the same time limit, including discounts so small that weighting one term in isolation would round it to zero. There are at most `usize::BITS + 1` horizons, so the diagnostic uses one fixed-size stack buffer per pass.

## Apply a Plan to Fresh Model Searches

Pass the frozen fit to [`planner.recurrent().with_return_plan(&plan)`](../../src/rl/planning/_model.rs). Each arrival at a decision folds the appropriate share of the successor value into the reward. The [remaining discount](../../src/rl/planning/_lambda.rs) carries the conditional probability of continuing. A chance afterstate consumes no decision. A terminal payoff closes the path. The driver looks up the depth on the pending path of the owning tree, including when a batch mixes roots and depths. The model keeps its original handles.

For example, put one quarter of the mass on each of depths one and two and half on four. The first four continuation probabilities are 3/4, 2/3, 1, and 0. With unit discounts, zero rewards and successive estimates 4, 8, 12 and 16, the completed path gives 11. A cut at depth two gives 7 because the remaining mass then uses the second estimate. The [prefix tests](../../src/rl/planning/_lambda/_tests/plan.rs) also compare a discounted chain with `plan.edges`.

This identity concerns one path. During search the root combines visits to different prefixes, and changing the weights can change the next path. Recheck policy quality on independent starts. Use the original model without a second trace decay. The transformed edges are visible to later tree readers. With a raw recurrent model, even zero remaining mass does not end a simulation. Set `with_decision_horizon` explicitly to stop at a live decision after resolving its preceding chance chain. For example, at depth one, one action followed by two chance outcomes reaches the first bootstrap in three transitions. A separate `with_horizon` of two would stop after the first outcome. Each cap starts at the original root and advancing a retained tree consumes the corresponding steps.

Equal path returns alone cannot justify shortening a search. Visiting fewer nodes can change value normalization, the score of the prior, and the chosen action. Keep the visit budget and depth limits independent. The [same-tree study](../performance/returns/search-plan/cross/README.md) separates the effect on backups from allocation and the [final decision](../performance/returns/search-plan/readout/README.md).

### Expand Every Action and Chance Outcome

For a finite model, call [`model.lookahead_with_plan(gamma, steps, rule, leaf, &plan)`](../../src/rl/mdp/_lookahead/_plan.rs). This uses the same conditional weight at each decision. It computes exact expected returns for the supplied model, up to rounding, with one continuation per state and depth. `steps` caps the number of decisions. A short horizon moves remaining mass to the estimate at the cut. `leaf` supplies values for every potential stop. Pass `None` for zero. The first action scores are available from `policy.source.at(state)?`.

For a fixed policy, this agrees with mixing its finite-horizon returns. With action selection, optimizing each horizon separately can overestimate the value of a mixture. In a [two-action example](../../src/rl/mdp/_lookahead/_tests/_plan.rs), an agent can take 3 now or wait for 4. Waiting only pays with conditional probability two thirds. The agent takes 3. With a one-quarter chance of stopping before this decision, the root value is 2.25. Choosing separately for each stopping time would give 2.75.

### Plan with Sampled Actions

Pass the same plan to [`ProposedPlanner::with_return_plan`](../../src/rl/planning/proposals/_fixed.rs) for a fixed menu or [`SampledPolicy::with_return_plan`](../../src/rl/planning/proposals/_policy/_builders.rs) for progressive widening. These paths count one decision per transition. Both multiply the conditional continuation by the planner's scalar lambda. Leave that value at one to use the fitted plan alone. A final live estimate still matters when no mass remains for later actions. Fixed menus stop drawing new actions at the earlier of the explicit horizon and the last positive term. The [tests](../../src/rl/planning/proposals/_fixed/_tests/plan.rs) check both menu types.

In a [three-task comparison](../performance/returns/search-plan/README.md) the fitted plan reduced some prediction errors and prevented some losses from more search. It also missed gains. Measure the return of the chosen actions and the cost of fitting before changing the default.

## Reanalyze a Stream with a Frozen Teacher

### Action Targets

Use [`ReturnPlan::reanalyze_forecasts`](../../src/rl/returns/_adaptive/_teacher.rs) for calibration and `ReturnPlan::reanalyze` for training labels. Both accept the same [`ActionEvaluator`](../../src/rl.rs) as fixed-lambda reanalysis. The evaluator can be a table, a batch function, a live search with frozen parameters, or a [saved search](../../src/rl/control/_frozen/_actions.rs). Keep the value for a given state and seed consistent whether the query includes an action or only asks for a bootstrap.

```rust
let cold = fit.freeze();
let forecasts = cold.reanalyze_forecasts(
    &calibration, &mut teacher, gamma, seed, batch_limit, |info| Some(info.probability),
)?;
for (sample, reference) in forecasts.into_iter().zip(independent_action_values) {
    fit.observe(sample, reference)?;
}
let plan = fit.freeze();
let labels = plan.reanalyze(
    &experience, &mut teacher, gamma, test_seed, batch_limit, |info| Some(info.probability),
)?;
```

Use `|_| None` in both calls for Tree Backup. Retrace uses the actual collection probability of the **next** recorded action. Keep the source of observations and simulated continuations consistent across the two sets. Every recorded action receives one label, including the first action after a cut. A live cut uses the last observation before reset. A terminal or a zero combined task and learner discount needs no query. The one-step plan ignores subsequent actions when labeling. Calibration still requests them whenever its limit exceeds one.

Each live edge at index `i` supplies one query with wrapping seed `seed + i`, independent of skipped rows, candidate count, or batch size. A limit of `Some(k)` keeps at most `k` roots live at once. For `T` transitions and maximum depth `H`, reanalysis retains `O(T)` teacher data and uses the same shared blocks as ordinary targets. Saving every forecast additionally stores `O(T log(H + 1))` values. Keep each contiguous trajectory in one call to preserve all available horizons. Split independent episodes to bound memory.

At a continuing decision the [trace](../../src/rl/returns/_off_policy.rs) supplies the target value `V`, recorded action value `Q`, and full trace coefficient `c`. Stopping here gives `r + d V`. Joining the following block adds `d c (G - Q)`. The implementation defers subtracting `Q` until that join. This avoids a subtraction and later cancellation through differently rounded discount products. The [numerical regression](../../src/rl/returns/_adaptive/_tests/_teacher.rs) uses two rewards of one, discount 0.9, and a later Q of `1e250`. The two-step target must stay 1.9. For an internal candidate the bootstrap diagnostic uses the product of the corrected discounts `d c`. At a live slice boundary only `d` applies to the final value.

### State Targets and Advantages

Use [`ReturnPlan::reanalyze_vtrace_forecasts`](../../src/rl/returns/_vtrace/_adaptive.rs) with independent **state** references. Use a separate fit for action references. V-trace weights the **current** recorded action by `rho = min(1, target / behavior)`, even at a terminal. Each reference should include the same policy charges as the teacher and average over the initial action under the target policy.

```rust
let samples = fit.freeze().reanalyze_vtrace_forecasts(
    &calibration, &mut actor, gamma, seed, batch_limit, |info| info.probability,
)?;
for (sample, reference) in samples.into_iter().zip(independent_state_values) {
    fit.observe(sample, reference)?;
}
let plan = fit.freeze();
let labels = plan.reanalyze_vtrace(
    &experience, &mut actor, gamma, test_seed, batch_limit, |info| info.probability,
)?;
```

The [fixed and fitted passes](../../src/rl/returns/_vtrace.rs) share the current policy estimates and any decision costs. Both query each recorded decision once with wrapping seed `seed + i`. A live time limit or end of slice needs one extra state value at `seed + rows.len() + i`. A true terminal, zero effective discount or zero ratio skips this extra prediction. An option counts as one decision. Use its stored discount and the same per-primitive gamma as the executor. The first decision after a reset starts a new path.

For existing predictions, `plan.vtrace(&rows, gamma, estimate, bootstrap)?` accepts the callbacks of the fixed-decay `vtrace`. For fitted GAE, return `VTrace::on_policy(row.info.value)` from `estimate`. Read `label.advantage` directly. With a baseline and live bootstrap of `2^60`, reward 2, unit discount, and ratio 0.5, the advantage is 1 even though the absolute target rounds to the baseline.

For each horizon, the centered recursion is `A = rho (r - cost + d V_next - V) + rho d A_next`. At a cut the final residual is zero. The [shared horizon blocks](../../src/rl/returns/_adaptive.rs) carry the absolute target as well. This lets a unit ratio remove an interior baseline before rounded products of discounts could introduce a spurious term.

For each player, the block compares the sum of the magnitudes of the discounted TD errors with the corresponding sum for absolute rewards and the final leaf. It uses the smaller scale before shifting by the initial baseline. This choice estimates sensitivity to rounding. The [extreme-value tests](../../src/rl/returns/_adaptive/_tests/_extreme.rs) include an initial baseline of zero with a large reward that cancels a later payoff. Four rewards of 2, a constant baseline and bootstrap of `2^60`, unit discounts, and ratios of 0.73 give a positive advantage of 3.87179882. Computing the advantage through a rounded product of ratios on the absolute path can reverse its sign. The plan averages advantages and targets separately. Calibration stores the absolute state targets. Training skips inactive depths and uses the fixed pass directly for a single step or a mixture whose shortest depth covers the stream.

The [state trace tests](../../src/rl/returns/_adaptive/_tests/_vtrace.rs) compare every candidate with separate full traces, including an externally truncated option and a case where one player's inactive one-step advantage overflows. The [regularization tests](../../src/rl/returns/_vtrace/_regularized.rs) compare an actor and an action evaluator under the same policy charge.

## Label Sampled Replay Starts

Use the calibration limit as the learning length for [`update_sequences`](../../src/rl/training/_sequences.rs). The single depth `plan.n_step()` can be shorter than the deepest horizon in the mixture. Pass the borrowed windows to [`plan.reanalyze_starts`](../../src/rl/returns/_reanalyze/_windows.rs). The uniform trainer supplies `windows` directly. For priority replay collect the window references from the draws.

```rust
let windows = draws.iter().map(|sample| sample.row).collect::<Vec<_>>();
let labels = plan.reanalyze_starts(
    &windows, &mut teacher, gamma, seed, batch_limit, |info| Some(info.probability),
)?;
```

Pair each label with `windows[i].first_step()` in draw order. Repeated draws keep their own importance weights. Overlapping windows share teacher queries at each live replay index. Each draw restarts the fitted mixture at depth one and stops at its own cut or the deepest active horizon. A shorter window assigns the remaining mass to its final return. History and later rows require no teacher calls.

A constant decay can change the target. With half the mass on one step and half on two, the conditional continuation probabilities are 0.5 and 0. On a three-step path with rewards `[0, 0, 4]`, unit discount, matched policies and zero predictions, the mixture gives zero. Using 0.5 at both decisions gives one.

The [implementation](../../src/rl/returns/_reanalyze/_windows.rs) checks each active return for overflow before mixing. For an effective window of length `L`, the shorter candidate prefixes are powers of two whose lengths sum to less than `2L`. A single backup of the full window serves every candidate that reaches the cut. Storage for the mixture grows with the number of candidate depths.

## Held-Out Checks

The [paired covariance study](../performance/returns/covariance.md) compares a full fit with a fit that ignores correlations while keeping the same marginal errors. The full fit lowered mean test error in 69 of 72 conditions but beat a fixed one-step prediction in only 28. Compare the frozen mixture with the incumbent on fresh paths and count the extra transitions and leaf queries.

The [environment test](../../tests/adaptive_returns.rs) uses uniform random actions and a finite 32-decision objective with discount 0.97. Seeds 0, 1, and 2 drive separate streams of 2,048 pilot, calibration, and test starts. Two rollouts share only their initial state. A cold critic predicts zero. The mean critic uses the pilot mean remaining return at each depth. The adverse model uses that critic and reverses the sign of simulated rewards after the first observed step. The table shows test mean squared error against an independent rollout, including reference noise.

| Task | Critic or Model | Best Single Depth in Calibration | One Step | Full Path | Mixture |
|---|---|---:|---:|---:|---:|
| CartPole | Cold | 16 | 209.75 | 29.77 | 22.40 |
| CartPole | Mean | 1 | 15.37 | 29.77 | 15.35 |
| CartPole | Reversed | 1 | 15.37 | 814.14 | 15.37 |
| Pendulum | Cold | 32 | 15890.24 | 86.25 | 85.60 |
| Pendulum | Mean | 32 | 1292.63 | 86.25 | 82.34 |
| Pendulum | Reversed | 1 | 1292.63 | 63512.95 | 1292.63 |
| Slippery cliff | Cold | 16 | 93196.22 | 60291.38 | 51351.70 |
| Slippery cliff | Mean | 1 | 33043.89 | 60291.38 | 33043.89 |
| Slippery cliff | Reversed | 1 | 33043.89 | 305169.30 | 33043.89 |
| Continuous mountain car | Cold | 32 | 0.4484427 | 0.0251218 | 0.0248950 |
| Continuous mountain car | Mean | 1 | 0.0132232 | 0.0251218 | 0.0132232 |
| Continuous mountain car | Reversed | 1 | 0.0132232 | 1.7596776 | 0.0132236 |
| FrozenLake | Cold | 1 | 0.0078787 | 0.0150043 | 0.0078787 |
| FrozenLake | Mean | 1 | 0.0077589 | 0.0150043 | 0.0077778 |
| FrozenLake | Reversed | 1 | 0.0077589 | 0.0150043 | 0.0077757 |

The mixture lost slightly to one step on the last two sparse-reward cases. The paired excesses were 0.0000189 and 0.0000168 with standard errors 0.0000104 and 0.0000108. The adverse continuous mountain car case had a paired excess of 0.0000004 and standard error 0.0000337. The test flags a regression above four paired standard errors against either endpoint. This screen does not certify future performance. Policy learning and final task return require separate experiments.

```sh
cargo test -p arbolearn --no-default-features --features rl --test adaptive_returns -- --nocapture
```

## Compare Labels and Control on New Episodes

The [reanalysis test](../../tests/adaptive_reanalysis.rs) evaluates every chronological start. It also samples replay windows from the same episodes and compares each label with the corresponding start in the full pass. Each of eight independent runs uses 128 calibration episodes and 128 fresh episodes with uniform behavior, learner discount 0.9, and a time limit of 13 decisions. The candidates are 1, 2, 4, 8, and 13. All methods use the same data and Retrace correction within a run. The single-depth column uses the depth with the smallest calibration error. Fixed lambda 1 follows the available path until a cut, subject to the same action correction.

The first four conditions use a uniform target policy with a zero table. The inventory task charges an extra period of discount on restocks. In the hybrid condition each episode takes one observed step and then uses an [empirical simulator](../../src/rl/mdp/_empirical.rs) fitted from four independent observations per state and action. The final condition freezes a 16-visit MCTS policy and its branch estimates at each inventory state, then reanalyzes episodes from the true environment. A separate check runs live MCTS with the same seeds under three batch sizes.

For the reference, evaluate the teacher policy in the true task for 512 decisions, then take the expected return through the first recorded action. These independent expectations are available because the test knows each finite transition law. For the fresh episodes, average squared error over rows within each run. The table shows the mean across runs.

| Task and Source | Lambda 0 | Lambda 0.5 | Lambda 0.9 | Lambda 1 | Single Depth | Mixture |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 0.001249 | 0.001333 | 0.002640 | 0.004208 | 0.001400 | 0.001271 |
| Slippery cliff | 12762.56 | 10928.32 | 8347.28 | 8496.14 | 8603.40 | 8207.35 |
| Inventory | 29.568 | 23.133 | 13.242 | 10.963 | 10.963 | 10.963 |
| Hybrid inventory | 27.641 | 21.326 | 11.907 | 10.073 | 10.073 | 10.069 |
| Inventory with frozen MCTS | 50.603 | 45.065 | 38.713 | 36.848 | 36.848 | 36.848 |

Each method then fits a new [table](../../src/rl/control/_table/_learner.rs) by averaging the fresh labels for each state and action. Unseen entries stay at zero. The second table reports the greedy student's expected discounted return from reset over 512 decisions in the true task. Ties split equally.

| Task and Source | Lambda 0 | Lambda 0.5 | Lambda 0.9 | Lambda 1 | Single Depth | Mixture |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 0.004991 | 0.008580 | 0.007507 | 0.007507 | 0.005256 | 0.006448 |
| Slippery cliff | -14.291 | -13.238 | -14.839 | -15.659 | -15.195 | -15.659 |
| Inventory | 10.195 | 10.194 | 10.120 | 10.029 | 10.029 | 10.029 |
| Hybrid inventory | 9.293 | 9.868 | 9.747 | 9.585 | 9.585 | 9.585 |
| Inventory with frozen MCTS | 10.294 | 10.245 | 10.196 | 10.201 | 10.201 | 10.201 |

On the cliff the mixture reduced error by 139.93 against λ = 0.9, with paired standard error 26.38. Its policy lost to λ = 0.5 on six of eight runs, with a mean deficit of 2.42 and paired standard error 1.35. On FrozenLake its error exceeded one step by 0.000021 with paired standard error 0.000043. The inventory and frozen MCTS fits put all mass on depth 13. The hybrid fits mixed depths on four runs without changing the greedy return relative to depth 13. These small panels illustrate why action ranking and policy value need separate validation. The test prints paired standard errors across independent runs for every comparator.

In table order the base seeds are 71000, 72000, 73000, 74000, and 76000. For run `i` starting at zero, use `base + 3*i` for the optional simulator fit and the next two seeds for calibration and fresh episodes. The frozen search uses seeds 75002 plus the state index. The following command runs the complete panel. With only the `rl` feature the four table conditions still run.

```sh
cargo test -p arbolearn --test adaptive_reanalysis -- --nocapture
```

## Does Selecting a Better Action Transfer to a New Policy?

The [control experiment](../../tests/adaptive_reanalysis/control.rs) separates choosing an action, measuring its advantage, and evaluating a *newly trained* student. It repeats each condition 32 times. Two independent blocks of 128 episodes calibrate the horizons. All students use the same third block of 128 episodes. Each block uses the preceding 13-decision limit, uniform behavior, Retrace, and discount 0.9. For hybrid inventory all blocks share one simulator per run. The additional contracts family draws eight new payment probabilities independently and uniformly in each run. The first action earns zero and irrevocably selects a contract. Each subsequent step pays one with its contract probability.

The [reference sampler](../../tests/adaptive_reanalysis/rollouts.rs) forces each legal first action in the true environment, then follows the frozen teacher. This requires access to arbitrary states. It averages four rollouts per action, pairing random draws across actions within a state. An independent survival coin with probability 0.9 supplies the learner discount in expectation for up to 512 steps. The task discounts still apply. Both blocks reuse these noisy references. All choices precede exact evaluation of the student in the true 512-decision task.

### Separate Nomination and Scoring

The [five calibration losses](../../tests/adaptive_reanalysis/calibration.rs) use the existing mixture solver. The first three score a residual against the teacher reference per row, per state-action mean, or per mean after subtracting the mean residual at that state. Means retain their occurrence weights. The last two use the change in greedy action probabilities from depth 1 to 13 in one block, splitting ties among observed actions. Project each horizon's residuals onto that change. Score the projection on the nominating block or on the other block, with the same state weight in both cases. Swap the blocks and repeat. Skip an unchanged policy or a comparison missing any required action in the other block. With no usable comparisons the plan keeps one step.

Replacing row losses with action-mean losses changed the student's return by more than `1e-12` in only 5 of 192 runs. Centering those means improved 29 returns and hurt 32 using the same tolerance. The two lead columns below average the estimated depth-13 advantage of the nominated change, once per usable comparison. Shared support depends on both blocks. The comparisons reuse states and episodes. Standard errors for policy differences use **independent runs**, including ties.

| Task | Usable / Proposed | Same Block Lead | Held-Out Lead | Negative Held-Out Leads | Cross Minus Same Student Return ± SE |
|---|---:|---:|---:|---:|---:|
| FrozenLake | 175 / 201 | 0.0867 | −0.0020 | 46 | −0.00089 ± 0.00070 |
| Slippery cliff | 620 / 808 | 10.803 | 0.032 | 246 | −0.289 ± 0.232 |
| Inventory | 118 / 124 | 0.758 | −0.055 | 55 | −0.101 ± 0.058 |
| Hybrid inventory | 87 / 90 | 0.785 | 0.461 | 23 | +0.016 ± 0.012 |
| Contracts | 64 / 64 | 2.642 | 2.595 | 0 | 0 |
| Inventory with frozen MCTS | 68 / 71 | 0.428 | 0.134 | 29 | +0.001 ± 0.036 |

Cross-scoring exposes inflated leads. It gives no consistent improvement in the policy fitted on fresh data. The teacher, the actions nominated on noisy blocks and the final student's greedy choices can all differ. On the cliff at seed 8320250 the cross-scored student loses 17.779 against one step. State 25 contributes −13.622 in the [occupancy decomposition](../../src/rl/mdp/_policy/_comparison.rs). A state can become important after the policy changes.

### Verify the Whole Policy on Fresh Starts

Freeze a list in this order before revealing any validation scores. Use the one-step student as fallback, then the centered and cross-scored students. Remove exact duplicate policies. Compare the remaining policies on up to 128 new paired scenarios from reset in the real task. Each score covers 64 decisions. For an interval [L, U] containing zero and all possible remaining discounted returns, the unseen suffix can erase at most `0.9^64 (U − L)` of an expected gain. The interval is [0, 1] on the lake, [−1001, 0] on the cliff, [−50, 76] on inventory and [0, 11] on contracts.

The empirical selector takes the best sample mean if its gain exceeds this margin. The [paired gate](../../crates/validation/src/race.rs) requires evidence for the same margin with risk 0.05 per list under its [sampling assumptions](../../crates/validation/src/lib.rs). The risk does not cover an entire series of decisions. These comparisons concern return from reset. They make no promise about individual actions at other states.

All gains below are exact student returns relative to one step, averaged over the 32 runs. A useful proposal means at least one challenger would have improved the exact return, checked after selection. The last two columns count changes of policy.

| Task | Centered Gain | Cross Gain | Empirical Gain ± SE | Useful / Tested | Empirical | Paired Gate |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | +0.00123 | +0.00076 | +0.00138 ± 0.00059 | 12 / 13 | 8 | 0 |
| Slippery cliff | −0.564 | −0.557 | +1.338 ± 0.365 | 18 / 31 | 12 | 0 |
| Inventory | −0.242 | −0.281 | +0.068 ± 0.026 | 7 / 25 | 6 | 0 |
| Hybrid inventory | +1.720 | +1.675 | +1.812 ± 0.377 | 19 / 26 | 17 | 0 |
| Contracts | +3.625 | +3.625 | +3.625 ± 0.145 | 32 / 32 | 32 | 32 |
| Inventory with frozen MCTS | −0.074 | −0.009 | +0.113 ± 0.041 | 7 / 17 | 7 | 0 |

The empirical selector made one harmful change, losing 0.000366 on the lake at seed 8310100. On the cliff the selected sample gain exceeded the true **64-step** gain by 0.122 on average. Independent validation can still overstate a winner's performance. The gate promoted all 32 contract proposals and none on the other tasks, missing 63 useful opportunities there. It never reduced return in this panel. A zero gain on every run can mean the budget could not distinguish policies.

### Audit the Extra Interactions

Each entry counts average real steps per run. Calibration includes fitting the simulator where used. Hybrid inventory also uses 4,608 simulated steps across the three blocks. Each inventory MCTS policy uses one shared frozen teacher with 16 visits per state, built once for the panel. The experiment records the whole validation stream for the empirical selector. The gate column counts the prefix steps the gate alone would consume, already included in the full screen.

As a **post-hoc cost check**, spend the sum of the first four columns on new uniform behavior in the true task. Truncate the last episode at that exact budget. Train fixed λ students on these same new data with the same teacher and no selection. Neither student can influence the screen. The last columns compare the empirical selector against these students. This matches real transition counts for the full screen. Arbitrary-state access, simulated transitions, reset costs and computation may differ.

| Task | Training | Calibration | References | Full Screen | Gate Alone | Gain vs Budget λ = 0 | Gain vs Budget λ = 0.5 ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|
| FrozenLake | 889 | 1,751 | 616 | 816 | 763 | +0.00126 | −0.01322 ± 0.00172 |
| Slippery cliff | 1,664 | 3,328 | 5,844 | 19,172 | 17,941 | −1.960 | −2.027 ± 0.426 |
| Inventory | 1,664 | 3,328 | 591 | 13,824 | 12,938 | +0.080 | +0.093 ± 0.030 |
| Hybrid inventory | 128 | 316 | 606 | 13,568 | 13,090 | −0.116 | −0.120 ± 0.075 |
| Contracts | 1,664 | 3,328 | 583 | 16,384 | 2,756 | +3.625 | −0.006 ± 0.012 |
| Inventory with frozen MCTS | 1,664 | 3,328 | 590 | 8,960 | 8,440 | +0.151 | +0.00042 ± 0.06705 |

On the lake and cliff, spending the interaction budget on fixed λ = 0.5 gives higher returns. Real inventory favors the empirical screen. The six conditions include three variants of one inventory task and one frozen search. These results give insufficient grounds to change the default strategy.

Use base seeds 8310000 through 8360000 in table order, spaced by 10000. For run `i` starting at zero, use `base + 10*i` and offsets 0 through 7 for the simulator, reference rollouts, two calibration blocks, student data, policy validation, contract generation, and cost audit. The search seeds are 8360500 plus the state index.

```sh
cargo test -p arbolearn --test adaptive_reanalysis paired_horizon_control -- --ignored --nocapture
```

## Check a Small Calibration Before Deployment

Even independent labels can be noisy enough to fit an accidental cancellation. The [small-sample test](../../tests/adaptive_returns.rs) uses independent rewards of -1 or +1 with equal probabilities, a zero critic, and the same discount and horizon. One step has true mean squared error 1. For any frozen plan the coefficient of reward `t` is `gamma^(t-1)` times the mass reaching that depth. The sum of squared coefficients gives the exact test error. This removes noise from the final measurement.

| Calibration Starts | Exact Labels | Independent Rollout Labels | Rollout Labels with Confirmation |
|---:|---:|---:|---:|
| 1 | 4.369 | 5.036 | 1.000 |
| 8 | 1.272 | 2.475 | 1.000 |
| 64 | 1.017 | 1.317 | 1.000 |
| 2,048 | 1.001 | 1.008 | 1.000 |

Each row averages 64 fits starting at seed 30,000. The final column uses **additional** independent pairs, as many as the calibration count. On each fresh start, compare the negative squared errors of one step and the frozen mixture against the same independent reference. Feed those score pairs to [`PairedGate::race_on`](../../crates/validation/src/race.rs) with one step first. Keep that fallback unless the candidate wins. With a zero critic and rewards bounded by one, both forecasts and labels lie in [-32, 32], so valid scores lie in [-4096, 0]. Propagate any leaf bounds when adapting this test. Each separate comparison uses risk 0.05. A series of deployment decisions needs a risk allocation across comparisons. The core fit leaves validation optional.

## Match the Dynamics and the Reference

The second stress test learns a single-state [empirical model](../../src/rl/mdp/_empirical.rs) from 64 transitions at seed 40,000. A reward of +1 has probability 0.75 and a reward of -1 has probability 0.25. The fitted mean happens to equal the true mean 0.5. The model replaces later random outcomes with that mean. Each forecast takes one real step and simulates the remaining 31. Calibration uses 2,048 fresh starts. [Exact policy evaluation](../../src/rl/mdp/_policy.rs) supplies the reference, and the test enumerates both possible first rewards.

| Deployment Condition | Test Mean Squared Error |
|---|---:|
| Original task | 0.7500 |
| Cut after three decisions with zero leaf | 80.3656 |
| Same cut with the expected remaining return | 0.7500 |
| Equal reward probabilities with the old plan | 98.5790 |
| Equal probabilities with fresh calibration against the old model | 98.5790 |
| Equal probabilities with fresh calibration against the current task | 1.0001 |

The original task also shows the cost of confirmation. With the bounds above, 64 pairs failed to confirm the useful mixture and 2,048 pairs accepted it. Keep the true final observation at a time limit and calibrate on the same split of observed and simulated steps used for training. A model can reproduce a mean while removing reward noise. Its covariance and best horizon can differ from those of real experience. After a change, even fresh independent draws from an outdated model can reward the same bias.

## Reuse Work for Consecutive Starts

[`ReturnPlan::targets`](../../src/rl/returns/_adaptive/_targets.rs) stores contiguous search paths in a queue for each power of two. At width `h`, the oldest of `h` blocks starts exactly `h` decisions later. Joining these two blocks gives the next width. For an irregular final limit, combine its set bits from smallest to largest. Earlier bits skip fewer than `h` decisions, so the needed suffix is still in that queue. A cut clears every queue. For maximum active depth `H` and stream length `T`, the queues retain `O(min(H, T))` blocks plus `O(log(H + 1))` queue headers. A level wide enough to span the input only keeps suffixes needed by the last irregular depth. For example, on a 64-bit host with 4,096 continuous rows and a mixed plan reaching `usize::MAX`, the logical maximum drops from 217,087 to 8,190 blocks. Allocator capacity can exceed this count. Each label still takes `O(log(H + 1))` work on the ordinary path. A plan using only a single step or the entire stream delegates to `lambda_returns`.

The release test on a single AArch64 core compares separate Rust forecasts for each suffix with the shared Rust pass. Both include output allocation and use the same uniform weights and cheap value callback. The entries give median nanoseconds per label over 11 runs with continuous paths. Neural inference and training are outside the measurement.

| Decisions | 257 Rows, Separate | 257 Rows, Shared | 4,099 Rows, Separate | 4,099 Rows, Shared |
|---:|---:|---:|---:|---:|
| 1 | 47.5 | 10.1 | 48.0 | 9.9 |
| 4 | 99.1 | 66.8 | 99.2 | 66.2 |
| 17 | 276.7 | 113.3 | 289.4 | 115.0 |
| 64 | 761.1 | 137.0 | 852.5 | 139.1 |
| 127 | 1214.6 | 181.6 | 1573.9 | 184.3 |

Grouping products changes floating-point rounding. The [prefix](../../src/utility/_continuation.rs) retains a correction for accumulated rewards. If a block overflows, the pass recomputes only that segment in scaled units and reuses the saved leaf. In the worst case repeated overflows can require linear work in the horizon per label. A [scaled discount](equivalence.md#change-the-baseline) keeps a positive trace live even when the product rounds to zero. In the overflow pass, check each factor before deciding where to cut. Individual scaled rewards can still underflow. A forecast needs finite values at **every** candidate depth for calibration. The batch pass needs only the active depths. For example, the rewards `[MAX, MAX, -MAX, 0]` have a finite four-step target at unit discount and zero leaf. A forecast including a two-step estimate still returns `NonFinite`.

```sh
cargo test -p arbolearn --release --lib --no-default-features --features rl cost_of_adaptive_targets -- --ignored --nocapture
```
