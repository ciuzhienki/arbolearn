# Minimum of Two Networks

## Question

Can a change to one detached backup improve policy return on unseen states when the learner already has an online and a lagged target network? Freeze this screening experiment before opening development. Keep the default learner and the search algorithm unchanged.

Use the discrete operator from [Algorithm 1, page 17](https://arxiv.org/pdf/2510.02590#page=17) and the [authors' implementation](https://github.com/AhmedMagdyHendawy/MINTO/blob/f67b8120a2b85090706e62b32c2e7018c77f76c7/online_rl_discrete/minto/networks/dqn.py#L190-L216). Transfer only the target rule. Retain the project's Huber regression, Adam, sparse offline data, and small network. This experiment cannot establish a result for Atari, continuous actions, or the complete paper recipe.

For legal actions in index order let O and F be the online and frozen scores immediately before the update. Use the first maximizer for exact ties. The three continuations are

- Q (DQN) takes the largest F.
- D (Double DQN) takes F at the largest O.
- M (minimum) takes the largest of the minima of O and F for each action.

Compute reward plus 0.95 times the continuation in single precision. Supply the detached values to `Dqn::update_returns`. Terminals use only reward. M cannot exceed Q on the same pair of networks. M can exceed D for O = (1, 0.5) and F = (0, 2). It can fall below D for the same O and F = (2, 0). This comparison gives no ordering of trained policies.

## Data and Tuning

Reuse the two [Regions laws](../regions/task.rs) and [sparse sampling](../missing/sampling.rs) with fresh independent draws. For each task and seed take five ordered coordinates, three stages, and two conditions. At each of these 30 starts sample just one fixed action out of three, with at least one donor per stage, condition, and action. Keep every action available to the backup and the greedy policy. Share initialization, layout, masks, and each batch across arms. No feedback from the deployed policy changes the tape.

Run one Burn CPU MLP with 3 inputs, 32 hidden units, 3 actions, and learning rate 0.004 per fit. Record stops T = 336 and 672 along one trajectory. Each update uses 30 fresh transitions, 20 with a successor. Initialize F from O and copy after every H updates. Test H = 1, 7, 14, 28, and 100. The last value matches only the default copy period. Keep the learning rate and discount fixed. At H = 1 O and F coincide at every query. Share this one fit across all three methods after checking the identity on synthetic data. Never duplicate a chosen H = 14 run.

For each fit and stop score the final online model L and the uniform parameter average U of the nine models at T/3 + jT/12 for j = 0 through 8. Sum online weights in chronological order in double precision, divide once, and round to single precision. Never feed readouts back into training. Each readout deploys one model. Also fit the [local interpolation, quadratic regression, and pooled controls](../missing/README.md#controls) on the same tape.

Use 32 development seeds per task. Only the evaluator sees 672 additional independent draws at each of 90 observed state and action pairs per seed. Use the resulting empirical reward and transition table for exact policy evaluation. Average returns over the 30 starts, both stops, and all development seeds with equal weights. For each task choose one fixed period and readout per method for both stops. Break ties within 1e-10 of the maximum by increasing H, then L before U. Select one planner P in the listed order by the same criterion. No evaluation labels enter a fit. Freeze the selections before opening a separate validation panel with two more seeds per task. Validate its structure, arithmetic, and observations with no policy selection. Do not score or query hidden starts. Require a clean validation before opening either test panel.

## Evaluation

Commit disjoint bases for replay, initialization, layout, mask, and, only in development, evaluation in `seeds.sha256`. Add offsets starting at one. Two independent panels A and B have 48 new fits each per task and configuration. Process both without inspecting interim results. Evaluate only the selected periods and H = 14 with both readouts. Report tuned choices Q*, D*, M*, fixed H14 with L and U, the other readout at each selected period, all three planners, and P. If selections coincide, keep their names and reuse the scores.

Use exact laws only after selection. Give each start equal weight and discount by 0.95. Report the following cells separately.

| Cell | Coordinates | Success Probability |
| --- | --- | --- |
| Seen | 30 training starts with new draws | Original p |
| Gap | 96 unseen starts at 16 midpoints in (0.25, 0.75) | Original p |
| Shift | Same 30 training starts | 0.15 + 0.70p |
| Both | Same 96 unseen starts | 0.15 + 0.70p |

In Shift and Both the reward conditional on the binary outcome stays fixed. Reuse each policy without retraining or a new query. Gap tests interpolation. The tasks and the direction of change are known. The shift gives a sensitivity check independently of the change of coordinates.

Record policy return, return at stage zero, one-step regret against optimal continuation, best-action hits within 1e-10 of optimal value, and absolute policy shortfalls of at least 0.025 from optimal return. For neural models also record pairwise agreement with strict oracle rankings and absolute best-to-second gap error. Use the [Lag conventions](../lag/design_lag.py). Report the frequency of choosing unobserved actions on the training coordinates.

## Decisions and Costs

Primary contrasts are M* minus Q* and D* on Gap for each task and stop. Pair within seed and pool both panels. Use approximate two-sided Student intervals on the 96 seed differences, Bonferroni adjusted across eight means at family error 0.05. The panels, repeated starts, and stops within a fit are not extra independent cases. Condition on the development choices. Keep panels separate for sign checks. Report reductions, worst difference, mean of the five smallest differences, and falls of at least 0.025 from each baseline. Count a reduction below -1e-10. A zero count in 96 seeds still permits about 3.1% incidence at a one-sided 95% level for one contrast.

Recommend broader confirmation only if every primary contrast has positive adjusted lower bound, mean at least 0.0005, positive means in both panels, and no severe relative loss. The thresholds express a screening preference in raw return units. No default decision follows. If just one comparison works, assess a narrower use only with the corresponding risks, fixed H14 controls, and actual extra calls. Other cells and contrasts against P are descriptive. Never weaken the gates after data collection.

Count all training, selection, averaging, and inference work. Q uses one frozen successor projection per step. D and M also use one online projection, except for their shared H1 identity. Each fit uses one current-state update per step. Compare D with M at matched projection counts for equal H. Q is a cheaper reference. Report the common tape and table work separately. Rotate fit order by offset. Record host clocks for training including label construction, export and averaging, policy inference, and the per-panel wall and child CPU totals. The longer stop includes earlier training. Shared-host clocks describe this run and cannot establish a speedup.

Validate each panel's seed binding, tape, plans, forecast dimensions, update counts, and rows. Save weights and target arithmetic for an offset-one audit per task and panel. Independently reconstruct those forecasts and averages, and check policy return by both forward and backward evaluation. Retain exact artifact hashes separately from timing-independent hashes. Ordinary tests need no raw observations.
