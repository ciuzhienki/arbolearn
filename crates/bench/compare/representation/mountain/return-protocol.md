# From Position Forecasts to MountainCar Return

This follow-up fixes the comparison before running the return experiment. Reuse all eight frozen training blocks from [motion prediction](README.md). Keep its random training trajectories, fitted coefficients, and lag reset. Exclude its evaluation trajectories. Do not change the environment or fit to any returns.

## Decisions

At a real decision consider three sequences in order, coast, left, right. Repeat one primitive for D physical steps unless the episode ends. D takes values 1, 2, 4, and 8. Recompute position changes on every real step within a sequence. Only the current position and last observed change are available to the next decision. Initial change is zero. Use the public environment, a primitive limit of 200, and undiscounted option rewards. The episode earns −1 per physical step, including the final step. Count natural termination separately from timeout even at step 200.

- For `mean`, `single`, `no_action`, `lag_impulse`, and `full`, roll the frozen predictor forward D times per action and select the largest absolute predicted displacement. This is a fixed heuristic for building momentum. Prefer the first sequence on exact ties.
- For `still` and `right`, use the same full model and respectively minimize absolute displacement or maximize final position. These controls distinguish a change in the objective from a change in the predictor.
- For `sign`, push in the direction of the last visible displacement. Push right at zero. This direct comparator makes no model calls.

Each predictive arm budgets 3D predictions per decision, at most 600 per episode. Count the whole forecast even when the real episode ends early. Record actual decisions, environment steps, and predictions. Durations change commitment and forecast horizon together. Comparisons hold the maximum number of predictions and real transitions fixed. They do not match elapsed time.

## Selection and Evaluation

For each training block b, start from 31,000,000 + 1,000b. Use 16 independent validation resets from offset 200 and 64 independent test resets from offset 300. Pair all arms and durations on identical starts. Evaluate all four durations on validation before opening test. Select the largest sum of real returns for each arm separately. Prefer the shorter duration on a tie. Preserve all fixed-duration results.

The primary comparison is test return of selected `full` versus selected `lag_impulse`. Also report selected `sign` as a cheap control. Use the eight paired training blocks as replicates, showing individual signs, mean differences, and standard errors. Inspect wins, losses, and the worst paired start. Retain every failure, including cases where a more accurate predictor achieves lower return. Any inference applies to these policies and starts. A direct test of longer commitments at constant forecast depth would require a separate design.
