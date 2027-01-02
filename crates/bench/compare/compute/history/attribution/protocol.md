# Where Did the Linear Planner Lose Return?

This is a post hoc diagnostic of [First](../first/README.md). We know the published outcomes. Keep every original task, history, action mask, anchor, budget, deployment law, and score definition. Read only the archived sufficient statistics and scores. No new samples, training runs, candidate methods, or changes to the decision.

## Five Signed Differences

For each history score the following sequence under both original and changed dynamics. Each step uses the same training coordinates. Each regression uses the [original features and tie rule](../first/protocol.md#six-fixed-methods).

1. **Observed** uses the archived LinearModel policy.
2. **Expected** replaces the reward sums and live successor counts by their exact source expectations under the observed action counts. Keep the unit penalty.
3. **Balanced** assigns weight 256/3 to each action at every training state. Use source expectations and keep the unit penalty.
4. **LeastSquares** removes the unit penalty from Balanced. Require full rank here.
5. **Source** takes the exact source-optimal policy at the test coordinates and keeps it unchanged for both evaluations.
6. **Informed** takes the optimal policy for the actual deployment law.

Consecutive return gains measure realized label noise, missing coverage and design weights, shrinkage under full coverage, remaining approximation at the five anchors, and the cost of transferring the source optimum. The approximation term includes features, projection on the design, and probability clipping. This order assigns interactions to specific terms. A step can hurt. Exact expectations before a greedy decision do not give its average performance over new samples.

Check that the five changes sum to observed regret. Report means, worst changes, changes in each policy's own bottom tenth, and counts entering and leaving high regret. Count high-regret cases that share an original log with at least one rank-deficient design before the unit penalty. Verify the observed rows against the published tables. These are descriptive checks. The hypothetical policies use information unavailable to the learner.

## A Lower Bound Without a Fitted Model

Suppose the deployment law is equally likely to stay the same or change, without notice. For each fixed test coordinate enumerate all 729 tables assigning three actions to six states. Maximize the mean of the two returns with one common table. Average over coordinates. Subtract from the average informed optimum. This bounds mean regret from below for a fixed policy of coordinate, stage, and condition. It also bounds the larger of the two regrets from below. It imposes no positive minimum on changed-law regret alone. A policy with extra information or memory lies outside this calculation.
