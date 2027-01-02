# Checking a Change of Action on Two Independent Streams

## Question

The [fork experiment](../readout/fork/README.md) found losses after changing the last packet size, even when the fitted model predicted a gain. Check whether fresh transitions support that gain and whether requiring agreement improves physical returns. This is a follow-up to both existing panels. Neither original panel is blind to the question. Reserve new streams for the comparisons below.

## Fixed Inputs

Replay both archived policies with [the same cluster anchors](../readout/policies.py). Keep all eight blocks of CartPole and Pendulum, the three observations, both panels, and packet widths two and four. Use the same 4,096 training transitions, centroids, legal actions, and discount 0.97 as in the [packet study](../README.md). No new search or refitting of clusters.

Use the optimal continuation values of the training graph at residual at most 1e-9. Compare actions at the same cluster using the fitted graph's Q values. Write the change from Original to Fixed as `g`. This does not measure the difference between the two search trees' edge estimates.

For each task, panel, and block, collect two new streams of 4,096 transitions each from the same random policy with seed offsets 75 and 76. Reuse both streams across views and packet widths. In each stream estimate the mean reward plus discounted frozen continuation conditional on each cluster and action. Keep the continuation at a time limit. Record the action differences `u` and `v`, or mark a missing action as unavailable. Identical actions always give zero. Check that applying the same calculation to training data recovers the graph estimate.

## Diagnostics

On changed clusters, report coverage and how often both fresh estimates strictly reverse the fitted preference. Among changes covered in both streams, report the means of `(g - u)(g - v)` and `(u - v)^2 / 2`. Conditional on the training data, support, and independent identically distributed streams, the first estimates squared displacement from the expected fresh estimate and the second estimates its variance. Retain negative estimates. Transitions within a stream can be dependent. Coverage is selective and the frozen value function can itself be wrong. These checks cannot identify a causal effect of hidden state.

## Deployment

Evaluate four deterministic policies on 32 paired starts at seed offset 77. Keep Original, take Fixed everywhere, take Fixed only for `g > 0`, or require all three estimates to be available and strictly positive. Each rejected change keeps Original. Do not use evaluation rewards to choose a policy. Keep all episode differences including losses. Summarize returns and paired uncertainty over eight blocks separately by task and panel. The main contrast is confirmation against the training estimate alone. Also compare all three alternatives to Original. Average the three views within each block and report the widths separately. Treat observations and packet widths in the same block as dependent.

Validation consumes 8,192 extra environment transitions per task and block. A selective improvement would need comparison against alternative uses of these data before deployment. No policy becomes a library default from this experiment.
