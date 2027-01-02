# One Optional Redraw at an Interior Decision

## Decision and Prediction

Can we improve a backup without specifying a temperature, losing the initial prediction, or changing any search controls? At an internal decision use the mover's coordinate. Let X be the value vector on an edge drawn in proportion to local completed visits. Let m be its vector mean. The mover gets one offer. Accept it if its value is at least m for that player. Otherwise take an independent draw and keep it. Compute the expectation directly from the edges. No random draw is needed.

For a scalar x and corresponding mean u, the expected payoff is

~~~text
E[max(x, u)] = u + E[|x - u|]/2.
~~~

The second draw has conditional mean u after rejection. Hence this rule maximizes expected payoff among single redraw policies on these observed values. Every player receives the value of the same chosen edge. The mover's gain lies between zero and the difference between the maximum and u. The policy preserves a positive affine change of each player's units in exact arithmetic. A split into identical edges with unchanged total visit count leaves it unchanged. It still depends on how the search produced the counts and scores.

[Expected maximum Q learning](https://proceedings.mlr.press/v139/ghasemipour21a.html) motivates comparing a small sample of actions. With both offers visible, one could take their maximum. Here the second offer arrives only after discarding the first. This distinction gives a linear scan over already computed utilities. We test this backup inside a tree. No result about learning on a fixed dataset transfers automatically.

## Comparisons and Failure Cases

Keep the initial value v as one vote. If N visits followed edges, use (v + N y) / (1 + N). T uses the ordinary visit mean as y. W uses the redraw expectation. M uses the maximum for the acting player, weighting exact ties in proportion to their visits. M is a diagnostic. Preserve all original root rules, chance probabilities, proof checks, and evaluation budgets. Only a changed interior estimate can affect a later allocation. These search procedures can therefore visit different states.

An improvement in a stored score can worsen the root decision. Two equal visits with scores −1 and 1 give T a continuation of zero, W one half, and M one. Against two visits each worth one quarter, both alternatives can switch the choice. If the first pair reflects pure error around zero, the switch costs one quarter under the true law. If the scores are exact and the next player is the same, it gains three quarters. We test simple regret under optimal continuation.

The [private build](build.py) starts from the current constant-preserving mean. It recovers the edge sum by subtracting the prediction from the existing sum, then multiplies by the reciprocal count. The comparison can be sensitive to rounding near the mean. Full acceptance or rejection retains the original sum. Only the bounded returns and small counts in this panel are in scope.

## Frozen Experimental Plan

Use the [same tasks, controls, and scoring](../divisor/protocol.md#independent-tasks-and-controls) with new [seed commitments](../../../../measurements/samples.md) (`commitments.json`). Select on 32 units per task. Test on 128 more per task. Use two priors, one or four continuations, 64 or 256 visits, and all 13 policies per unit. Check that the four earlier panels in the [reader](assess.py) share no instance seeds or Dots and Boxes masks with this panel. Check all three tasks for duplicate physical starts within this study. Different Othello or scheduling seeds across studies may reach the same position. These commitments are local. They have no independent timestamp.

Use W16 versus T16 as the primary contrast. Lock the better cap of four and 16 for each of T, W, and M on selection. Include the best of eight fixed search configurations per task, plus play without search. Use each task's T16 selection regret H as scale. Average gains within a physical instance, then across instances within task, then equally across the three tasks. Report the raw changes as well. Use the [paired correction and joint screening criteria](../divisor/protocol.md#screening-criteria) unchanged. The four intervals condition on the selected scales. They cover the W16 estimates for the three tasks and their average. Report M and alternative scales descriptively.

Retain early proofs under the [proof checks](../rejects/protocol.md). Record every unused visit and verify optimality of the returned action with a separate solver. Report time, model rows, simulated moves, coverage, optimal hits, worst reversals, and severe losses and gains. Charge every decision and include all outliers. Run four workers on AArch64. Use the exact decision digests for replay. Times can vary.

The screen can justify further measurement only. If W misses both routes, stop. Otherwise require the same route to pass on 192 new validation units per task before proposing a confirmation test. Keep two further independent commitments sealed.
