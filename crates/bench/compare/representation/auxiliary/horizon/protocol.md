# Do Unequal Path Lengths Explain Budget Losses?

Freeze this design before generating the next panel. Use the [same teacher and environments](../protocol.md). Keep the simulator, default selection rule, visit allocation method, root noise setting, action order, maximum of 16 transitions, and discount of 0.97. Each search gets a fresh tree and a budget of 8, 32, or 128 visits. Compare all budgets on both tasks. Never change the environment reward.

## Interventions

Let D(h) be the discounted sum of h unit rewards. Estimate m, the mean immediate reward of a separate uniform trajectory of 1,024 transitions with resets. Charge all of these transitions for every policy that needs m. Define B(h) = m D(h) for h remaining simulated transitions.

* **Base** uses the original rewards and zero leaf values.
* **Plus** adds one to each simulated reward, even on a terminal move. Leaves stay at zero. This is a sensitivity check. It can change the true objective for early terminations.
* **Fill** uses original rewards and B(h) on live leaves. A terminal has zero continuation. This assumes the mean reward continues to the horizon without early termination. It can be optimistic about survival.
* **Centered** applies the [potential transformation](../../../../../../src/rl/planning/_potential.rs) to Fill with potential B(h). Subtract the parent potential and add the discounted child potential to each reward. Subtract the state potential from each prediction. Each complete or partial path changes by the same constant at a common root. Selection rules, rounding, and ties can still affect fresh trees.

Deploy each search recommendation. Also deploy the first maximum of empirical root Q for Base and Fill. Use the same search for the two readouts at a common state and seed. Closed-loop runs search again from their own observations. No retraining, parameter selection, clipping, or length division.

## Diagnostics

Use eight blocks per task. The seed is s = 38,000,000 + 10,000t + 100b for task index t and block b starting at zero. Estimate m with s. Collect 512 new uniform transitions from s + 1. Draw the same root seeds from s + 2 in order for each search. Keep the real reset and time limits. Restrict the following analysis to the current states of these 512 transitions.

1. Save the recommendation, completed visits, and Q of every action. Back up the same Base tree with zero, unit, original, and shifted rewards. Let L = Q(1) − Q(0). Verify Q(r + 1) = Q(r) + L. Replay Fill on these same visits through the centered reward formula and restore B(16) at the root. These leaves are zero in the centered coordinates. Check the original replay against stored Q.
2. Count changes to the first maximum of Q with evidence fixed, and with fresh allocations. Separate changes to the recommendation from changes to the maximum. Compare visits and centered scores between Fill and Centered. Record disagreement even on numerical ties.
3. For each root draw a uniform suffix of 15 actions from s + 3. Replay that suffix after each possible first action with original and shifted rewards. Use the same suffix even when another branch ends early. Record the number of simulated transitions. For identical lengths the shift is common to all actions up to rounding. Count exact first-maximum changes separately from reversals with gaps exceeding 10⁻¹⁰ on both sides. This is a control for unequal horizons under one continuation policy.

## Real Returns

Deploy from 32 common starts per block with s + 4. The primary contrast is return at 128 visits minus return at 8 for Base recommendations. Report the same change for each other policy and the change at 32 visits. Compare each alternative against Base at the same budget. Report both tasks, block means, paired standard errors, wins, losses, and worst start. Differences of differences use the same blocks. Report transition counts separately from visit limits. Preserve every start. Diagnostic scores do not select or certify a policy.
