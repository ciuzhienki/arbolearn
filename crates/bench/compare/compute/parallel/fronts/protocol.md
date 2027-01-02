# Decisions on Two Shared Transition Tables

## Question and Boundaries

Does recursive allocation, a change of backup, or independent rollout improve the action taken at a root of a known finite game? Could a parallel method preserve quality at equal transition cost? Keep these questions separate from hardware throughput. A CPU quality screen cannot establish a speed advantage.

Use [Tag and Stations](../waves/world.md) exactly as generated. The planner can inspect only the transition model it queries, including priors and leaf forecasts. The exact solver supplies evaluation scores separately. All starts belong to player zero. Score the chosen first action followed by optimal play, including optimal opposition in Tag. This is a test of root decisions. It does not measure the return of following the same approximate policy for the whole game.

## Fixed Alternatives

Run the [frozen model worker](../segments/main.rs) with the requested start in place of state zero. Use one request at a time, the existing interior rule and standardized transform, sequential halving, and no Gumbel noise. The [policy settings](../../width/defaults/method.rs) and the [redraw intervention](../../width/redraw/protocol.md) determine the exact controls.

| Family | Choices in Tie Order | Difference |
| --- | --- | --- |
| Tracking | T16, T4 | Maximum number of candidates |
| Regularized | R16, R4 | Maximum number of candidates |
| UCT | U16, V16 | Interior constant 0.4 or 1.4 |
| PUCT | P16, Q16 | Interior constant 0.4 or 1.25 |
| W | W16, W4 | Redraw backup, two candidate limits |
| M | M16, M4 | Maximum backup, two candidate limits |
| K | K0.25, K1 | Recursive prior allocation, two regularization scales |
| Flat | F4, F8 | Independent trajectories of four or eight transitions |

Widths 16 and four coincide at a four-action root. Verify that equality in preflight for Tag and run each unique configuration once on that game. Keep the same prior ordering and native tie rules throughout. Also read the action with highest prior mass, breaking ties by index. The exact solver provides the best legal first action and its true return. Count its work once per map, with all root values retained.

Flat assigns the first action of each trajectory by evenly dividing trajectories across actions and assigning the remainder by prior rank. It samples the suffix from the prior, adds a final forecast, and compares means only for sampled actions. Flat estimates performance against this continuation policy. Its estimate does not assume a perfect adversary. K pays a separate credit for each visit below the root. Its width depends on prior mass even before any child score is available. W and M change propagation after observing values below the root. They keep the corresponding Tracking root settings. In particular, these methods may visit different actions subsequently.

## Sampling

Use budgets 32 and 128 charged transitions per search. Draw 32 distinct initial state identifiers uniformly without replacement from the whole map, using the same subset and search keys across methods and budgets. An instance is a full random map seed with these starts. Draw the map, root sampling, and independent search keys from separate addresses of each committed stream. Keep the map identifiers disjoint across stages. Do not pool the tasks.

1. Use 24 development maps per task. For each task and budget independently, choose the configuration with the lowest total regret in each family. Also freeze the best conventional setting C over the first four families, in table order. This gives C up to eight settings. Break exact ties in listed order. Evaluate all competitors with the same evaluation data. Lock all choices before the next stage.
2. Use 48 fresh validation maps per task. Publish the complete matrix. Apply the gates below to each challenger, K, W, M, and Flat, with C as reference. The default T16 and each tuned family remain visible.
3. Open two held-out panels of 64 fresh maps per task only for qualifying tasks. Do not inspect either until both computations finish. Retain the same choices and comparison family. No selection uses the hardware team's keys.

## Measurements

Returns are exact integer ticks, each worth 1/32. For a chosen action, regret is best minus chosen value. Opportunity is the range of true action values. Divide total regret by total opportunity over a cell. A zero range contributes zero to both totals and never counts as severe. If every range is zero report the ratio as undefined. Also report optimal hits including ties, absolute losses of at least four ticks, and relative losses of at least one quarter of the opportunity. The latter count every sampled root in the denominator.

A covered action received a positive number of root visits, credits, or trajectories. Record the fraction of actions covered and whether some optimal action was covered. Split regret into the gap between the optimum and the best covered action, and the gap between that covered best and the chosen action. Confirm that the latter is never negative. Report absolute and signed errors of the planner's root estimate relative to optimal value and to the realized first-action value. The tree statistic, K's regularized estimate, and Flat's selected rollout mean are different quantities. These errors are descriptive.

Record maximum path depth, live transitions, absorbing self-loops, and search tree size. The absorbing transition costs one live edge. Subsequent self-loops are padding but still cost one unit each. Model search and K use one root and one extra node or slot per paid transition. Flat creates no persistent tree and runs B divided by depth trajectories, each with a final forecast. No-search reads the supplied prior. Count public table construction and the complete DP solve separately. Building this model already exposes its finite state structure, making cached DP a relevant deployment option.

## Gates

For every map and contrast average the paired gain in ticks over 32 roots. This is C regret minus challenger regret. For a second endpoint take the fraction where the challenger loses at least one quarter of the root opportunity to C minus the fraction where it gains at least that much. Use only positive opportunities for either event and divide by all 32 roots. Report both event counts and the mean of the lowest 5% of root differences, rounding the count up. Report the worst root and numbers of decreases as well. More wins can offset losses in the net risk statistic. It is not a safety guarantee.

Use one standard error across the 48 independent validation maps to screen for evidence worth pursuing. Require the following on **both** budgets of the same task.

- All routes require mean excess risk plus one standard error at most 0.01.
- A quality route requires mean gain at least 0.125 ticks and a positive lower bound after subtracting one standard error.
- A cost route for K or Flat requires the same lower bound to be at least −0.125 ticks. It identifies only a candidate for a separate hardware comparison.

Confirmation uses paired Student intervals across 128 maps, 127 degrees of freedom. Use two-sided 95% family coverage with Bonferroni correction over 16 contrasts and two endpoints each. Both gain routes share one interval. Replace the one-error bounds by these adjusted bounds and retain the point thresholds. Require both panel signs positive for quality, or both panel means at least −0.125 ticks for the cost route. Keep the original allocation of error even when some tasks stop. A confirmation route must have qualified during validation. A map-level net risk with zero observed variance fails both routes at either stage. Intervals condition on the development selection and use a normal approximation for clustered means. Zero observed variation cannot establish a rare-event bound. The screen alone cannot establish equivalence or authorize a default change.

Report changes relative to T16 and the four conventional choices as descriptions, using both ticks and aggregate opportunity. Values of C can differ across budgets. A 0.125-tick absolute margin could allow a substantial relative increase in regret when C is near perfect. A one-tick change can also count as severe in a narrow range. Publish directional counts at an independent four-tick threshold too. Do not transfer the comparison with C to a hardware result unless both configuration names, including the K scale, match.

## Accounting and Review

Record logical row requirements per root alongside the charged edges. The model worker constructs both a prior and a forecast for each of B + 1 nodes. K reads forecasts for all B + 1 slots and needs the prior at each internal node. Count that prior once even if the backup rereads an edge weight. Flat reads B divided by depth forecasts and one prior row for each suffix step. It also needs the starting prior when trajectories leave a remainder. The supplied prior alone needs one row. These precomputed fields have no neural inference time here. A fused value and policy predictor could charge them differently. In Tag, F8 spends at least one quarter of its allowance after the six-turn horizon.

Check each sampled root against a separate integer solution in mover coordinates. Reconstruct every Flat trajectory. Independently count credit allocations, padding, and depth for every K tree and solve both scales with 65 decimal digits at the first sampled root per map and budget. Require all sampled K probability errors and root value errors in ticks below 1e-10. A different mode within 1e-10 of the reference maximum probability is numerically compatible. Check each tree action has positive visits. Regeneration with the same Rust engine checks the remaining tree decisions exactly. Only the generation step needs Rust.

Use separate 256-bit openings committed by digest before data collection. Sample unsigned 32-bit words by named SHA-256 addresses with rejection for bounded indices. Resolve duplicate map seeds by aborting before use. Validate each stage, lock the development choices and the validation screen, and require both captures to finish before inspecting any confirmation results. Evaluate the complete fixed matrix within an eligible task, including descriptive rows for routes that did not qualify.

No prior, forecast, or reward law varies independently of its task. Tree depths vary across actions. Flat uses a common truncation depth, which may cancel errors from the local forecast. The comparison is conditional on these forecasts and does not isolate width or backup alone. No time, occupancy, accelerator speed, or energy threshold enters selection or the quality gates.
