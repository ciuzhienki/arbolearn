# One-Sided Loss Bounds for New Checkpoints

Before inspecting the new runs, we expanded the plan from 16 to 64 adjacent seed pairs, from (1460330, 1460331) through (1460456, 1460457). Each pair contributes all four combinations of data and model seeds on Lake, Cliff, and Inventory. Require exactly 768 rows. No interim analysis, repeated testing, threshold changes, or extension based on results.

## Access and Randomization

The selector reads only case numbers, task names, and action maps for the greedy policies at updates 0, 35, 128, and 512. Number cases from zero in task order as above, then by pair, data seed, and model seed. Keep exact scores, seed identities, and training labels outside the selection process.

Use a fresh Python `random.Random` stream for each episode. Its seed is `(0xACCE2027 << 32) | (case << 16) | (stage << 12) | episode`, with indices starting at zero. Reset the simulator and draw 256 uniform values per trial, sharing them by time step. Use discount 19/20. We assume the simulator matches deployment and that floating-point sampling represents the uniform slip directions and the tabulated demand law.

1. At stage 0, nominate the best of updates 0, 35, and 128 by mean discounted return over 32 fresh starts per policy. An exact tie favors the latest checkpoint. Keep update 512 as the fallback.
2. Skip confirmation and keep the fallback if the action maps match. Otherwise fix the nominee and loss bounds, then compare once on 128 fresh paired starts at stage 1. Simulate the common prefix once and copy the state at the first disagreement. Feed both rules exactly the same differences. No evaluation score or training seed enters either stage or the loss calculation.

## Two Fixed Rules

Let `d` be the nominee return minus the fallback return, with `-d <= W`. For each fraction `f` in `(1, 2, 4, 8, 16, 32, 56) / 64`, multiply the 128 factors `1 + f*d/W`. Switch if the mean of the seven products reaches 20.

The ordinary rule uses full return widths 1, 2000, and 164 for Lake, Cliff, and Inventory. The proposed rule uses the largest paired loss over all reachable sequences of common disturbances, with a lower limit of zero. For a zero bound, switch only upon observing a strictly positive gain. Under the null, a nonnegative difference with expectation at most zero must vanish almost surely.

Certification requires the complete disturbance support and a deterministic transition and reward for each disturbance. The certificate uses no probabilities or evaluation transitions. Sampling a subset, using independent noise on each path, or substituting an approximate learned simulator would invalidate the guarantee. Solve on the graph of reachable state pairs, with zero rewards after termination and exact ticks of 1/20. Count distinct support evaluations and Bellman edge visits separately from simulator transitions and shared steps.

Compute paired returns with denominator `20^256`. For both rules round differences down and positive loss bounds up to a grid of `2^-32`. Use integer products to test the threshold. This keeps factors nonnegative with conditional expectation at most one when the true gain is at most zero. Each rule has a 5% risk bound per fit under independent confirmation pairs. The bound does not hold simultaneously across fits or for switching whenever either rule accepts. Compare the ordinary decision with its floating-point version as a numerical check.

## Outcomes and Decision

Join exact archived scores after fixing all decisions. The endpoint is expected discounted return at the normal start. Report the uniform mean over live states separately. For shared and crossed seeds on each task, report mean gains vs 512, the direct difference, the standard error across 64 block means, promotion counts, and downside. Use a tolerance of `1e-9` only to label archived differences. Keep every failure.

For each fit, score the change from the ordinary to the proposed rule as +1 for a gain, −1 for a loss, and 0 for a tie. Within each seed pair, sum these signs over its 12 fits. Apply a one-sided exact sign test to the 64 sums, omitting zeros. Assuming independent and exchangeable blocks, the null assigns a probability of at most half to a positive sign conditional on a nonzero block. Set `p = 1` for all ties. Repeat within each task using its four fits per block and adjust the three probabilities by Holm's method. Task claims require the primary test to pass. These tests address sign frequency only.

Advance the proposal for practical study only if all three conditions hold.

* The primary p-value and the adjusted values on Lake and Inventory are at most 0.05.
* Both seed splits show a positive mean change on Lake and Inventory. Neither Cliff split loses mean return beyond numerical tolerance.
* The proposed rule introduces no new actual loss against 512 by accepting a nominee that the ordinary rule rejected.

Otherwise retain the ordinary rule. The experiment can establish benefit under known support. It cannot establish a runtime advantage or robustness to simulator error.
