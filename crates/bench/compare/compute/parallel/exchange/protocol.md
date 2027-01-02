# Reusing Positive Attempts without Changing the Update

This is a mechanism check. The [five laws](../race/protocol.md), their means, and the [single packet errors](../race/dispersion.md) are already known. No fresh tuning or blind trials enter this check. Fix the following claims and controls before evaluating any new matrix.

## Question

Can a fixed set of independent rollout predictions improve the label used for training without changing the mean policy at any finite budget? Use the same prior sampler, lengths, predictions, and fallback as [Batch](../race/batch.py). Keep every positive group in the packet. A zero length, if present, remains last. A length that would exceed capacity contributes no rows.

## Comparisons

1. First uses the original ordered conditional label.
2. Ends averages the labels from the positive groups in forward and reverse order. Integrate their individual success probabilities in both orders. Use a single common terminal label or prior in both.
3. Share draws one success ticket per positive group with probability equal to its product of returns. Use all successful positive groups with equal mass. If none succeed, use the terminal label or fallback. When all returns are binary, the tickets need no randomness.
4. Split enumerates both labels. [Group](../proposals/README.md) draws one observation for each of B proposals, pools identical labels and uses their sample proportions and means. Both supply strong fixed references with potentially different mean policies. Respect their different access to information.

Primary labels use a prior sample for a positive residual. Secondary labels use an exact prior on overrun. Keep the original sampled label on a zero length in both. Measure mean policy, root mean square error of a single label against the exponential update of the true means, and expected predictions, length draws, proposals, and ticket costs. Integrate all randomness. Use the case in which the better action has prior 1/64 to check whether more accurate labels change rare action coverage.

## Tests and Limits

On the five laws use λ in {2, 8, 16} and B in {0, 2, 8, 32, 128}. Give descriptive wins, ties and losses at tolerance 10⁻¹⁰ across 60 positive cells and separately on the 48 with different means. Give the counts on the 36 binary cells separately. Give counterexamples for moving the zero and for ordering by the result. Check small cases by independent enumeration including fractional returns, terminal zero lengths, and overrun. Check the First means and errors against the earlier recurrence. Report any failed claim with a reproduction. Permit one arithmetic correction before reporting.

A rearrangement must preserve the finite mean, including at zero budget. Ends should weakly reduce mean square error in every case. Share should reduce it at least as much as Ends when all positive products are binary. Retain an improvement for investigation if these claims hold and at least one positive cell has a reduction of at least 20% in root mean square error. Also count improvements of that size outside ties. Defer a timing experiment unless one fixed method beats Group on primary error in at least two unequal laws at both 32 and 128 predictions, with the same λ across these four cells and no more prediction slots. This is a necessary condition only. Do not infer a change in expected decision return from a variance reduction. A batch never observes future rollouts early to change its length schedule.
