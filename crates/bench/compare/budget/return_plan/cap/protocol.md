# Can Search Stop at the Last Positive Return Weight?

Freeze this comparison before collecting any capped policies. Reuse the [cross](../cross/protocol.md) panels starting at 31843000 and 31844000 to check the existing policies, scores, fits, and work. Reserve 31847000 and 31848000 for replication. Each panel has 256 consecutive seeds on each of Lake, Cliff, and Contracts. Report each task and panel separately. A paired fit is one observation. Smoke tests use separate seeds.

## Change Only the Search Horizon

Use the [original calibration](../protocol.md) with prior seeds 510000 through 510063. The first two observation streams provide the dynamics and critic. Run ordinary search (A) as the pilot. Force each legal first action four times, then follow the pilot policy in the fitted model. Fit one mixture per seed against independent third-stream labels. Compare A with two new searches using that same frozen mixture.

- M runs to the ordinary visit limit.
- C also stops on arrival at decision depth H, the largest horizon with **strictly positive** mass. Retain even tiny positive weights. Count the root as zero. Chance afterstates consume no depth. Keep the successor prediction at a live cut and check the incoming backup against the mixture.

Use 128 completed visits per nontrivial root, zero root noise, and progressive widening. Keep the adaptive schedule and play rule fixed. Charge both M and C for labels, training paths, and the separate pilot. Report initial and recurrent rows and batches, completed visits, deepest live decision, chance traffic, and live cuts. Count simulated training transitions separately. Do not spend saved rows on additional visits.

## Check Decisions as Well as Work

At H the incoming continuation vanishes. Search below that edge can still affect the tree's estimate of prediction noise and its visit allocation. Compare M with C at each root. Record changes in the standardized multiplier at a fixed visit count of one, the final action visit counts, and the action values. Count a scale change above 1e-9 relative to the larger magnitude or one, and a Q change above 1e-9 absolute. Count reassigned visits as half the sum of absolute count changes. Retain the choices, priors, values, visits, and actual play multipliers for changed decisions. The final snapshots can show an association but cannot establish the order of changes during search.

Measure each complete played policy from reset under true dynamics with discount 0.9 over 512 decisions. For C minus M, C minus A, and M minus A report paired means, sample standard errors, gains and losses beyond 1e-9, mean downside including zeros, and every losing seed. Include action changes at unreachable states. Measure exposure as the candidate's expected discounted visits to states where the two policies differ. Verify returns independently using the [readout oracle](../readout/truth.py).

The primary question is whether C saves recurrent rows without changing any played action relative to M. Require fewer mean rows and no changes in each fresh task and panel to describe this as a decision-preserving saving on these panels. Report all ties, regressions, and worst cases even if that screen fails. The experiment cannot establish general equivalence or select a default search rule.
