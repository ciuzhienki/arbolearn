# When Is Solving the Game Cheaper?

**Prefer exact CPU solutions to the tested GPU searches on these public tables.** In 22 of 24 [comparisons](../../../../measurements/samples.md) (`screen.tsv`) a fixed exact method took at most 80% of GPU time on every map. A single action difference invalidated the other two comparisons. No case qualified for a larger trial.

## First Decision on a New Map

We built the [maps](../waves/world.md) from public inputs for each request. Each of eight maps per game supplied five measured groups with two opposite method orders. The [protocol](protocol.md) pairs the methods within each group and uses the map as the unit. Sizes share prefixes. Times below are descriptive medians in milliseconds per batch. The CUDA process and libraries are already running. This comparison includes preparing the map, uploading inputs where needed, executing the method, and returning actions.

| Game | Roots | Full DP | Pruned DP | CPU K128 | GPU K128 | K128 Optimal | K128 Loss ≥4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tag | 1 | 0.911 | N/A | 0.803 | 1.717 | 35/40 | 0 |
| Tag | 1,024 | 0.936 | N/A | 16.297 | 11.586 | 39,153/40,960 | 81 |
| Stations | 1 | 6.303 | 0.196 | 5.790 | 9.109 | 32/40 | 0 |
| Stations | 1,024 | 6.836 | 0.383 | 29.855 | 17.070 | 32,423/40,960 | 162 |

K uses the [recursive policy](../segments/README.md), 128 transitions per root here and [specialized reverse passes](../warp/README.md) on the GPU. Loss is the difference in ticks between the best action and the chosen action under exact continuation. A tick is 1/32 of a return unit. Each group contributes once. The 1,024-root Stations requests repeat all starts on each map with fresh search keys. Full dynamic programming (DP) obtains optimal actions for every start. The [pruned solver](../gapnet/README.md) uses the fare structure and upper bounds. It avoids building the full transition table.

The GPU saved time against the same search on both large batches in the table. The much faster exact methods change the decision about using search. On one Tag root, CPU K128 returned sooner than full DP at the median and missed five optimal moves. Both Tag searches build the entire map even for one request. Generating reachable rows on demand might change that comparison. The 0.428 ms resident GPU K128 time at one root excludes constructing and uploading the map. A hard time limit and a quality requirement can favor different methods.

## Reusing a Map

The [full table](../../../../measurements/samples.md) (`summary.tsv`) separates resident calls from preparation and shows the 32-visit budget, 64-root requests, and a one-step comparison. After solving, a resident query becomes a lookup. On Stations at 1,024 roots this took about two microseconds. Including preparation and spreading it over ten measured calls gives 36.8 microseconds per batch with pruning. The corresponding GPU figures were 6.75 and 7.92 milliseconds at 128 visits. The first GPU preparation took 268.3 ms for Tag, 64 roots, and 32 visits. It could include context initialization. The median preparation time for that setting was 1.67 ms. The first warm group is also reported separately. These are conditional costs for repeated requests on one map.

For this Stations batch the GPU method counted 9,339,404 bytes of device arrays and 4,305,420 bytes of host arrays in the fresh service. Pruning used 13,856 host bytes. The counts exclude the common root input, temporary upload copies, and allocator pools. They do not measure peak memory or power.

## One Disagreement

In Tag, map `b-3`, group 3, zero-based lane 224, CPU K32 chose action 2 while GPU K32 chose 1. Both services had the same discrepancy. Both moves achieve the exact maximum of two ticks. This affects both 1,024-root screens at 32 visits. Keep both invalid under the original rule.

An [independent reconstruction](diagnosis/diagnose.py) shows why. The two children have identical subtrees up to permutation of terms. Both exact posterior probabilities are about 0.479061. Two sibling scans in different orders break the tie in binary64 arithmetic. Fusing the products and sums in the weighted mean reverses the sign of the gap. Aligning the scans restores equality in the reconstruction. The two arithmetic models reproduce the choices. The archived actions cannot identify the actual instruction sequence. A deterministic rule for exact ties cannot resolve a rounded strict difference.

## Verification

Run `scripts/test/compute requests` with the [archive](../../../../measurements/README.md). It checks all 48 cells, rebuilds both tables, and diagnoses the disagreement. The comparison uses one CPU thread and [HW4](../../../../measurements/hardware.md). The exact alternatives rely on finite public data. A learned simulator or an expensive evaluator that only answers local queries has a different cost structure.
