# Diagnose the Numerical Change under Concatenation

A deterministic row-wise network at fixed weights permits arbitrary stacking in exact arithmetic. The GPU path uses [matrix layouts](../../../../burn/src/_cube/blas.rs) and an [epilogue heuristic](../../../../burn/src/_cube/blas/affine.rs). Changing the shape can affect the arithmetic. Device views and updates after a copy introduce other possible explanations. The following controls isolate a sufficient cause under the tested conditions.

## Full Fits at Development

With [one concatenation per interval](narrow.patch) ten of 22 fits changed on each device. These were the two Cliff Double DQN shapes and all three short DQN tasks, on both seeds. The largest absolute changes on either device were 1.91e−6 for losses, 3.82e−6 for Q, and 2.80e−7 for either network, rounded up. No choice or return changed. The original tolerances held. HW4 had 106 changed losses, 453 changed legal scores, 14,201 online parameters, and 14,095 target parameters. On HW5 the counts were 109, 478, 14,368, and 14,259, respectively. Identical maxima do not imply identical trajectories.

### First Eight Projections

Under the [diagnostic plan](projection-plan.md) inspect the two layers on HW4 before capture. Use all 18 bootstrap inputs with sync eight. On every call the exposed two-layer path reproduced the original forward, including signed zeros. Feature words matched. All 18 instrumented fits agreed exactly with the corresponding earlier concatenated outcomes.

Of 468,567 hidden activations, 66,109 changed under concatenation, across 50 of 144 steps and eight of 18 fits. The maximum change was about 1.19e−7. Of 27,740 output scores, 8,694 changed across 80 steps and ten fits, with maximum 8.94e−8. Some output differences therefore appeared without a first-layer difference.

Repeating the original forward and reloading the same input at the original dimensions yielded zero changes. Reading the concatenated result via a device slice or cutting it on the host gave identical values. Projecting just the original step with enough **trailing zero rows** to reach the larger size produced the same aggregate counts and maxima as concatenation. This last check compares summaries. It does not establish word-for-word identity of the two tall matrices.

### Full Intervention

The [second experiment](intervention.md) forces a fresh forward on the target at every live step throughout graph replay. Both treatments upload the input from the host, check every bit on device readback, and extract just the live prefix of the result. They share no scores between steps. In the short treatment the input keeps its original height. In the tall treatment it ends with zeros through the height that concatenation would have used. The weights stay fixed within each original target interval and change normally at the next copy.

The [independent comparison](intervened.py) found 73,680 words per treatment across the 18 fits. Every short result reproduced the original control. Every tall result reproduced concatenation, including the eight unaffected fits. In order of Cliff 64, Cliff 128, Lake 35, Cliff 35, and Inventory 35, the first differing losses had zero-based indices 21, 49, 2, 17, 6 on the first seed and 33, 26, 4, 1, 1 on the second. These indices and every subsequent loss agreed with the predictions. All legal scores, final parameters, and policy quality also agreed.

On these HW4 cases changing projection dimensions and associated storage suffices to reproduce the discrepancy. No reuse of another step's predictions is needed. We did not record internal arithmetic order, identify an individual vendor kernel, repeat this intervention on HW5, or trace unrelated historical search discrepancies to this cause. The [corrected path](repair.md) avoided the measured failure at a cost in setup and sharing opportunities.
