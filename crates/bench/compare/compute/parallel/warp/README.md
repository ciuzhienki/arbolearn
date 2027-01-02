# Parallel Backups on a Fixed Tree

A warp of 32 GPU threads can cooperate on a **single** recursive posterior. On the Stations maps, the median ratio of full search time to the original ranged from 0.413 to 0.576 across all 12 tested configurations. The action stayed the same. The strongest result concerns execution of a fixed rule. The quality of that rule still depends heavily on the value function.

## What the Kernels Share

The [credit intervals](../segments/README.md) give each subtree a contiguous range of slots. Children at one level occupy disjoint ranges. A block can process all nodes at the same depth, synchronize once, and then move toward the root. One block owns each tree. The proposal, credits, transitions, and integer rewards stay fixed. Each variant returns one action per root synchronously.

- **G** reads global arrays throughout the reverse pass.
- **S** packs metadata, child values, and the root policy into shared memory. It preserves the child order and Newton updates.
- **W** assigns one warp to a subtree of at least nine slots on the 32-action task. Each lane takes one child or zero weight. All lanes reduce mass, slope, and weighted value together. The number of children can be smaller than eight. Small subtrees follow S.
- **A** keeps the root equation. At interior nodes it uses [closed forms](algebra.md) for one or two children and accumulates weighted values with the Newton probes for larger sets.

W and A preserve the local equations in real arithmetic. Their evaluation order can affect rounded comparisons. The [CPU simulation](simulate.rs) includes negative values, unequal integer weights, ties, and 32-way reductions. Its local tests use independent bisection.

## Timing and Accuracy

The [protocol](protocol.md) required at least 15 of 16 paired ratios below 0.95 **on each map** and no decision change. A pair sums both orders. The family bound of 0.0405 over 156 contrasts assumes independent signs within a panel. Clocks can share thermal history. Only two independent maps represent each task.

| Comparison | Full Search Passed | Reverse Pass Passed |
| --- | ---: | ---: |
| S / G | 9 of 18 | 10 of 18 |
| A / G | 18 of 18 | 18 of 18 |
| W / G | 12 of 12 | 12 of 12 |
| A / S | 12 of 18 | 13 of 18 |
| W / S | 12 of 12 | 12 of 12 |

Sharing memory alone was insufficient. On Stations with the network, 64 roots, and 128 visits, the [pooled S/G median](../../../../measurements/samples.md) (`paired.tsv`) was 0.9445. The 15th ratios were 0.9555 and 0.9452. That comparison failed.

The [full batch clocks](../../../../measurements/samples.md) (`clocks.tsv`) below are medians in milliseconds on [HW4](../../../../measurements/hardware.md) at 128 visits. Each call includes generation, any network prediction, the reverse pass, and synchronous delivery to the host. Roots, map, and workspace are already resident. W applies only on Stations.

| Game | Predictor | Roots | G | S | W | A |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tag | Local | 1 | 0.245 | 0.229 | - | 0.210 |
| Tag | Local | 1,024 | 5.156 | 5.141 | - | 4.500 |
| Stations | Local | 1 | 0.471 | 0.441 | 0.205 | 0.409 |
| Stations | Local | 1,024 | 7.523 | 7.513 | 3.554 | 6.831 |
| Stations | Network | 1 | 0.539 | 0.501 | 0.224 | 0.468 |
| Stations | Network | 1,024 | 8.099 | 8.067 | 3.835 | 7.425 |

There were 13,068 CPU root observations, including shared prefixes, and 47,916 corresponding device actions. Every device action matched the CPU. The largest reported absolute root discrepancy was below `1.17e-14` and the maximum mass residual was below `2.01e-14`. The reader reconstructs local posteriors independently. It checks consistency of the recorded network observations without rerunning the [trained network](../neural/README.md).

The [slow pairs](../../../../measurements/samples.md) (`tails.tsv`) show that speedups do not hold on every call. A took longer than G once in 576 measured pairs, by 27.2% on Tag. W took longer than G once in 384, by 13.5% with the network. These comparisons include every measured pair. The extra sentinel write and read before each timed call checked for stale actions outside the clock.

## Resources

The network row at 1,024 roots used three launches and one action read. There were 131,072 transitions and a mean of 3,764.5 distinct network evaluations. W used 14,251,936 bytes of named device arrays and 2,328 bytes of shared arrays per block. The first [initialization](../../../../measurements/samples.md) (`shape.tsv`) with this shape cost 284 ms on one panel and 7.13 ms on the other. These costs can outweigh a resident speedup.

In separate [sustained loads](../../../../measurements/samples.md) (`load.tsv`) without sentinel calls, W delivered 256,820 roots per second at 86.8% board utilization against 120,324 at 84.7% for G. Sampled memory peaked at 126 MiB in both. The prelaunch memory was 11 MiB, but utilization readings across the 22 profiles already ranged from 78% to 99%. A new process can inherit the previous sampling window and clock regime. Background activity cannot be ruled out. The readings do not establish equal peak memory, energy savings, or billable cost.

## When More Work Hurts

The [decision table](../../../../measurements/samples.md) (`decisions.tsv`) scores each action with optimal continuation. At 1,024 roots on each of two Stations maps, increasing the budget from 32 to 128 had opposite effects for the two predictors.

| Predictor | Mean Regret in Ticks | Optimal Hits | Regret at Least Four Ticks |
| --- | --- | --- | --- |
| Local | 0.161 to 0.127 | 1,821 to 1,854 | 1 to 0 |
| Network | 0.190 to 0.397 | 1,768 to 1,584 | 6 to 32 |

An [exploratory decomposition](../../../../measurements/samples.md) (`change.tsv`) separates the change in the best available action from the change in the gap to that action. For the network, broader coverage recovered two ticks in total. Selection lost 426. Of 359 losses against the shorter search, 26 cost at least four ticks. All 26 occurred on the first map. At a fixed budget, switching predictors preserved every root count vector. Better coverage cannot repair an incorrect comparison among visited moves. Two maps cannot identify how often such failures occur elsewhere.

## Reproduction

Run `scripts/test/compute warp` with the `compute-warp` archive. The [registered reader](review.py) and the [subsequent diagnostics](diagnose.py) require only Python 3.11 or later. The two diagnostic tables were added after collection and do not change the gates. The [protocol](protocol.md#reproduction) explains how to repeat the timings from a fresh build. Keep the CPU and device search defaults unchanged.
