# Experiments of Stage 2 (Endgame Accuracy)

These experiments decided the three questions of the stage 2 exit gate: packet gap, lateral spill, and refresh schedule. They follow the protocol in `docs/verification.md` (endgame accuracy):

- 400 Othello positions with 14 empty squares, in which the moves differ in exact value, and 1600 fresh ones for the confirmation of the packet limit.
- Sequential halving at the root with 16 candidates, keys on, and seeds paired by position.
- Two evaluators, random rollouts (4 playouts, uniform priors) and a heuristic with sharp priors.

"Optimal" is the rate of played moves with the best exact value. "Difference" is the rate minus that of the first row of its group, in points. "Sign test" is the p-value of the two-sided sign test on the positions where exactly one of the two configurations is right. "Batch" is the mean number of states per evaluator call. "Time" is the time per visit, which includes evaluation and uses 16 threads; it compares rows within one table only. The budget is `N`, and the packet is `k`.

The code is `src/search/_experiments.rs`. At the commit that adds this record, spill and recomputation at every backup are the only behavior, so `experiment_packet_gap` reproduces the second packet-gap table and `experiment_packet_limit` the third. The first table, and the spill and refresh tables, came from variants that are gone.

## Packet Gap

Packets of `k` visits per evaluation round, with a driver loop that has no packet limit, against `k = 1` at the same budget `N`. The rule, written before the runs: packets are safe up to the largest ratio `k / N` at which no budget and no evaluator plays optimal moves significantly less often than with `k = 1`, nor by more than 2 points.

### First Run

400 positions, without spill, and with the update by differences and the power-of-two refresh. This run came before the spill and refresh decisions.

| Evaluator | Budget | Packet | Optimal | Difference | Sign Test | Batch | Time |
|---|---|---|---|---|---|---|---|
| Rollouts | 64 | 1 | 67.2 % | +0.0 | 1.000 | 1.0 | 1.08 µs |
| Rollouts | 64 | 4 | 66.5 % | -0.8 | 0.824 | 3.5 | 1.27 µs |
| Rollouts | 64 | 16 | 69.0 % | +1.8 | 0.505 | 9.1 | 1.07 µs |
| Rollouts | 64 | 64 | 68.0 % | +0.8 | 0.818 | 10.1 | 1.06 µs |
| Rollouts | 256 | 1 | 71.2 % | +0.0 | 1.000 | 1.0 | 1.14 µs |
| Rollouts | 256 | 4 | 74.0 % | +2.8 | 0.289 | 3.8 | 1.10 µs |
| Rollouts | 256 | 16 | 76.5 % | +5.2 | 0.019 | 12.4 | 0.93 µs |
| Rollouts | 256 | 64 | 79.8 % | +8.5 | 0.000 | 22.7 | 0.94 µs |
| Rollouts | 256 | 256 | 80.8 % | +9.5 | 0.000 | 23.7 | 1.01 µs |
| Rollouts | 1024 | 1 | 77.0 % | +0.0 | 1.000 | 1.0 | 1.12 µs |
| Rollouts | 1024 | 4 | 75.5 % | -1.5 | 0.590 | 3.3 | 0.92 µs |
| Rollouts | 1024 | 16 | 81.5 % | +4.5 | 0.063 | 12.5 | 0.83 µs |
| Rollouts | 1024 | 64 | 82.8 % | +5.8 | 0.015 | 33.2 | 0.81 µs |
| Rollouts | 1024 | 256 | 84.2 % | +7.2 | 0.002 | 49.6 | 0.89 µs |
| Heuristic | 64 | 1 | 79.0 % | +0.0 | 1.000 | 1.0 | 0.78 µs |
| Heuristic | 64 | 4 | 78.5 % | -0.5 | 0.727 | 3.3 | 0.56 µs |
| Heuristic | 64 | 16 | 77.8 % | -1.2 | 0.383 | 7.6 | 0.53 µs |
| Heuristic | 64 | 64 | 78.2 % | -0.8 | 0.664 | 8.0 | 0.62 µs |
| Heuristic | 256 | 1 | 82.2 % | +0.0 | 1.000 | 1.0 | 0.62 µs |
| Heuristic | 256 | 4 | 81.0 % | -1.2 | 0.227 | 3.4 | 0.56 µs |
| Heuristic | 256 | 16 | 80.5 % | -1.8 | 0.248 | 10.0 | 0.51 µs |
| Heuristic | 256 | 64 | 78.0 % | -4.2 | 0.005 | 16.3 | 0.43 µs |
| Heuristic | 256 | 256 | 78.8 % | -3.5 | 0.029 | 17.0 | 0.42 µs |
| Heuristic | 1024 | 1 | 81.5 % | +0.0 | 1.000 | 1.0 | 0.65 µs |
| Heuristic | 1024 | 4 | 84.5 % | +3.0 | 0.012 | 3.0 | 0.63 µs |
| Heuristic | 1024 | 16 | 82.0 % | +0.5 | 0.868 | 8.8 | 0.56 µs |
| Heuristic | 1024 | 64 | 80.8 % | -0.8 | 0.755 | 20.1 | 0.53 µs |
| Heuristic | 1024 | 256 | 79.8 % | -1.8 | 0.371 | 29.9 | 0.51 µs |

### Second Run

The same 400 positions, with spill and recomputation at every backup, after their adoption. Spill moves the batch toward `k`, so the first table no longer described the shipped configuration.

| Evaluator | Budget | Packet | Optimal | Difference | Sign Test | Batch | Time |
|---|---|---|---|---|---|---|---|
| Rollouts | 64 | 1 | 67.2 % | +0.0 | 1.000 | 1.0 | 1.22 µs |
| Rollouts | 64 | 2 | 67.0 % | -0.2 | 1.000 | 1.9 | 1.13 µs |
| Rollouts | 64 | 4 | 66.2 % | -1.0 | 0.738 | 3.5 | 1.05 µs |
| Rollouts | 64 | 8 | 67.0 % | -0.2 | 1.000 | 6.2 | 1.12 µs |
| Rollouts | 64 | 16 | 68.8 % | +1.5 | 0.572 | 9.4 | 1.13 µs |
| Rollouts | 64 | 32 | 70.0 % | +2.8 | 0.228 | 11.4 | 1.13 µs |
| Rollouts | 64 | 64 | 68.8 % | +1.5 | 0.550 | 12.1 | 1.17 µs |
| Rollouts | 256 | 1 | 70.8 % | +0.0 | 1.000 | 1.0 | 1.10 µs |
| Rollouts | 256 | 2 | 75.0 % | +4.2 | 0.078 | 1.9 | 1.19 µs |
| Rollouts | 256 | 4 | 74.8 % | +4.0 | 0.105 | 3.8 | 1.00 µs |
| Rollouts | 256 | 8 | 75.5 % | +4.8 | 0.050 | 7.4 | 0.90 µs |
| Rollouts | 256 | 16 | 79.2 % | +8.5 | 0.000 | 13.4 | 1.02 µs |
| Rollouts | 256 | 32 | 80.0 % | +9.2 | 0.000 | 22.5 | 1.05 µs |
| Rollouts | 256 | 64 | 80.2 % | +9.5 | 0.000 | 31.8 | 1.02 µs |
| Rollouts | 256 | 256 | 78.8 % | +8.0 | 0.000 | 38.4 | 0.98 µs |
| Rollouts | 1024 | 1 | 76.5 % | +0.0 | 1.000 | 1.0 | 1.12 µs |
| Rollouts | 1024 | 2 | 77.0 % | +0.5 | 0.917 | 1.7 | 0.99 µs |
| Rollouts | 1024 | 4 | 73.5 % | -3.0 | 0.246 | 3.3 | 0.92 µs |
| Rollouts | 1024 | 8 | 73.2 % | -3.2 | 0.198 | 6.9 | 0.86 µs |
| Rollouts | 1024 | 16 | 82.2 % | +5.8 | 0.019 | 14.2 | 0.81 µs |
| Rollouts | 1024 | 32 | 81.8 % | +5.2 | 0.020 | 27.7 | 0.82 µs |
| Rollouts | 1024 | 64 | 82.2 % | +5.8 | 0.014 | 49.4 | 0.83 µs |
| Rollouts | 1024 | 256 | 85.2 % | +8.8 | 0.000 | 106.6 | 0.88 µs |
| Heuristic | 64 | 1 | 79.0 % | +0.0 | 1.000 | 1.0 | 0.57 µs |
| Heuristic | 64 | 2 | 79.0 % | +0.0 | 1.000 | 1.9 | 0.61 µs |
| Heuristic | 64 | 4 | 78.2 % | -0.8 | 0.508 | 3.4 | 0.54 µs |
| Heuristic | 64 | 8 | 79.0 % | +0.0 | 1.000 | 6.0 | 0.57 µs |
| Heuristic | 64 | 16 | 77.8 % | -1.2 | 0.405 | 9.3 | 0.56 µs |
| Heuristic | 64 | 32 | 78.0 % | -1.0 | 0.523 | 11.6 | 0.54 µs |
| Heuristic | 64 | 64 | 77.5 % | -1.5 | 0.327 | 12.3 | 0.57 µs |
| Heuristic | 256 | 1 | 82.2 % | +0.0 | 1.000 | 1.0 | 0.65 µs |
| Heuristic | 256 | 2 | 82.2 % | +0.0 | 1.000 | 1.8 | 0.56 µs |
| Heuristic | 256 | 4 | 80.5 % | -1.8 | 0.092 | 3.6 | 0.63 µs |
| Heuristic | 256 | 8 | 81.0 % | -1.2 | 0.267 | 7.0 | 0.52 µs |
| Heuristic | 256 | 16 | 79.8 % | -2.5 | 0.076 | 12.8 | 0.48 µs |
| Heuristic | 256 | 32 | 79.2 % | -3.0 | 0.058 | 21.7 | 0.47 µs |
| Heuristic | 256 | 64 | 77.8 % | -4.5 | 0.006 | 30.5 | 0.47 µs |
| Heuristic | 256 | 256 | 78.2 % | -4.0 | 0.017 | 36.1 | 0.47 µs |
| Heuristic | 1024 | 1 | 81.2 % | +0.0 | 1.000 | 1.0 | 0.76 µs |
| Heuristic | 1024 | 2 | 82.0 % | +0.8 | 0.250 | 1.7 | 0.74 µs |
| Heuristic | 1024 | 4 | 83.5 % | +2.2 | 0.078 | 3.3 | 0.64 µs |
| Heuristic | 1024 | 8 | 84.0 % | +2.8 | 0.080 | 6.5 | 0.52 µs |
| Heuristic | 1024 | 16 | 83.5 % | +2.2 | 0.188 | 13.2 | 0.45 µs |
| Heuristic | 1024 | 32 | 82.5 % | +1.2 | 0.500 | 25.7 | 0.44 µs |
| Heuristic | 1024 | 64 | 82.8 % | +1.5 | 0.441 | 46.8 | 0.41 µs |
| Heuristic | 1024 | 256 | 79.8 % | -1.5 | 0.497 | 104.7 | 0.44 µs |

This run could not apply the rule. Its bound of 2 points is about 1.2 standard deviations of a paired difference at 400 positions, so noise alone crossed it: rollouts at `N = 1024` lost 3.0 and 3.2 points at `k = 4` and `k = 8`, ratios of `1/256` and `1/128`, and then played significantly better from `k = 16` on. A literal reading would forbid every packet. The rule stayed; the sample grew, with fresh positions, so that the positions that raised the doubt could not confirm themselves.

### Confirmation on Fresh Positions

1600 positions from another seed, checked to be disjoint from the first 400, where the bound is about 2.4 standard deviations. Only the candidate ratios `1/8`, `1/16`, `1/32`, and `1/64` were tested, on the assumption that smaller ratios lose no more. The protocol was written into `docs/verification.md` before the run.

| Evaluator | Budget | Packet | Optimal | Difference | Sign Test | Batch | Time |
|---|---|---|---|---|---|---|---|
| Rollouts | 64 | 1 | 69.2 % | +0.0 | 1.000 | 1.0 | 1.10 µs |
| Rollouts | 64 | 2 | 70.3 % | +1.1 | 0.343 | 1.9 | 0.98 µs |
| Rollouts | 64 | 4 | 68.9 % | -0.3 | 0.819 | 3.5 | 1.04 µs |
| Rollouts | 64 | 8 | 70.9 % | +1.7 | 0.145 | 6.2 | 1.07 µs |
| Rollouts | 256 | 1 | 76.9 % | +0.0 | 1.000 | 1.0 | 0.99 µs |
| Rollouts | 256 | 4 | 78.4 % | +1.5 | 0.186 | 3.8 | 0.90 µs |
| Rollouts | 256 | 8 | 78.2 % | +1.4 | 0.216 | 7.4 | 0.84 µs |
| Rollouts | 256 | 16 | 79.6 % | +2.8 | 0.010 | 13.3 | 0.86 µs |
| Rollouts | 256 | 32 | 81.2 % | +4.4 | 0.000 | 22.5 | 0.87 µs |
| Rollouts | 1024 | 1 | 76.6 % | +0.0 | 1.000 | 1.0 | 0.95 µs |
| Rollouts | 1024 | 16 | 82.2 % | +5.7 | 0.000 | 14.2 | 0.74 µs |
| Rollouts | 1024 | 32 | 83.5 % | +6.9 | 0.000 | 27.6 | 0.76 µs |
| Rollouts | 1024 | 64 | 85.4 % | +8.8 | 0.000 | 49.2 | 0.76 µs |
| Rollouts | 1024 | 128 | 86.2 % | +9.7 | 0.000 | 78.4 | 0.77 µs |
| Heuristic | 64 | 1 | 78.8 % | +0.0 | 1.000 | 1.0 | 0.53 µs |
| Heuristic | 64 | 2 | 78.8 % | +0.0 | 1.000 | 1.9 | 0.61 µs |
| Heuristic | 64 | 4 | 78.6 % | -0.2 | 0.736 | 3.4 | 0.46 µs |
| Heuristic | 64 | 8 | 78.3 % | -0.5 | 0.434 | 6.0 | 0.45 µs |
| Heuristic | 256 | 1 | 81.9 % | +0.0 | 1.000 | 1.0 | 0.61 µs |
| Heuristic | 256 | 4 | 81.8 % | -0.2 | 0.775 | 3.6 | 0.49 µs |
| Heuristic | 256 | 8 | 81.1 % | -0.9 | 0.184 | 6.9 | 0.40 µs |
| Heuristic | 256 | 16 | 80.4 % | -1.5 | 0.028 | 12.7 | 0.37 µs |
| Heuristic | 256 | 32 | 79.1 % | -2.9 | 0.000 | 21.7 | 0.36 µs |
| Heuristic | 1024 | 1 | 84.2 % | +0.0 | 1.000 | 1.0 | 0.64 µs |
| Heuristic | 1024 | 16 | 83.8 % | -0.4 | 0.586 | 13.1 | 0.40 µs |
| Heuristic | 1024 | 32 | 83.8 % | -0.4 | 0.696 | 25.6 | 0.36 µs |
| Heuristic | 1024 | 64 | 82.9 % | -1.2 | 0.142 | 46.5 | 0.36 µs |
| Heuristic | 1024 | 128 | 81.3 % | -2.9 | 0.001 | 75.6 | 0.40 µs |

| Ratio | Verdict | Deciding Configuration |
|---|---|---|
| 1/8 | Fails | Heuristic, `N = 256`, `k = 32`: -2.9 points, p < 0.001 |
| 1/16 | Fails | Heuristic, `N = 256`, `k = 16`: -1.5 points, p = 0.028 |
| 1/32 | Passes | Worst: heuristic, `N = 256`, `k = 8`, -0.9 points, p = 0.184 |
| 1/64 | Passes | Worst: heuristic, `N = 256`, `k = 4`, -0.2 points |

With rollouts, larger packets play better. Their targets are flat, and the visits that a packet spreads over edges with frozen values add breadth that sequential tracking lacks; the gain reaches 9.7 points at `N = 1024`. With the sharp heuristic, the rate falls steadily with `k / N`.

**Decision.** Drivers cap the visits in flight of one search at a thirty-second of the budget, or of the visits of the root when reuse kept more (`Search::packet_limit`). The gain with flat targets is recorded but not used: it is a property of these evaluators, and a network gives sharp priors.

## Lateral Spill

The spill variant reallocates the visits that children return among the other edges of the node, with the target renormalized over the edges that returned nothing, until a round places nothing. A root under sequential halving keeps its quotas. The budget is 1024.

| Evaluator | Budget | Packet | Spill | Optimal | Difference | Sign Test | Batch | Time |
|---|---|---|---|---|---|---|---|---|
| Rollouts | 1024 | 16 | no | 81.5 % | +0.0 | 1.000 | 12.5 | 0.86 µs |
| Rollouts | 1024 | 16 | yes | 81.2 % | -0.2 | 1.000 | 14.2 | 0.80 µs |
| Rollouts | 1024 | 64 | no | 82.8 % | +0.0 | 1.000 | 33.2 | 0.90 µs |
| Rollouts | 1024 | 64 | yes | 82.2 % | -0.5 | 0.875 | 49.4 | 0.80 µs |
| Rollouts | 1024 | 256 | no | 84.2 % | +0.0 | 1.000 | 49.6 | 0.91 µs |
| Rollouts | 1024 | 256 | yes | 85.0 % | +0.8 | 0.743 | 106.6 | 0.85 µs |
| Heuristic | 1024 | 16 | no | 82.0 % | +0.0 | 1.000 | 8.8 | 0.59 µs |
| Heuristic | 1024 | 16 | yes | 83.0 % | +1.0 | 0.541 | 13.2 | 0.42 µs |
| Heuristic | 1024 | 64 | no | 80.8 % | +0.0 | 1.000 | 20.1 | 0.51 µs |
| Heuristic | 1024 | 64 | yes | 82.8 % | +2.0 | 0.185 | 46.6 | 0.35 µs |
| Heuristic | 1024 | 256 | no | 79.8 % | +0.0 | 1.000 | 29.9 | 0.54 µs |
| Heuristic | 1024 | 256 | yes | 79.8 % | +0.0 | 1.000 | 104.7 | 0.41 µs |

Spill raises the mean batch by 14 % to 250 %, and more for larger packets. It changes the rate by between -0.5 and +2.0 points, never significantly.

**Decision.** Spill is adopted below the root. Spill can route extra visits to rare chance outcomes. The chance node tests must check that allocation follows the probabilities without spill.

## Refresh Schedule

Recomputing a node from all its visited children at every backup, against the difference update with a full refresh when the visit count crosses a power of two. Both run with keys, so transpositions make cached values stale.

| Evaluator | Budget | Packet | Refresh | Optimal | Difference | Sign Test | Batch | Time |
|---|---|---|---|---|---|---|---|---|
| Rollouts | 256 | 1 | powers of two | 71.2 % | +0.0 | 1.000 | 1.0 | 1.01 µs |
| Rollouts | 256 | 1 | every backup | 70.8 % | -0.5 | 0.625 | 1.0 | 1.04 µs |
| Rollouts | 256 | 16 | powers of two | 76.5 % | +0.0 | 1.000 | 12.4 | 0.93 µs |
| Rollouts | 256 | 16 | every backup | 76.8 % | +0.2 | 1.000 | 12.4 | 0.93 µs |
| Rollouts | 1024 | 1 | powers of two | 77.0 % | +0.0 | 1.000 | 1.0 | 1.04 µs |
| Rollouts | 1024 | 1 | every backup | 76.5 % | -0.5 | 0.774 | 1.0 | 1.10 µs |
| Rollouts | 1024 | 16 | powers of two | 81.5 % | +0.0 | 1.000 | 12.5 | 0.85 µs |
| Rollouts | 1024 | 16 | every backup | 81.0 % | -0.5 | 0.774 | 12.5 | 0.91 µs |
| Heuristic | 256 | 1 | powers of two | 82.2 % | +0.0 | 1.000 | 1.0 | 0.56 µs |
| Heuristic | 256 | 1 | every backup | 82.2 % | +0.0 | 1.000 | 1.0 | 0.61 µs |
| Heuristic | 256 | 16 | powers of two | 80.5 % | +0.0 | 1.000 | 10.0 | 0.57 µs |
| Heuristic | 256 | 16 | every backup | 81.0 % | +0.5 | 0.500 | 10.0 | 0.49 µs |
| Heuristic | 1024 | 1 | powers of two | 81.5 % | +0.0 | 1.000 | 1.0 | 0.68 µs |
| Heuristic | 1024 | 1 | every backup | 81.2 % | -0.2 | 1.000 | 1.0 | 0.72 µs |
| Heuristic | 1024 | 16 | powers of two | 82.0 % | +0.0 | 1.000 | 8.8 | 0.60 µs |
| Heuristic | 1024 | 16 | every backup | 83.5 % | +1.5 | 0.031 | 8.8 | 0.62 µs |

Refreshing at every backup plays significantly better in one configuration of eight (+1.5 points, p = 0.031, heuristic, `N = 1024`, `k = 16`) and never worse. It costs up to 7 % of time per visit with these cheap evaluators.

**Decision.** Under the rule written before the run, refreshing at every backup replaces the power-of-two schedule. The evidence is weak: one test of eight at the 5 % level, without a correction for several tests. The change is still kept because it removes a structural constant and the approximation of stale caches, at a cost that a neural evaluator hides. A node therefore costs time in its number of visited edges at each backup through it; if that shows in Go at the root, an incremental update of the root alone is the first remedy to try.
