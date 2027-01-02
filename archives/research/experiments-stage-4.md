# Experiments of Stage 4 (Bounds)

These experiments decided the questions of the stage 4 exit gate: clamping at interior nodes, bounds in sequential halving, and budget spent on exact children. They also checked every proof against an exhaustive solver. The protocol and the decision rules, written before the runs, are in `docs/verification.md` (bounds). The game is Othello with the utility range `[-1, 1]` declared, the evaluators are the random rollouts and the heuristic of the second stage, and the search uses sequential halving with 16 candidates, keys, and the packet limit `N / 32`.

Every search of the library in these records ran with lateral spill, its default until 14 December 2026, unless a command or an experiment sets the spill itself. To reproduce them under the later default, `Spill::Root`, add `spill=lateral` to the options of the library in `medit`, or set `spill: Spill::Lateral` in code.

## Two Faults Found by the Tests

The soundness tests found two faults before any experiment ran. Both changed the design.

- Starvation: With uniform evaluations, the tracker solving tic-tac-toe sent more than two million visits to one line whose child was exact, and stopped evaluating at 1281 states. Absorbed visits raised the largest visit count of the parent, which sharpened `sigma` toward the exact child, so the other edges received exponentially fewer visits. Exact children now leave the target of the tracker at every node but keep their values, and the search solves tic-tac-toe in about 3800 evaluations.
- Stale bounds: Under sequential halving, a node whose children had all become pruned or exact through other parents still looked inexact, refused every visit, and stalled the search. Routing now recomputes the bounds of each node it enters.

## Pilot of Empty Squares

The pilot ran 100 positions from seed 3, used for nothing else, with the heuristic at `N = 1024`.

| Empty Squares | Optimal | Solved |
|---|---|---|
| 10 | 86.0 % | 6.0 % |
| 12 | 75.0 % | 2.0 % |
| 14 | 83.0 % | 0.0 % |

No count reached the fifth of solved searches that the rule asked for, so the runs used 10 empty squares, flagged. Bounds therefore act mostly below the root, through pruning, clamping, absorption, and freezing, and rarely end a search.

## Runs

The runs used 1000 positions with 10 empty squares from seed 21. Rows show the default configuration of the time, clamping everywhere with bounds in halving, against a variant. The column "Default" counts the positions where only the default plays an optimal move and those where only the variant does. Evaluations include the root.

| Evaluator | `N` | Optimal | Solved | Evaluations | Free Visits | Root Clamping Only | Default | Plain Halving | Default |
|---|---|---|---|---|---|---|---|---|---|
| Rollouts | 64 | 76.1 % | 0.1 % | 64.4 | -0.7 % | 76.1 % | +0 -0 | 76.1 % | +0 -0 |
| Rollouts | 256 | 82.7 % | 0.8 % | 243.4 | 4.8 % | 82.6 % | +1 -0 | 82.7 % | +0 -0 |
| Rollouts | 1024 | 88.0 % | 5.1 % | 868.6 | 14.1 % | 87.9 % | +2 -1 | 88.2 % | +0 -2 |
| Heuristic | 64 | 76.7 % | 0.9 % | 61.3 | 4.1 % | 76.7 % | +0 -0 | 76.7 % | +0 -0 |
| Heuristic | 256 | 79.6 % | 3.5 % | 227.3 | 10.3 % | 79.7 % | +0 -1 | 79.6 % | +0 -0 |
| Heuristic | 1024 | 81.4 % | 6.8 % | 806.4 | 19.4 % | 81.3 % | +1 -0 | 81.4 % | +0 -0 |

No difference is significant; every p-value of the sign test is at least 0.5.

- Clamping at interior nodes: Over all settings, clamping everywhere gains 4 positions and loses 2, so by the rule it stays. The effect is tiny because exact children already report their exact values, and partial bounds rarely cross the averages.
- Bounds in sequential halving: Over all settings, pruning and freezing candidates gains none and loses 2, so by the rule halving ignores bounds in its quotas and its final comparison. The evidence is noise either way; the rule chose the simpler code.
- Budget spent on exact children: The share of visits without an evaluation reaches 19.4 %, above the 10 % of the rule, so counting evaluations was built and compared.

## Counting Evaluations

The rule for this comparison was written after the first run and before the build. Evaluation counting received `N` evaluations, and visit counting the visit budget `N / (1 - f)`, with `f` the free share measured at `N`. Under evaluation counting, an exact survivor past the last phase of halving took no more visits, which was the rule that kept a step from absorbing visits without end.

| Evaluator | `N` | Visit Budget | Optimal by Visits | Evaluations | Optimal by Evaluations | Evaluations | Evaluations Better | P-Value |
|---|---|---|---|---|---|---|---|---|
| Rollouts | 64 | 64 | 76.1 % | 64.4 | 76.2 % | 65.0 | +1 -0 | 1.000 |
| Rollouts | 256 | 269 | 81.4 % | 254.6 | 82.6 % | 256.3 | +30 -18 | 0.111 |
| Rollouts | 1024 | 1193 | 88.8 % | 995.7 | 88.3 % | 1004.8 | +58 -63 | 0.716 |
| Heuristic | 64 | 67 | 77.1 % | 63.9 | 76.4 % | 64.9 | +5 -12 | 0.143 |
| Heuristic | 256 | 286 | 80.0 % | 250.4 | 79.4 % | 253.3 | +30 -36 | 0.539 |
| Heuristic | 1024 | 1272 | 81.6 % | 970.9 | 82.9 % | 986.5 | +61 -48 | 0.250 |

Over all settings, evaluation counting gains 185 positions and loses 177, and no setting is significant, so visits stay and the variant left the code.

## Exit Gate

In each of the 6 settings, the bounds of the root and of every root action contained the solver value in all 1000 positions, including the solved ones, so no proof disagreed with the solver. Independently of the runs, the unit tests check the following:

- The bounds of every node in the graph contain the exact value, during searches at 9 empty squares, with and without keys, for both root policies, both evaluators, and packets of 1 and 4.
- Tic-tac-toe is solved from the empty board as a draw.
- Every won or lost position of tic-tac-toe is solved with a move of the right value and proof lengths by the rule.
- 30 positions with 10 empty squares are solved without a budget, with and without keys, to their solver values.

## Review

A review by a second model after the runs found faults that the experiments could not see, all fixed before the commit:

- A proven win did not prune the actions without a child, so the target gave them mass, and a reused root could play one of them.
- After statistics were reset, a frozen exact action had no visits, so tracking at the root ignored its proven value.
- When bounds froze or pruned every edge of positive prior, only edges of zero prior were left, which the improved policy never visits, and the node took nothing. Uniform priors over what is left now keep it live.
- An exact root proved the decision even when the inputs of the search excluded the action of its proof.
- The bounds of the root went unrefreshed before the stop test after `advance`, and the record showed action values outside their bounds.
- The exit gate checked only that bounds contain the solver values; it now also checks that a search that stopped solved plays an optimal move. The free share subtracts the evaluation of the root, which the table above still counts, so its shares are low by about `1 / N`.
- Under path rules, a transposition can carry a proof onto a path where its line is illegal, before any path check answers there. Games with path rules must therefore not declare a range, and the first path answer turns bounds off only as a guard.

The comparison runs preceded these fixes, which change searches only in the rare states they describe. The exit gate, run again after them on the same 1000 positions, played optimal moves at the same rates in all 6 settings, with no disagreement.

## Caveats

- Bounds rarely reach the root at these budgets, so the comparisons measure small effects of bounds below the root. With a network, searches go deeper and proofs come sooner, and the two rejected variants could matter there. Both are a few lines to restore.
- Path rules turn bounds off, so none of this covers Go under superko or the repetition rules of Shuttle; the path-dependence bit is still planned.
