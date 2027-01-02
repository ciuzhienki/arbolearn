# Can a Different Final Move Recover the Loss?

**Keep the recorded choice.** With the same search evidence, choosing the highest Q among visited moves or the largest improved probability over all legal moves raised total regret from 11 to 18. Each alternative turned three wins into losses and a fourth into a draw. Neither improved a single outcome. The [exact CPU service](../transport/README.md) already achieved zero regret at lower median latency here.

This retrospective check uses the [transport audit](../transport/protocol.md) once per board and budget. It takes only the queued GPU batches of 32. Each row covers 64 positions. The two budgets share the same boards. No new search, fit, or blind panel enters the comparison.

## Where the Loss Occurs

Score each action by its [exact outcome](../transport/exact.md) for the mover under optimal continuation. A win gives 1, a draw 0, and a loss −1. Mixed roots have more than one possible outcome. Tied roots have several visit leaders. A miss loses at least one unit from the best outcome. A severe miss loses two.

| Empty | Visits | Mixed | Tied | Misses | Severe | Loss | Unseen | Outside Two | Runner-Up | Within Leaders |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 32 | 11 | 45 | 1 | 1 | 2 | 0 | 2 | 0 | 0 |
| 4 | 128 | 11 | 45 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 8 | 32 | 26 | 44 | 3 | 1 | 4 | 0 | 2 | 1 | 1 |
| 8 | 128 | 26 | 58 | 3 | 2 | 5 | 0 | 3 | 0 | 2 |

Take the best exact outcome among legal actions, then visited actions, then actions with at least the second largest visit count, then visit leaders, then the chosen action. Successive drops give the last four columns. Ties at the second position stay in the set. Here every legal move received visits and every top pair contained exactly two moves.

Only **3 of 11 units** could be recovered by changing the choice among visit leaders, even with perfect labels. Admitting the runner-up raises that ceiling to 4. Three roots had tied visit leaders who all fell short of optimal play. These are restrictions on the final choice. The counts cannot identify what an earlier change to [elimination](../../width/cut/README.md) would have done.

## Read the Stored Scores

The [device](../../../../../device/src/kernel/policy.rs) ranks visit leaders and returns an improved policy over legal moves. Its mode restricted to visit leaders reproduced all 256 choices. Taking maximum Q within the same leaders changed 20 moves without changing an outcome. The other columns lift that restriction. Changes count different actions and worse counts lower exact outcomes.

| Empty | Visits | Leader Q Changes | Q Changes | Mode Changes | Q Loss | Mode Loss | Q Worse | Mode Worse |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 32 | 4 | 16 | 11 | 2 | 2 | 0 | 0 |
| 4 | 128 | 8 | 23 | 12 | 0 | 0 | 0 | 0 |
| 8 | 32 | 4 | 18 | 11 | 9 | 9 | 3 | 3 |
| 8 | 128 | 4 | 13 | 7 | 7 | 7 | 1 | 1 |

Maximum Q changed 70 moves, 57 on boards with constant outcomes. The unrestricted mode changed 41, including 32 on such boards. The two rules differed on 36 moves. Neither maximum had a numerical tie. The reader breaks any tie by lowest action index.

- At board 119 the winning move 23 tied for most visits at both budgets. The recorded choice switched from 23 to the losing move 40. Both unrestricted rules lost at both budgets.
- At board 118 and 32 visits, Q replaced one losing action with another. The only win had one visit. At board 8 the only win entered the leading pair at 128 visits and the original rule took it.

The [recursive policy study](../readout/README.md) recovered candidates from probability ratios. This audit exposes Q directly. Read slot `2 * action + mover` from each [row](../../../../../device/src/results.rs). The reader checks opposite player scores, the mover in the replayed state, and the policy expectation to absolute error 2⁻²⁴. All three White roots had constant outcomes, so payoff comparisons alone could miss a reversed sign.

## What the Terminal Records Prove

Within one root and budget, merge identical oriented boards including player and pass count. Assign unseen edges [−1, 1]. Use the sign of the disc margin at a recorded terminal. For each action negate and reverse the child's interval. Maximize the two endpoints separately over legal actions. By induction these bounds contain the optimal outcome. This uses game rules and recorded edges only. The reader checks every resulting root interval against the exact labels.

| Empty | Visits | Terminal Roots | Misses There | Certified | Refuted | Fixed Moves | Q Outside |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 32 | 63 | 1 | 43 | 0 | 123 | 123 |
| 4 | 128 | 64 | 0 | 63 | 0 | 186 | 187 |
| 8 | 32 | 0 | 0 | 0 | 0 | 0 | 0 |
| 8 | 128 | 54 | 2 | 1 | 0 | 9 | 9 |

Terminal roots reached at least one terminal child somewhere in the search. For a chosen move, subtract its upper bound from the largest alternative lower bound. A positive difference refutes the choice. Reversing the bounds gives an upper bound on signed loss. An upper bound of zero or less certifies optimality. This certified 107 choices and refuted none, leaving all seven misses unresolved.

Fixed moves have a single possible outcome. Q outside counts estimates outside the bounds across all actions. Seven of the 317 fixed wins or losses had Q of zero or the wrong sign. Search averages can differ from optimal continuation even with correct terminal replies. The audit cannot recover hidden predictions, distinguish all repeated nodes, or establish a timing gain.

## Reproduce

Use Python 3.11 or later. Set `records` to the [restored](../../../../measurements/README.md) `compute-transport` records directory containing `input`, `exact`, and `audit`. The synthetic tests need no archive. Omit `--check` for totals or add `--root 119` to inspect both budgets.

```sh
d=crates/bench/compare/compute/parallel/endings
python3 -BS "$d/test_report.py"
python3 -BS "$d/report.py" --records "$records" --check
```
