# Dots and Boxes

## Why Sixteen Edges?

The [two-player rules](../../../../../../src/_testing/dots.rs) give a decision at every step. Each drawn edge closes zero, one, or two boxes. Closing any boxes scores them and keeps the turn. Otherwise the other player moves. The [earlier packet study](../coupling/protocol.md) left eight edges. Here there are 16 legal choices at the root, 15 below it, and 14 one step later. With positive priors and enough visits, the default root can admit every edge. This leaves scope for a change below the root even if all methods have identical root coverage. There are no chance nodes.

Use slot 0. Start on a three by three grid with player 0 to move. Play eight edges by taking one library word per step modulo the current number of legal edges in increasing order. Bits 0 through 11 number the horizontal edges by row, followed by bits 12 through 23 for the vertical edges by row. Use the 24-bit claimed mask alone for duplicate detection before scoring. The current scores can change the final absolute score but cannot change the relative value of two moves on the same mask. The native search key retains both scores, the mask, mover, and dimensions. Keep the normal constant-sum bounds and proofs. Report admission, completed visits, and play separately since a proof can override the original shortlist.

## Inputs and Work

[The evaluator](boxes.rs) shuffles the legal menu with the complemented play seed XOR the board key. Uniform weights are one. For the informed prior, play every possible edge on a copy. An edge closing `g > 0` boxes gets weight `1 + g`. Otherwise give it `1 / (1 + h)`, where `h` counts boxes whose third side that edge draws. This short rule can miss a profitable sacrifice. Z uses the first maximum weight in the shuffled order. It pays one row, plus 16 placements with informed priors, and no visits.

At each evaluated position average the two players' final box counts over one or four complete random continuations. Any permutation of the remaining edges is legal. Shuffle a copy of the menu for continuation `j` from zero, using the play seed XOR the board key XOR `j * 0x9e3779b97f4a7c15` modulo 2^64. Each position thus has the same first continuation across settings. If there are `m` remaining edges, each row costs `m * (copies + informed)` extra placements, counting the prior copies and actual simulated moves. The root has 16 and every later evaluator row has 1 to 15. Batch size is one. Search traversal, prediction, and readout contribute to decision time. A shared child can supply visits without another evaluation.

## Exact Scoring

Each description has form `D|seed|edges|mover|score0,score1|labels` in decimal. The last field lists all 16 legal `edge:score` pairs in edge order, separated by commas. The score is the root mover's final number of boxes from 0 to 9 after that first action and optimal continuation. It includes the starting score. The scoring phase solves once after all decisions. Each solver uses 65,536 subsets of remaining edges and 524,288 action comparisons per board. The worker reports the 16 root labels separately from that computation.

For subset `M`, Rust maximizes the future box difference for the side to move. After drawing one edge let `N` be the new subset. If it closes `g` boxes, take `g + difference(N)`. With no capture take `-difference(N)`. The empty subset has value zero. Convert the difference to boxes won using the number of open boxes.

[Python](boxes.py) independently reconstructs the draw and both direct choices. It counts open boxes for every subset and maximizes the number of boxes won, using the drop in that count for captures. Without a capture it subtracts the other player's optimal winnings from the open count. It verifies every label and the starting scores exactly. A separate small Rust test checks the difference recurrence against full game recursion, including extra turns.
