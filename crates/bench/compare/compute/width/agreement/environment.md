# Decisions and Reference Values

[The worker](panels.rs) builds each problem once from the unit seed in the [protocol](protocol.md). It receives a separate common search seed per start. The worker scores every legal first action after measuring the decisions. The reported return fixes that action and assumes optimal continuation. This measures one decision, with no claim about a policy playing an entire episode.

## Othello

Use slot 0. Start from the standard position and draw a library random word at every ply, including passes. Take the word modulo the number of legal moves in increasing square order. Stop with 12 empty squares. If the game ended early or fewer than two placements are legal, restart on the same stream. This rule precedes scoring. Each accepted root has 2 to 12 actions, with bit `8 * row + column` for zero-based coordinates. Pass 64 can occur along a path. It cannot occur at the root.

Uniform weights give equal support. For the informed prior, play each placement once on a copy. If there are `m` replies including `c` corners, give a corner move weight `4 / (1 + m + 3c)` and other placements weight `1 / (1 + m + 3c)`. A forced pass has unit weight. The leaf value is Black's win, draw, or loss averaged over one or four uniform continuations. Include both final passes in the work. The first continuation is shared. For copy `j` starting at zero, XOR the search seed with `j * 0x9e3779b97f4a7c15` modulo 2^64 and with the low half of the board key. XOR the first random word from this seed with the high half to seed the continuation. This fixes the same samples at each position across all methods.

The description is `G|seed|path|own|opp|scores`. The path lists decimal moves separated by commas. The two 16-digit hexadecimal masks identify the mover's discs and the opponent's discs in that order. Check for duplicates on this ordered pair. Each comma-separated `action:value` gives the mover's exact minimax result, +1 for a win, 0 for a draw, and -1 for a loss. The worker solves each legal action with the [shared solver](../../../src/othello/solver.rs).

## Storage Under a Tariff Change

Use a finite model with six decisions at times 0 through 5. Slot `2e + z` sets initial charge `e` from 0 through 3 and observed quote state `z` to 0 for low or 1 for high. The same eight offsets identify states within each period. Action bits 0, 1, and 2 mean wait, store one unit, and release one unit. Their changes `d` are 0, +1, and -1. Keep only actions with `0 <= e + d <= 3`.

The description is `S|seed|slot|change,shift,shock,old,new|scores`. Generate these five parameters from successive unit words `w`, one word per line.

~~~text
change = 2 + w % 3
shift  = 6 * (w % 2) - 3
shock  = 1 + w % 2
old    = 12 + w % 4
new    = 1 + w % 4
~~~

The quote is `(8 + shift * I[t >= change] + (2z - 1) * shock) / 16`. A transition keeps `z` with probability `old / 16` if `t + 1 < change`, otherwise `new / 16`. The other outcome flips it. There is no sampled future price path. The model exposes both possibilities and their probabilities. A future realized shock is never an input. This is a diagnostic with known dynamics. Different seeds may give identical parameters among the 192 possible tuples.

Each unit traded costs 1/32. Immediate net cash is `-d * quote - abs(d) / 32`. Discount by 7/8 per period. At time 6 automatically sell all remaining units at the final quote less the fee. The worker adds this discounted sale to the time 5 reward, once per possible outcome. Scores give the expected discounted net cash for each initial action in price units. Prices lie in [3/16, 13/16]. A conservative bound on the absolute return is `(27/32) * sum(g^t, t=0..5) + (75/32) * g^6 < 5`, with `g = 7/8`.

The informed prior and richer critic share a deliberately stale forecast. Assume the initial tariff and old persistence forever, plan two periods ahead or one if only one remains, and liquidate. The prior weight is one plus the number of strictly worse legal actions under this forecast. The richer critic takes its maximum. The other choices give uniform weights or zero decision values. The forecast sees charge, current high or low state, shock size, and old persistence. It uses neither the tariff change nor the exact scores. The library compiles actual chance expectations from the supplied critic and true one-step rewards in every model. Consequently even a zero decision critic can convey useful immediate rewards.

## Accounting and Independent Checks

Setup includes drawing a board or building the market graph, the two-period forecast (40 action values and 80 outcomes), and four finite models. Each model has 56 states including eight terminals and 120 chance nodes. When a graph is available, backward induction can directly solve all eight starts in one pass over 120 action values and 240 outcomes. This is a strong deployable control and supplies the independent scoring target for search. The measured solve starts with the graph already built. It excludes forecast and model construction, which a direct solver can omit. Game solve counts root labels only. The two solve counts measure different work.

Z reads the largest prior, breaking ties by a shuffle on the complemented search seed. Storage search uses the same root order. Game search retains the library's normal move order. Z pays for one initial row and any informed placement copies, skips continuations, and has zero visits, peak, and masks. Each other method counts the initial prediction and every further evaluator or model row. Batch size one makes the number of such calls equal to rows. Visits are completed root crossings, peak is the largest count for one root edge, admitted marks initial halving candidates, and tried marks edges with a completed visit. Moves count all extra prior placements and continuation plies. Tree traversal is included in decision time. The model uses no extra simulated game moves.

[Independent checks](panels.py) regenerate the path with a bordered array and verify each legal move and outcome with the [second solver](../endgame/oracle.rs). A temporary build changes only its root range and output flushing. The client closes the persistent process on completion or error. For storage, regenerate the parameters, carry the liquidation value as a terminal asset, and solve with exact rational arithmetic. All original action values are dyadic with denominator dividing 2^47 and magnitude below five. Check the serialized binary64 values exactly. A seed, origin, or score mismatch blocks the panel under the [failure rules](protocol.md).
