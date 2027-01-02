# Two Failures of a Search Check

A limited check can rule out changing a win to a loss without preserving the value of a decision. These are deliberately chosen development examples. They establish no frequency, change in mean payoff, or timing advantage.

The [program](counterexamples.rs) uses the same board draws and one random continuation per state as the [schedule comparison](../schedule/README.md). It plans 1.5B visits with Sequential Halving, at most 16 root candidates, Tracking, standardized values, and zero root noise. The baseline reads a move at B under that same schedule. It can already differ from declaring a budget of B. Then the graph continues to its limit. The replay checks the [root policy](../../../src/othello/policy.rs), actual visit counts, and inclusion of both moves at each readout.

When the proposal changes, allow it if it cannot lose **or** the original move cannot win under perfect continuation. Neither fact is already proved by the search bounds in these examples. Give the first recursive check at most 16B legal steps. If it proves the proposal cannot lose, accept immediately. If it proves a loss or runs out of steps, give the second check the balance of 32B steps. Accept only if this second check proves the original cannot win. The [Othello rules](../../../src/othello/board.rs) list each pass as its own move. A full board still takes two consecutive passes to terminate.

Square numbers start at zero and increase across each row, using eight columns on Othello and five on Hex.

| Task | B | Original | Proposal | Decision after Check |
| --- | ---: | --- | --- | --- |
| Othello | 64 | 15 wins | 3 draws | Accepts the draw |
| Hex | 32 | 2 loses | 21 wins | Retains the loss |

The guard rules out a win turning into a loss. In games with draws it can still accept **a win turning into a draw or a draw turning into a loss**. The Othello example shows the first decline. For the second, even a proven losing proposal passes if the second check proves the original move can only draw at best. The [payoff test](test_afford.py) enumerates both possibilities, allowing either check to run out of steps. Hex has no draws, but an unfinished check can discard a real improvement. Full solvers independently score the moves after the decisions.

## What a Complete Hex Solve Costs

Both examples have nine empty squares. In Hex a stone never moves, ownership never changes, and players alternate without passing. Encode just the original empty squares, with one base-three digit each. The table needs 19,683 slots. At depth k, choose k of the nine squares, then choose which floor(k/2) of them the second mover owns. Each such state has at most 9 minus k outgoing edges. Summing over depths gives **19,107 transitions** even when counting repeated arrivals. The bound assumes each state is expanded at most once and no entry is evicted.

The independent [counting test](test_afford.py) enumerates these transitions. The direct solver for the Hex example memoizes an exact Boolean result per state. It uses the earlier [connectivity test](../schedule/hex_check.rs) on completed boards since every existing connection survives all later placements. That shortcut establishes the winner. It does not give the length of a proof in the original game. Trying squares in ascending order, the first winning move is 21 after 9,347 transition checks.

At B = 32 the Hex guard can spend at most 1,024 legal steps across both checks. The direct solve exceeds that count even before allowing for the worst case of 19,107 transitions. A transition in the direct solver and a legal step in the recursive check use different operations. These counts cannot tell us which is faster. Othello flips earlier discs and can require two consecutive passes, so the Hex encoding cannot certify its cost.

A transition cap does not pay for all elapsed work. Initializing the table, copying states, checking connections, generating moves, and releasing search storage contribute to time. Compare a specialized direct solve with extra search before treating unused search visits as a reason to verify. The development timings have no independent archive and are excluded from the conclusions.

## Reproduction

From the repository root, the first command runs with just Python. The second builds both examples with the current library offline and asserts every listed decision, payoff, and Hex transition count. Add `--check` to compile with Clippy.

```sh
q=crates/bench/compare/compute/width/afford
python3 -BS "$q/test_afford.py"
mkdir -p archives/lab
python3 -BS "$q/run.py" --work "$(mktemp -d archives/lab/afford.XXXXXXXX)"
```
