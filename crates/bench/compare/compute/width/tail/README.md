# When a Valid Leaf Proof Changes a Decision

**Neither exact method improved on random continuation in these two positions.** Adding a proof to the exact value changed a draw to a loss in A. In B it restored the win lost by using the exact value alone. The comparison isolates the effect of passing a proof to the search in these examples.

Both selected Othello positions have nine empty squares. Each search drains 64 visits under Sequential Halving with at most 16 root moves, Tracking, standardized values, uniform priors, and zero root noise. All legal root moves receive visits. None of the six runs proves the root.

| Position | Random Continuation | Exact Value Alone | Value and Proof | Leaves Solved per Exact Method |
| --- | --- | --- | --- | ---: |
| A | 57 draws (738) | 57 draws (873) | 54 loses (873) | 7 |
| B | 24 wins (749) | 50 loses (1,080) | 24 wins (1,051) | 9 |

Squares start at zero in row order. Parentheses count calls to play a move, including passes. The [replay](replay.rs) uses one random continuation per state and replaces it with a complete minimax solve whenever the move allowance guarantees completion. One version backs up the exact payoff as an ordinary prediction. The other also certifies the optimal move and length with [`resolve_exact`](../../../../../../src/search/_backup.rs). The first two solves agree in A and the first three agree in B. The next solved states or certificates differ. Supplying proofs can change later visits even with equal counts of `play` calls. The counts give no guarantee of equal elapsed time.

The [certificate](../../../../../../src/search/_requests.rs) requires a move that attains the value and the length of a continuation under optimal play. Terminals have length zero. The solver adds one for each edge, takes the first winning child, and prefers a longer line on a loss. It makes no claim to the shortest possible win. The requirement to use the longest continuation at a chance node does not arise in Othello.

A proof covers the requested state. A continuation that passes through an earlier decision with unexplored alternatives does not by itself prove that decision. For example, if the opponent can choose a different continuation, an apparent win may disappear. The [test](test_tail.py) enumerates the possible results of unexamined siblings.

After all three searches on each position, a separate [alpha-beta solver](../../../src/othello/solver.rs) checks the final choices and every solved leaf value. Starting with the reported move, the replay follows only optimal actions for both players and requires a terminal line of exactly the reported length, including passes. This verifies that such a line exists. Tied moves can yield other lengths.

## Move Allowance

Let m count the empty squares. A full board still needs two passes unless one was already played. A safe bound for an unexamined subtree is F(0) = 2 and F(m) = 1 + m (1 + F(m - 1)). The leading move allows a forced pass before any of the m placements. If we already see k legal placements, use k (1 + F(m - 1)). A second consecutive pass costs one. The bound is conservative. F(6) is 4,633 and already exceeds the entire allowance, although a short legal list may reduce the bound. The solver abandons an unfinished subtree at the limit and supplies no certificate. The replay checks cancellation one move short on a full board.

Each continuation takes at most 20 moves, including passes. Reserve that much per future visit. Allow 1,327 moves in total for the root evaluation, 64 visits, and 27 additional moves for root checks and slack. The counter includes search paths, validation that calls the game, minimax, and random continuations. Separate scoring, state copies, move generation, and search bookkeeping have no price in this counter.

These development examples were chosen after inspecting outcomes. They establish no frequency or timing advantage over a fixed cutoff or a direct solve. No default changes.

## Reproduction

From the repository root, run the independent bound checks and replay the positions without any experimental archive. Add `--check` to compile with Clippy.

```sh
q=crates/bench/compare/compute/width/tail
python3 -BS "$q/test_tail.py"
mkdir -p archives/lab
python3 -BS "$q/run.py" --work "$(mktemp -d archives/lab/tail.XXXXXXXX)"
```
