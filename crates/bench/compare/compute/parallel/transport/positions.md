# Two Othello Endgames

Each [panel](boards.py) has 128 roots in a fixed order. Rows 0 through 63 have four empty squares and rows 64 through 127 have eight. Each group starts fresh games from the standard 8 by 8 opening. The two groups use independent random streams. The sampler never consults predictions or solved outcomes. Positions with equal outcomes for all actions remain eligible, including forced losses.

## Replay the Openings

Pass a key as 64 lowercase hexadecimal digits to `positions(key)`. Decode it into 32 bytes. Within each group, start the attempt counter at zero. Each attempt has a fresh byte stream made by concatenating SHA-256 digests in increasing block order, starting at block zero. Hash the following fields in order without additional separators.

| Field | Encoding |
| --- | --- |
| Domain | ASCII `arbolearn/transport/opening-v1` followed by one zero byte |
| Key | 32 decoded bytes |
| Target empty squares | Single byte (4 or 8) |
| Attempt | Unsigned 64-bit integer, big-endian |
| Block | Unsigned 64-bit integer, big-endian |

Black starts with squares 28 and 35. White starts with 27 and 36. Number squares in row-major order from zero. At each turn, list all legal placements in increasing order. For a list of length `n > 0`, read bytes until a byte `x` is less than `256 - (256 mod n)`. Take entry `x mod n` counting from zero. Even a single placement consumes a byte. A forced pass consumes none. Every move exchanges the two players. A placement clears the consecutive pass count. A full board, elimination of one side, or two successive passes ends play.

Stop immediately after a placement reaches the requested number of empty squares. Discard an attempt that ends early or lacks two legal placements at the root. The first 64 attempts passing these checks and the separation check below form the group in attempt order. Increment the attempt counter after every game, including each rejection.

## Separate Observations

For each root and every direct child, take the smallest integer pair of mover and opponent bitboards across the eight square symmetries. Both bitboards use the same transformation. Ignore absolute color and pass count. Reject the whole game if an observation repeats within that family or intersects an earlier accepted family. Call `observations(boards)` on concatenated panels to detect any overlap across keys.

The [frozen fit](../endplay/training/README.md#regenerate-the-positions) used policy roots at 14 empty squares and child examples at 13. Its development roots and children have the same counts. This panel's roots and children have 4, 3, 8, or 7 empty squares. Symmetry preserves occupancy, so none can coincide with those training or development observations. The comparison concerns the states at these depths. The sampler does not test earlier states in those opening histories for overlap.

## Inputs and Verification

`encode(boards)` emits one ASCII row per root in generator order. Each row contains four unsigned decimal integers with single spaces and a final LF. The fields are the mover's bitboard, the opponent's bitboard, the player ID (Black 0, White 1), and zero consecutive passes. Bit `i` represents square `i`. These rows contain no labels.

Check every action outside the measured worker. `legal(board)` returns the legal slot set, including 64 for a forced pass. `wdl(board)` returns a dictionary from every legal slot to the optimal outcome for the mover, with win +1, draw 0, and loss -1. It accepts at most eight empty squares. For each action, scan the eight rays, play the move, and negate the next player's result. At a terminal compare disc counts. At a decision maximize over children and stop early only on a proven win. The cache stores exact values. This check is independent of the [Rust solver](../../../src/othello/solver.rs). A pass still changes the sign.

## Public Example

From the repository root, run the [tests](test_boards.py) with Python 3.11 or later. The all-zero key is a public fixture. Its 128 boards and 545 action labels were also checked with a separate array replay and exhaustive minimax.

```sh
dir=crates/bench/compare/compute/parallel/transport
python3 -B "$dir/test_boards.py"
printf '%064d\n' 0 | python3 -B "$dir/boards.py" | sha256sum
```

The expected digest of the worker input is `e8401601cdf630e50de6d712deb7cb42792363c5d64bbddf627f525b4fb6510b`.
