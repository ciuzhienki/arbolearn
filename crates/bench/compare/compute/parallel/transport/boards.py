"""Deterministic Othello positions and an independent exact WDL check."""

import hashlib
import re
import sys
from functools import lru_cache
from itertools import count, product

Board = tuple[int, int, int, int]
START = ((1 << 28) | (1 << 35), (1 << 27) | (1 << 36), 0, 0)
PASS = 64
FULL = (1 << 64) - 1
DOMAIN = b"arbolearn/transport/opening-v1\0"


def _ray(square, dy, dx):
    y, x = divmod(square, 8)
    while 0 <= (y := y + dy) < 8 and 0 <= (x := x + dx) < 8:
        yield 1 << (8 * y + x)


RAYS = [
    [tuple(_ray(i, dy, dx)) for dy, dx in product((-1, 0, 1), repeat=2) if dy or dx]
    for i in range(64)
]


def _check(board):
    own, opp, player, passes = board
    if not (
        all(type(n) is int for n in board)
        and 0 <= own <= FULL
        and 0 <= opp <= FULL
        and not own & opp
        and player in (0, 1)
        and passes in (0, 1, 2)
    ):
        raise ValueError("invalid mover-relative board")


def _next(board):
    """Scan scalar rays in increasing square order. Exchange roles on every edge."""
    own, opp, player, passes = board
    empty = FULL ^ (own | opp)
    if not empty or not own or not opp or passes == 2:
        return {}
    children = {}
    while empty:
        bit = empty & -empty
        empty ^= bit
        square = bit.bit_length() - 1
        flips = 0
        for ray in RAYS[square]:
            line = 0
            for at in ray:
                if opp & at:
                    line |= at
                else:
                    if own & at:
                        flips |= line
                    break
        if flips:
            children[square] = (opp ^ flips, own | flips | bit, 1 - player, 0)
    return children or {PASS: (opp, own, 1 - player, passes + 1)}


def legal(board: Board) -> set[int]:
    _check(board)
    return set(_next(board))


# Mirror each rank in place. Reversing byte order reflects whole ranks.
MIRROR = bytes(int(f"{i:08b}"[::-1], 2) for i in range(256))


def _images(bits):
    rows = bits.to_bytes(8, "little")
    columns = bytes(
        sum((row >> c & 1) << r for r, row in enumerate(rows)) for c in range(8)
    )
    for grid in (rows, columns):
        for data in (grid, grid.translate(MIRROR)):
            yield int.from_bytes(data, "little")
            yield int.from_bytes(data, "big")


def _canonical(board):
    return min(zip(_images(board[0]), _images(board[1]), strict=True))


def _keys(root):
    children = _next(root)
    if root[3] or len(children) < 2:
        return set()
    keys = {_canonical(root), *map(_canonical, children.values())}
    return keys if len(keys) == 1 + len(children) else set()


def observations(boards) -> set[tuple[int, int]]:
    """Verify separation across one or more concatenated panels."""
    seen = set()
    for board in boards:
        _check(board)
        keys = _keys(board)
        if not keys or not keys.isdisjoint(seen):
            raise ValueError("unsuitable root or repeated D4 observation")
        seen.update(keys)
    return seen


def _stream(key, empties, attempt):
    prefix = DOMAIN + key + bytes([empties]) + attempt.to_bytes(8, "big")
    for block in count():
        yield from hashlib.sha256(prefix + block.to_bytes(8, "big")).digest()


def _choose(stream, n):
    limit = 256 - 256 % n
    while (word := next(stream)) >= limit:
        pass
    return word % n


def _opening(empties, stream):
    board = START
    left = 60
    while left > empties:
        options = _next(board)
        if not options:
            return None
        if PASS in options:
            board = options[PASS]
        else:
            board = tuple(options.values())[_choose(stream, len(options))]
            left -= 1
    return board


def positions(key: str) -> list[Board]:
    """First 64 four-empty roots, then 64 eight-empty roots. No solver calls."""
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("expected 64 lowercase hexadecimal digits")
    seed = bytes.fromhex(key)
    result, seen = [], set()
    for empties in (4, 8):
        start = len(result)
        for attempt in count():
            root = _opening(empties, _stream(seed, empties, attempt))
            if root is None:
                continue
            keys = _keys(root)
            if keys and keys.isdisjoint(seen):
                seen.update(keys)
                result.append(root)
                if len(result) == start + 64:
                    break
    return result


def encode(boards) -> bytes:
    rows = []
    for board in boards:
        _check(board)
        rows.append(" ".join(map(str, board)) + "\n")
    return "".join(rows).encode("ascii")


@lru_cache(maxsize=32768)
def _value(board):
    children = _next(board)
    if not children:
        delta = board[0].bit_count() - board[1].bit_count()
        return (delta > 0) - (delta < 0)
    best = -1
    for child in children.values():
        best = max(best, -_value(child))
        if best == 1:
            break
    return best


def wdl(board: Board) -> dict[int, int]:
    """Exact optimal-continuation outcomes for every legal action of the mover."""
    _check(board)
    if (board[0] | board[1]).bit_count() < 56:
        raise ValueError("the offline solver accepts at most eight empty squares")
    return {move: -_value(child) for move, child in _next(board).items()}


if __name__ == "__main__":
    key = sys.stdin.buffer.read().removesuffix(b"\n").decode("ascii")
    sys.stdout.buffer.write(encode(positions(key)))
