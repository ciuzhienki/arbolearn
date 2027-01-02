"""Independent game rules and exact continuation payoffs in physical units."""

from functools import cache
from itertools import product
from operator import itemgetter
from typing import NamedTuple


def ray(i, dr, dc):
    r, c = divmod(i, 6)
    while 0 <= (r := r + dr) < 6 and 0 <= (c := c + dc) < 6:
        yield r * 6 + c


RAYS = [
    [tuple(ray(i, dr, dc)) for dr, dc in product((-1, 0, 1), repeat=2) if dr or dc]
    for i in range(36)
]
START = bytes(14) + bytes([1, 4]) + bytes(4) + bytes([3, 2]) + bytes(14)


def legal(board, mover):
    """All captures when possible, otherwise all placements touching a piece."""
    captures, touching = {}, {}
    for a, v in enumerate(board):
        if v:
            continue
        flips = []
        for line in RAYS[a]:
            for i, pos in enumerate(line):
                if not board[pos]:
                    break
                touching[a] = ()
                if board[pos] == mover + 1:
                    flips.extend(line[:i])
                    break
        if flips:
            captures[a] = flips
    return captures or touching


def move(board, mover, action, flips):
    x = bytearray(board)
    for pos in (action, *flips):
        x[pos] = mover + 1
    return bytes(x)


def replay(data):
    board = START
    for i, a in enumerate(bytes.fromhex(data)):
        board = move(board, i % 3, a, legal(board, i % 3)[a])
    if board.count(0) != 8:
        raise ValueError("wrong opening length")
    return board


class Labels(NamedTuple):
    first: tuple
    last: tuple
    reachable: frozenset


def fixed(x):
    return Labels(x, x, frozenset([x]))


def choose(mover, options):
    # Every alternative can independently attain its minimum at an information history.
    at = itemgetter(mover)
    threshold = max(min(map(at, v.reachable)) for v in options)
    return Labels(
        max((v.first for v in options), key=at),
        max((v.last for v in reversed(options)), key=at),
        frozenset(x for v in options for x in v.reachable if at(x) >= threshold),
    )


def solve(data):
    """Return the payoff width, first direct move per prior, and continuation labels."""
    if "," in data:
        pie, rounds, k = map(int, data.split(","))
        continuation = fixed((0, 0))
        for r in reversed(range(rounds)):
            # Powers of two in the denominator and small integer numerators are exact.
            d = k**r / 64**r
            replies = {
                a: choose(1 - r % 2, [fixed((d * a, d * (pie - a))), continuation])
                for a in range(pie + 1)
            }
            continuation = choose(r % 2, list(replies.values()))
        return pie, (tuple(replies), tuple(reversed(replies))), replies

    @cache
    def visit(board, mover):
        if 0 not in board:
            return fixed(tuple(board.count(c) for c in (1, 2, 3)))
        return choose(
            mover,
            [
                visit(move(board, mover, a, flips), (mover + 1) % 3)
                for a, flips in legal(board, mover).items()
            ],
        )

    board = replay(data)
    children = {a: move(board, 0, a, flips) for a, flips in legal(board, 0).items()}
    direct = (
        tuple(children),
        tuple(sorted(children, key=lambda a: -children[a].count(1))),
    )
    scores = {a: visit(child, 1) for a, child in children.items()}
    visit.cache_clear()
    return 36, direct, scores
