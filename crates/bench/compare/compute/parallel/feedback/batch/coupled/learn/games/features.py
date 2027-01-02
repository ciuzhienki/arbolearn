"""Only the root, its history and the candidate move enter the student features."""

import math
import struct
import sys
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOARDS = HERE.parents[4] / "boards"
sys.path.insert(0, str(BOARDS))
import verify
from positions import PASS, UNIT, Q, expect, factor

HEADER = struct.Struct("<4Q")  # group, game within group, phase, legal count
ROW = struct.Struct("<2Qq2Q24d")  # action, prior, signed Q, multipliers, features


def twice(q):
    """Enclose the additional temperature with the same single rounding."""
    with localcontext(rounding=ROUND_HALF_EVEN, prec=64):
        y = (Decimal(q * 2) / Q).exp()
        a = round((y.next_minus() * UNIT).next_minus())
        b = round((y.next_plus() * UNIT).next_plus())
        expect(a == b, "unresolved β=2 multiplier")
        return a


def board_at(history):
    board = (0, 0)
    seen = {board}
    for j, move in enumerate(history):
        board = dict(verify._plays(board, bool(j % 2), seen))[move]
        seen.add(board)
    return board, seen


def near(i, j):
    return abs(i // 19 - j // 19) + abs(i % 19 - j % 19)


def radius(i):
    x, y = divmod(i, 19)
    return tuple(
        19 * (x + dx) + y + dy
        for dx in range(-2, 3)
        for dy in range(-2, 3)
        if 0 < abs(dx) + abs(dy) <= 2 and 0 <= x + dx < 19 and 0 <= y + dy < 19
    )


NEAR = tuple(radius(i) for i in range(PASS))
MASKS = tuple(sum(1 << j for j in group) for group in NEAR)


def chain(stones, point):
    if not point & stones:
        return 0
    while True:
        more = verify._adjacent(point) & stones & ~point
        if not more:
            return point
        point |= more


def actions(moves, prior, root):
    """Build all features before any successor score is visible."""
    board, seen = board_at(moves)
    turn = bool(len(moves) % 2)
    own, other = board[turn], board[not turn]
    plays = dict(verify._plays(board, turn, seen))
    endangered, _ = verify._groups(own, verify._FULL ^ (own | other))
    total = sum(prior)
    p = [weight / total for weight in prior]
    ids = sorted(i for i, value in enumerate(p) if value)
    expect(ids == [*sorted(plays), PASS], "feature mask")
    entropy = -math.fsum(p[i] * math.log(p[i]) for i in ids) / math.log(len(ids))
    order = sorted(ids, key=lambda i: (-p[i], i))
    place = {i: j for j, i in enumerate(order, 1)}
    peak = p[order[0]]
    for i in ids:
        x = [
            math.log(p[i]) / 16,
            math.sqrt(p[i]),
            math.log(place[i]) / 6,
            math.log(p[i] / peak) / 16,
            entropy,
            root / Q,
            abs(root) / Q,
            len(moves) / 215,
            int(i == PASS),
        ]
        if i != PASS:
            row, col = divmod(i, 19)
            bit = 1 << i
            after = plays[i]
            friends = chain(after[turn], bit)
            empty = verify._FULL ^ (after[0] | after[1])
            libs = (verify._adjacent(friends) & empty).bit_count()
            around = verify._adjacent(bit)
            captures = (other ^ after[not turn]).bit_count()
            x.extend(
                [
                    min(row, col, 18 - row, 18 - col) / 9,
                    min(near(i, moves[-1]), 12) / 12 if moves else 1,
                    int(bool(moves) and near(i, moves[-1]) == 1),
                    (own & around).bit_count() / 4,
                    (other & around).bit_count() / 4,
                    min(captures, 6) / 6,
                    min(endangered.get(bit, 0).bit_count(), 6) / 6 if friends else 0,
                    min(friends.bit_count(), 12) / 12,
                    min(libs, 6) / 6,
                    int(libs == 1),
                    int(not friends),
                    sum(p[j] for j in NEAR[i]),
                    (other & MASKS[i]).bit_count() / 12,
                    (own & MASKS[i]).bit_count() / 12,
                ]
            )
        else:
            x.extend([0] * 14)
        x.append(1.0)
        expect(len(x) == 24 and all(math.isfinite(v) for v in x), "feature row")
        yield i, x


def save(out, group, game, phase, moves, root, prior, answers):
    rows = list(actions(moves, prior, root))
    expect([i for i, _ in rows] == list(answers), "teacher ordering")
    out.write(HEADER.pack(group, game, phase, len(rows)))
    for i, x in rows:
        value = answers[i]
        out.write(ROW.pack(i, prior[i], value, factor(value, 1), twice(value), *x))
