"""Exact two-state certificate. The Python reference emulates the dependency tree."""

from fractions import Fraction as F
from functools import reduce
from typing import NamedTuple


class Row(NamedTuple):
    prior: F
    price: F
    x: F
    reward: tuple
    next: tuple


class Report(NamedTuple):
    executed: F
    recursive: tuple
    optimal_loss: tuple
    gap: tuple
    greedy: int | None
    probability: bool


def point(x):
    return x, x


def mix(p, v):
    return v[0] + p * (v[1] - v[0])


def translate(b, x):
    return b[0] + x, b[1] + x


def blend(q, a, b):
    lo, hi = zip(a, b, strict=True)
    return min(mix(p, lo) for p in q), max(mix(p, hi) for p in q)


def compose(early, late):
    rewards, probs = zip(*late, strict=True)
    out = []
    for r, q in early:
        lo, hi = blend(q, *rewards)
        out.append(((r[0] + lo, r[1] + hi), blend(q, *probs)))
    return tuple(out)


IDENTITY = ((point(F(0)), point(F(0))), (point(F(0)), point(F(1))))


def exclusive(maps):
    if len(maps) == 1:
        return [IDENTITY]
    pairs = [compose(a, b) for a, b in zip(maps[::2], maps[1::2])]
    if len(maps) % 2:
        pairs.append(maps[-1])
    tails = exclusive(pairs)
    out = []
    for j, tail in enumerate(tails):
        if 2 * j + 1 < len(maps):
            out.extend((compose(maps[2 * j + 1], tail), tail))
        else:
            out.append(tail)
    return out


def suffix(maps, width):
    blocks = [maps[i : i + width] for i in range(0, len(maps), width)]
    tails = exclusive([reduce(compose, b) for b in blocks])
    out = [None] * len(maps)
    for i, (block, end) in enumerate(zip(blocks, tails, strict=True)):
        for j in reversed(range(len(block))):
            end = out[i * width + j] = compose(block[j], end)
    return out


def tangent(row):
    a, t, x, _, _ = row
    beta = a * (1 - a)
    d = beta + (x - a) ** 2
    return (1 - a) * x * x / d, t * (x - a) ** 2 / d


def affine(row, tangent_mode):
    y, cost = tangent(row) if tangent_mode else (row.x, 0)
    return point(mix(y, row.reward) - cost), point(mix(y, row.next))


def defect(row, g):
    a, price, x, _, _ = row
    mu, cost = tangent(row)
    beta = a * (1 - a)
    c = (x * (1 - x) * g - price * (x - a)) / (beta + (x - a) ** 2)
    w = beta * c * c
    coeff = (2 * mu - 1) * g + price - 2 * cost
    base = max(F(0), -coeff)
    if not w:
        return point(base)
    # t (t + |coeff|) = w. Bound t first by sqrt(w), then by the largest score.
    cap = max(-mu * g, (1 - mu) * g) + cost - base
    high = min(abs(c) / 2, cap)
    low = w / (abs(coeff) + high)
    high = min(high, w / (abs(coeff) + low))
    return translate((w / (abs(coeff) + high), high), base)


def scores(row, future):
    return tuple(r + mix(p, future) for r, p in zip(row.reward, row.next, strict=True))


def corrections(row, z, j):
    q0, q1 = scores(row, z)
    hard = scores(row, j)
    q = min(row.next), max(row.next)
    return (defect(row, q1 - q0), q), (point(max(hard) - mix(row.x, hard)), q)


def decision(row, future, tolerance):
    a, price, x, r, q = row
    delta = future[1][0] - future[0][1], future[1][1] - future[0][0]
    lo, hi = sorted(r[1] - r[0] + (q[1] - q[0]) * z for z in delta)
    greedy = 1 if lo > 0 else 0 if hi <= 0 else None
    left, right = x - tolerance, x + tolerance
    ok = (left <= 0 or price * (left - a) <= lo * left * (1 - left)) and (
        right >= 1 or price * (right - a) >= hi * right * (1 - right)
    )
    return (lo, hi), greedy, ok


def audit(rows, terminal=(0, 0), width=1, tolerance=F(1, 100000)):
    """Use exact rows and terminal numbers. Inputs must describe a nonempty chain."""
    rows = [
        [
            Row(F(a), F(t), F(x), tuple(map(F, r)), tuple(map(F, q)))
            for a, t, x, r, q in pair
        ]
        for pair in rows
    ]
    terminal = tuple(map(F, terminal))
    tolerance = F(tolerance)
    if not rows or width < 1 or len(terminal) != 2 or not 0 <= tolerance < 1:
        raise ValueError("invalid boundary")
    for pair in rows:
        if len(pair) != 2 or any(
            not (
                0 < a < 1
                and t > 0
                and 0 <= x <= 1
                and len(r) == len(q) == 2
                and 0 <= min(q) <= max(q) <= 1
            )
            for a, t, x, r, q in pair
        ):
            raise ValueError("invalid model")

    def fixed(tangent_mode):
        maps = [tuple(affine(row, tangent_mode) for row in pair) for pair in rows]
        return [
            tuple(r[0] + mix(q[0], terminal) for r, q in m) for m in suffix(maps, width)
        ] + [terminal]

    j, z = fixed(False), fixed(True)
    local = [
        tuple(zip(*(corrections(row, z[i + 1], j[i + 1]) for row in pair), strict=True))
        for i, pair in enumerate(rows)
    ]
    raw, hard = (suffix([pair[k] for pair in local], width) for k in range(2))
    values = [
        tuple(translate(raw[i][s][0], z[i][s]) for s in range(2))
        for i in range(len(rows))
    ]
    values.append(tuple(map(point, terminal)))
    return [
        tuple(
            Report(
                j[i][s],
                values[i][s],
                hard[i][s][0],
                *decision(row, values[i + 1], tolerance),
            )
            for s, row in enumerate(pair)
        )
        for i, pair in enumerate(rows)
    ]
