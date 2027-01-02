"""Reconstruct continuations by grouping paths and solving the linear normal equations."""

import math
from fractions import Fraction
from functools import cache

from world import TERMINAL, expand, integral, layout, rate, require


@cache
def projection(gap):
    # Form the left inverse with rational Gaussian elimination.
    x = [(1, z, j) for z in range(1, 5) if not gap or z != 2 for j in range(2)]
    a = [
        [Fraction(sum(b[i] * b[j] for b in x)) for i in range(3)]
        + [Fraction(b[j]) for b in x]
        for j in range(3)
    ]
    for i in range(3):
        d = a[i][i]
        require(d != 0, "singular design")
        a[i] = [s / d for s in a[i]]
        for k in range(3):
            if k != i:
                a[k] = [v - a[k][i] * p for v, p in zip(a[k], a[i], strict=True)]
    result = []
    for z in range(1, 5):
        for j in range(2):
            w = [row[0] + z * row[1] + j * row[2] for row in zip(*a, strict=True)][3:]
            den = math.lcm(*(v.denominator for v in w))
            result.append(([int(q * den) for q in w], den))
    return result


def mixture(family, high, n, gap):
    if family == "L":
        clipped = 0
        values = []
        for w, den in projection(gap):
            y = sum(k * v for k, v in zip(w, high, strict=True))
            bound = n * den
            clipped += int(not 0 <= y <= bound)
            values.append(max(0, min(y, bound)) / bound)
        return values, clipped
    if family == "X":
        return [sum(high) / (n * len(high))] * 4, 0
    require(not gap, "no frequency extrapolation")
    if family == "B":
        return [
            (a + b) / (2 * n) for a, b in zip(high[::2], high[1::2], strict=True)
        ], 0
    require(family == "T", "unknown mixture")
    return [p / n for p in high], 0


def analytic(method, gap, counts, n):
    future = TERMINAL
    out = []
    clipped = 0
    for t in range(6, -1, -1):
        freq, clips = mixture(method, counts[t], n, gap)
        clipped += clips
        v = []
        for (b, _, _), p in zip(layout(len(freq) * 7), freq, strict=True):
            left, right = future[2 * b - 2 : 2 * b]
            v.append((1 - p) * integral(left, 0, left) + p * integral(right, 1, right))
        out = v + out
        future = expand(v)
    return out, clipped


def population(task, method):
    cells = {
        t: [int(64 * rate(task, t, z, j)) for z in range(1, 5) for j in (0, 1)]
        for t in range(7)
    }
    return analytic(method, False, cells, 64)[0]


def frequencies(rows):
    return {
        t: [sum(y >= 0.5 for y in group) for (s, _, _), group in rows.items() if s == t]
        for t in range(7)
    }


def raw(method, gap, rows):
    require(method in ("EJ" if gap else "DFWE"), "undefined estimate")
    m = {"D": 14, "F": 8}.get(method, 4)
    future = TERMINAL
    out = []
    for t in range(6, -1, -1):
        stage = [float("nan")] * m
        for i, (z, j, a) in enumerate(layout(m * 7)):
            if method == "J" and z == 2:
                continue
            if method == "E":
                draws = [y for (date, _, _), v in rows.items() if t == date for y in v]
            elif j is None:
                draws = rows[t, z, 0] + rows[t, z, 1]
            elif a is not None and z < 4:
                draws = rows[t, z, j][a::2]
            else:
                draws = rows[t, z, j]
            low, high = future[2 * z - 2 : 2 * z]
            value = 0.0
            for y in draws:
                r, s = high if y >= 0.5 else low
                value += max(r, s + y / 4)
            stage[i] = value / len(draws)
        if method == "J":
            stage[1] = (stage[0] + stage[2]) / 2
        require(all(map(math.isfinite, stage)), "incomplete stage")
        out = stage + out
        future = expand(stage)
    return out
