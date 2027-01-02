"""Exact binary preference under ideal fair independent proposals and trials."""

import csv
import sys
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from math import comb

HALF = F(1, 2)


def binomial(n):
    for hits in range(n + 1):
        yield hits, F(comb(n, hits), 1 << n)


def status(n, hits):
    # Marginal probability of a risky slot strictly below or equal to 6.
    # Each remaining slot is either safe or a strictly better risky draw.
    return HALF * (10 * hits < 6 * n), HALF * (10 * hits == 6 * n)


def independent(n):
    return tuple(sum(prob * status(n, x)[j] for x, prob in binomial(n)) for j in (0, 1))


@cache
def value(slots):
    # Omit paths with a risky score above six. A safe winner is then impossible.
    # Track safe and tied-risky counts and whether the first maximum is safe.
    states = {(0, 0, False): F(1)}
    for low, tied in slots:
        next_states = defaultdict(F)
        for (s, t, first), mass in states.items():
            next_states[s + 1, t, first or s + t == 0] += mass * HALF
            if tied:
                next_states[s, t + 1, first] += mass * tied
            if low:
                next_states[s, t, first] += mass * low
        states = next_states
    safe = sum(mass for (_, _, first), mass in states.items() if first)
    uniform = sum(mass * F(s, s + t) for (s, t, _), mass in states.items() if s)
    return 5 + safe, 5 + uniform


def conditionals(mode, k):
    if mode == "Sequential":
        yield F(1), independent(k), independent(k + 1)
    else:
        for x, p in binomial(k):
            for last in (0, 1):
                yield p * HALF, status(k, x), status(k + 1, x + last)


def scores(mode, k, r):
    prefix = r or 8
    total = [F(0)] * 5
    for p, old, new in conditionals(mode, k):
        base = (old,) * 8
        current = (new,) * r + (old,) * (8 - r)
        m, g = value(current)
        row = (
            value(base)[0],
            value(base[:prefix])[0],
            m,
            value(current[:prefix])[0],
            g,
        )
        total = [x + p * y for x, y in zip(total, row)]
    c, b, m, v, g = total
    if r in (0, 8):
        assert c == b and m == v
    if r == 1:
        assert v == b == F(11, 2)
    if mode == "Shared" and k == 4 and r == 8:
        assert m == v == g and v - c == -F(127, 4096)
    if k == 16 or r == 0:
        assert g == m
    return c, b, m, v, g


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["mode", "k", "r", "C", "P", "M", "V", "G", "V-C", "V-M", "M-C"])
    for mode in ("Sequential", "Shared"):
        for k in (4, 16):
            for r in (0, 1, 4, 7, 8):
                c, p, m, v, g = scores(mode, k, r)
                out.writerow(
                    [
                        mode,
                        k,
                        r,
                        *[
                            f"{float(x):.9f}"
                            for x in (c, p, m, v, g, v - c, v - m, m - c)
                        ],
                    ]
                )
