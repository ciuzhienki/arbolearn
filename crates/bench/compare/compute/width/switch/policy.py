"""Exact integer posterior probabilities and reference switching decisions."""

import math
import sys
from functools import cache
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "ties")]

from oracle import Stream
from plan import require

UNIT = 10_000
FULL = UNIT**8
LEVEL = 5
LIMIT = FULL * (100 - LEVEL) // 100
EQUAL = 63
CAPS = (0, 25, 50, 63, 75, 100, 125, 150, 175, 200, 250, 300, 400, 500)
PRICES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60, 80, 100, 1_000_000)


@cache
def rates():
    # Expand the integer beta survival function after substituting x = 17 t / 18.
    # All terms are positive. Integrate powers of t and 1 - t by factorials before rounding upward to a basis point.
    f = math.factorial
    c = math.comb
    entries = {}
    for n in (32, 48):
        degree = 50 + n
        denominator = 18**degree * f(degree)
        beta = [
            [
                17 ** (x + y + 1) * f(x) * f(y) * (f(degree) // f(x + y + 1))
                for y in range(degree - x)
            ]
            for x in range(degree)
        ]
        for s in range(49):
            cumulative = 0
            for k in range(n + 1):
                part = sum(
                    c(48 - s, i)
                    * sum(c(k, j) * beta[s + j][i + n + 1 - k] for j in range(k + 1))
                    for i in range(49 - s)
                )
                cumulative += c(n + 1, k) * part
                numerator = UNIT * 49 * c(48, s) * cumulative
                entries[n, k, s] = (numerator + denominator - 1) // denominator
    return entries


class Proposal(NamedTuple):
    gain: int
    risk: int
    changed: bool


def evidence(counts, observed, fallback, alternative):
    # A proposal only receives evidence on the paid prefix, never the third draw on omitted offers.
    require(len(counts) == 32 and len(observed) in (4, 8), "evidence layout")
    order = sorted(range(32), key=lambda i: -counts[i])
    hits = dict(zip(order[: len(observed)], observed, strict=True))
    winner = max(hits, key=lambda i: counts[i] + hits[i])
    require(
        winner == alternative and counts[fallback] == max(counts),
        "inconsistent proposal",
    )
    if winner == fallback:
        return Proposal(0, 0, False)
    s = counts[winner] + hits[winner]
    t = counts[fallback] + hits.get(fallback, 0)
    n = 48 if fallback in hits else 32
    gain = 17 * (1 + s) - (850 // (n + 2)) * (1 + t)
    return Proposal(gain, rates()[n, t, s], True)


def mask(indices):
    return sum(1 << i for i in indices)


def survival(items, chosen):
    return math.prod(
        UNIT - x.risk if chosen >> i & 1 else UNIT for i, x in enumerate(items)
    )


def fixed(items, family, k):
    return mask(
        i
        for i, x in enumerate(items)
        if x.gain > 0
        and (x.risk <= k if family == "cap" else 9 * x.gain * UNIT >= 850 * k * x.risk)
    )


def optimize(items, limit=LIMIT):
    # Before inclusion number j, at least 9 - j factors of UNIT remain intact. Each integer division is exact.
    partial = [(0, FULL, 0)]
    for i, x in enumerate(items):
        if x.gain <= 0:
            continue
        partial.extend(
            [
                (gain + x.gain, q, neg - (1 << i))
                for gain, p, neg in partial
                if (q := p * (UNIT - x.risk) // UNIT) >= limit
            ]
        )
    return -max(partial)[2]


def policies(items, cap, price, seed):
    positive = [i for i, x in enumerate(items) if x.gain > 0]
    greedy = 0
    for i in sorted(positive, key=lambda i: (items[i].risk, -items[i].gain)):
        trial = greedy | (1 << i)
        if survival(items, trial) < LIMIT:
            break
        greedy = trial
    shared = optimize(items)
    Stream(seed ^ 0x94D049BB133111EB).shuffle(positive)
    return {
        "zero": 0,
        "search": mask(i for i, x in enumerate(items) if x.changed),
        "positive": mask(positive),
        "equal": fixed(items, "cap", EQUAL),
        "cap": fixed(items, "cap", cap),
        "price": fixed(items, "price", price),
        "greedy": greedy,
        "shared": shared,
        "random": mask(positive[: shared.bit_count()]),
    }
