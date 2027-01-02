"""Independent admission, posterior score, and protection calculations."""

import math
import sys
from decimal import ROUND_HALF_UP, Decimal, localcontext
from functools import cache
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "switch"), str(HERE.parent)]

import policy
from oracle import Stream
from plan import require

LEVELS = (2, 4, 8, 16)
RATES = (0, 25, 40, 50, 60, 75, 90, 100)
SCALE = math.lcm(*(2 * n + 18 for n in LEVELS))
FIXED = ("w2", "w4", "w8")
LOW = ("low2", "low4")
METHODS = ("zero", *FIXED, *LOW, "score", "full", "count", "random", "save", "shift")
SOURCES = ("dev", "validation")


@cache
def risks():
    # Substitute x = 17 t / 18 in the beta integrals, then integrate each nonnegative term exactly.
    entries = {}
    c, f = math.comb, math.factorial
    for m in LEVELS:
        n = 2 * m + 16
        degree = 2 * n + 2
        den = 18**degree * f(degree)
        weights = [
            [
                17 ** (a + b + 1) * f(a) * f(b) * (f(degree) // f(a + b + 1))
                for b in range(degree - a)
            ]
            for a in range(degree)
        ]
        for s in range(n + 1):
            total = 0
            for t in range(n + 1):
                total += c(n + 1, t) * sum(
                    c(n - s, i)
                    * sum(c(t, j) * weights[s + j][i + n + 1 - t] for j in range(t + 1))
                    for i in range(n - s + 1)
                )
                top = 10_000 * (n + 1) * c(n, s) * total
                entries[m, t, s] = (top + den - 1) // den
    return entries


@cache
def upper(n, leaders):
    with localcontext() as ctx:
        ctx.prec = 45
        m = Decimal(2 * n)
        p = [(x + 1) / (m + 2) for x in leaders]
        v = [16 * x * (1 - x) / ((m + 3) * (m + 18)) for x in p]
        bound = sum(
            ((p[0] - p[i]) ** 2 + v[0] + v[i]).sqrt() - (p[0] - p[i])
            for i in range(1, 4)
        )
        return int((bound * 4_500_000).to_integral_value(rounding=ROUND_HALF_UP))


class Menu(NamedTuple):
    n: int
    counts: tuple
    order: tuple
    score: int


def menu(n, counts, zero):
    require(counts[zero] == max(counts), "fallback outside tie")
    order = sorted(range(32), key=lambda i: (-counts[i], i != zero, i))
    return Menu(n, counts, tuple(order), upper(n, tuple(counts[i] for i in order[:4])))


def prefix(rows, target):
    order = sorted(range(8), key=lambda i: -rows[i].score)[:4]
    remaining = target * sum(rows[i].score for i in order)
    active = []
    for i in order:
        if remaining <= 0:
            break
        active.append(i)
        remaining -= 100 * rows[i].score
    return tuple(4 * int(i in active) for i in range(8))


def placements(rows, seed, target):
    random = list(range(8))
    Stream(seed ^ 0x9E3779B97F4A7C15).shuffle(random)
    save = prefix(rows, target)
    order = sorted(range(8), key=lambda i: rows[i].n)
    return {
        "zero": (0,) * 8,
        "w2": (2,) * 8,
        "w4": (4,) * 4 + (0,) * 4,
        "w8": (8, 8) + (0,) * 6,
        "low2": (2,) * 4 + (0,) * 4,
        "low4": (4, 4) + (0,) * 6,
        "score": prefix(rows, 100),
        "full": (4,) * 8,
        "count": tuple(4 * int(i in order[:4]) for i in range(8)),
        "random": tuple(4 * int(i in random[:4]) for i in range(8)),
        "save": save,
        "shift": (*save[1:], save[0]),
    }


def option(row, observed):
    # Only the paid observations enter the posterior.
    fallback = row.order[0]
    if not observed:
        return fallback, policy.Proposal(0, 0, False)
    options = row.order[: len(observed)]
    scores = [row.counts[i] + h for i, h in zip(options, observed, strict=True)]
    slot = scores.index(max(scores))
    if not slot:
        return fallback, policy.Proposal(0, 0, False)
    t, s = scores[0], scores[slot]
    gain = (s - t) * SCALE // (2 * row.n + 18)
    return options[slot], policy.Proposal(gain, risks()[row.n, t, s], True)


class Decision(NamedTuple):
    widths: tuple
    candidates: tuple
    actions: tuple
    mask: int
    survival: int
    ns: int
    assign: int
    guard: int


def settle(rows, widths, paid, times=(0, 0, 0)):
    candidates, items = zip(
        *(option(r, h[:w]) for r, w, h in zip(rows, widths, paid, strict=True)),
        strict=True,
    )
    mask = policy.optimize(items)
    actions = tuple(
        c if mask >> i & 1 else rows[i].order[0] for i, c in enumerate(candidates)
    )
    safe = policy.survival(items, mask)
    require(safe >= policy.LIMIT, "risk cap")
    return Decision(widths, candidates, actions, mask, safe, *times)
