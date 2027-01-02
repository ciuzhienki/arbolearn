"""Independent validation of observation streams, risk tables, and actions."""

import itertools
import json
import math
import sys
from functools import cache
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE.parent / "increment"))

import verify as v
from plan import digest, require
from policy import LIMIT, Proposal, optimize, survival

sys.path.insert(0, str(HERE))
PANELS = ("blind-a", "blind-b")
LAWS = ("U", "M")
HOSTS = {"arm": "aarch64", "x86": "x86_64"}
MODES = ("cold", "warm")
METHODS = ("full", "stop")
N = 2112
CELLS = tuple(itertools.product(LAWS, LAWS, MODES))


def seed(salt, index, law):
    return v.word(f"stop:{salt}:{index}:{law}")


def drift(key):
    return v.word(f"stop-drift:{key}")


def salts(path):
    values = json.loads(path.read_text())
    locks = json.loads((HERE / "commitments.json").read_text())
    require(set(values) == set(locks) == set(PANELS), "unexpected panels")
    used = set()
    for name, salt in values.items():
        require(
            len(salt) == 64
            and bytes.fromhex(salt).hex() == salt
            and digest(salt.encode()) == locks[name],
            "seed commitment",
        )
        for index, law in itertools.product(range(N), LAWS):
            key = seed(salt, index, law)
            used.update((key, drift(key)))
    require(len(used) == 4 * len(PANELS) * N, "seed collision")
    return values


class Stream(v.Stream):
    """Only rate draws and replacements use the chosen law."""

    def __init__(self, key, law):
        self.law = law
        super().__init__(key)

    def uniform(self):
        sample = super().uniform
        return (
            sample() if self.law == "U" else sorted([sample(), sample(), sample()])[1]
        )


def order(i):
    for offset in (0, 1, 7, 2, 6, 3, 5, 4):
        c = (offset + i) % 8
        pair = (1, 0) if (c + i // 8) % 2 else (0, 1)
        for policy in pair:
            yield c, policy


@cache
def risks(n, prior):
    """Integrate x**a (17/18-x)**b after expanding both remaining factors."""
    offset = LAWS.index(prior)
    d = n + 16 + 2 * offset
    m = 2 * d + 2
    f, c = math.factorial, math.comb
    den = 18**m * f(m)
    integral = [
        [17 ** (a + b + 1) * f(a) * f(b) * (f(m) // f(a + b + 1)) for b in range(m - a)]
        for a in range(m)
    ]
    result = [[0] * (n + 17) for _ in range(n + 17)]
    for score in range(n + 17):
        s = score + offset
        total = 0
        # Expand (1-x)**(d-s) and (x+1/18)**t with signed integer coefficients.
        weights = [
            (-1) ** i * c(d - s, i) * 18 ** (d - s - i) for i in range(d - s + 1)
        ]
        for t in range(d + 1 - offset):
            total += c(d + 1, t) * sum(
                c(t, j)
                * sum(w * integral[s + i + j][d + 1 - t] for i, w in enumerate(weights))
                for j in range(t + 1)
            )
            if t >= offset:
                top = 10_000 * (d + 1) * c(d, s) * total
                require(0 <= top <= den * 10_000, "probability out of range")
                result[t - offset][score] = (top + den - 1) // den
    return tuple(tuple(row) for row in result)


def prove(n, table):
    checked = skipped = 0
    for t, row in enumerate(table):
        for u in range(t, n + 17):
            for k in range(n + 1):
                drop = k + 16 <= u or row[k + 16] > 500
                for j in range(k + 1):
                    for h in range(17):
                        checked += 1
                        if drop:
                            skipped += 1
                            s = j + h
                            require(
                                s <= u or row[s] > 500, "feasible improvement skipped"
                            )
        require(all(x >= y for x, y in itertools.pairwise(row)), "increasing risk")
    return checked, skipped


def exhaustive():
    for prior, n in itertools.product(LAWS, (4, 16)):
        table = risks(n, prior)
        if prior == "U":
            require(
                all(
                    q == v.initial.risks()[n // 2, t, s]
                    for t, row in enumerate(table)
                    for s, q in enumerate(row)
                ),
                "integral disagrees with existing positive expansion",
            )
        yield prior, n, (n + 17) ** 2, *prove(n, table)


class Guarded(NamedTuple):
    proposed: tuple
    chosen: tuple
    mask: int
    survival: int


def protect(menus, hits, prior, current, widths, first):
    moves = []
    items = []
    a = 1 + LAWS.index(prior)
    common = math.lcm(20 + 2 * a, 32 + 2 * a)
    for m, h, play, w in zip(menus, hits, current, widths, strict=True):
        total = [m.counts[j] + k for j, k in zip(m.order[:w], h[:w], strict=True)]
        best = total.index(max(total))
        candidate = m.order[best] if first or best >= 2 else play
        moves.append(candidate)
        if play == candidate:
            items.append(Proposal(0, 0, False))
        else:
            t, s = total[m.order.index(play)], total[best]
            n = 2 * m.n
            require(s > t, "nonpositive replacement")
            items.append(
                Proposal(
                    (s - t) * common // (n + 16 + 2 * a), risks(n, prior)[t][s], True
                )
            )
    mask = optimize(items)
    q = survival(items, mask)
    require(q >= LIMIT, "violated risk limit")
    return Guarded(
        tuple(moves),
        tuple(moves[i] if mask >> i & 1 else current[i] for i in range(8)),
        mask,
        q,
    )


def shorten(menu, hits, current, prior):
    scores = [menu.counts[j] + x for j, x in zip(menu.order[:2], hits[:2], strict=True)]
    t = scores[menu.order.index(current)]
    # Test all possible payments independently of the worker's ceiling test.
    row = risks(2 * menu.n, prior)[t]
    return (
        4
        if any(
            s > max(scores) and row[s] <= 500
            for j in menu.order[2:4]
            for s in range(menu.counts[j], menu.counts[j] + 17)
        )
        else 2
    )


class Pool(NamedTuple):
    panel: str
    index: int
    labels: dict
    zero: tuple
    base: Guarded
    final: Guarded
    short: tuple
    records: tuple


def expected(panel, index, prior, raw):
    menus, hits, stable, changed = zip(*raw, strict=True)
    zero = tuple(m.order[0] for m in menus)
    base = protect(menus, hits, prior, zero, (2,) * 8, True)
    short = tuple(
        shorten(m, h, current, prior)
        for m, h, current in zip(menus, hits, base.chosen, strict=True)
    )
    records = []
    decisions = []
    for widths in ((4,) * 8, short):
        final = protect(menus, hits, prior, base.chosen, widths, False)
        fields = [str(base.mask), str(final.mask)]
        for i, w in enumerate(widths):
            parts = (
                (w - 2) // 2,
                zero[i],
                base.proposed[i],
                base.chosen[i],
                final.proposed[i],
                final.chosen[i],
                2 * w,
                1,
                2 * w,
                *hits[i][:w],
            )
            fields.append(",".join(map(str, parts)))
        records.append(fields)
        decisions.append(final)
    require(decisions[0][1:] == decisions[1][1:], "stopping changed decision")
    return Pool(
        panel,
        index,
        {"stable": stable, "drift": changed},
        zero,
        base,
        decisions[0],
        short,
        tuple(records),
    )
