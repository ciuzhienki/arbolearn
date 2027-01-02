"""Recompute the observations, gain tables, and protected actions independently."""

import csv
import gzip
import json
import math
import sys
from functools import cache
from itertools import combinations_with_replacement, product
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PREVIOUS_PATH = sys.path.copy()
sys.path[:0] = [str(HERE.parent / "switch"), str(HERE.parent)]

import policy
from oracle import Stream
from plan import digest, require

sys.path[:] = PREVIOUS_PATH

LEVELS = (2, 3, 4, 5, 6, 8, 12, 16)
SCALE = math.lcm(*(n + 18 for n in LEVELS))
COUNTS = {"dev": 192, "validation": 192, "blind-a": 2112, "blind-b": 2112}
BLIND = ("blind-a", "blind-b")
CELLS = tuple(product(("independent", "overlap"), (16, 32)))
FIXED = ("w2", "w4", "w8")
METHODS = ("zero", *FIXED, "nominal", "count", "gain", "shift")
LABELS = ("stable", "drift")


def first_word(s):
    return int(digest(s.encode())[:16], 16)


def jobs(salts, panel):
    for i in range(COUNTS[panel]):
        yield panel, i, first_word(f"dependence:{salts[panel]}:{i}")


def check_seeds(path):
    salts = json.loads(path.read_text())
    expected = json.loads((HERE / "commitments.json").read_text())
    require(
        set(salts) == set(expected) == set(COUNTS) and len(set(salts.values())) == 4,
        "panel salts",
    )
    seeds = set()
    for p, s in salts.items():
        require(
            len(s) == 64
            and bytes.fromhex(s).hex() == s
            and digest(s.encode()) == expected[p],
            "seed commitment",
        )
        for _, _, seed in jobs(salts, p):
            seeds.update((seed, first_word(f"drift:{seed}")))
    require(len(seeds) == 2 * sum(COUNTS.values()), "reused seed")
    return salts


@cache
def risks():
    # Expand the two beta polynomials after substituting x = 17 t / 18.
    result = {}
    f, c = math.factorial, math.comb
    for n in LEVELS:
        m = n + 16
        degree = 2 * m + 2
        den = 18**degree * f(degree)
        weight = [
            [
                17 ** (a + b + 1) * f(a) * f(b) * (f(degree) // f(a + b + 1))
                for b in range(degree - a)
            ]
            for a in range(degree)
        ]
        for s in range(m + 1):
            total = 0
            for t in range(m + 1):
                total += c(m + 1, t) * sum(
                    c(m - s, i)
                    * sum(c(t, j) * weight[s + j][i + m + 1 - t] for j in range(t + 1))
                    for i in range(m - s + 1)
                )
                num = 10_000 * (m + 1) * c(m, s) * total
                result[n, t, s] = (num + den - 1) // den
    return result


@cache
def gains():
    # Exact weighted tail sums over the winning challenger's total for each fallback count.
    result = {}
    c = math.comb
    for n in LEVELS:
        den = (n + 18) * c(n + 17, 16) ** 4
        mass = [
            [c(k + h, h) * c(n - k + 16 - h, 16 - h) for h in range(17)]
            for k in range(n + 1)
        ]
        cdf = [
            [sum(row[: max(0, s + 1 - k)]) for s in range(n + 17)]
            for k, row in enumerate(mass)
        ]
        w = [
            [
                sum(
                    (s - t) * mass[a][t - a]
                    for t in range(a, min(a + 17, s))
                    if risks()[n, t, s] <= 500
                )
                for s in range(n + 17)
            ]
            for a in range(n + 1)
        ]
        for d, e, b, a in combinations_with_replacement(range(n + 1), 4):
            cumulative = [
                u * v * z for u, v, z in zip(cdf[b], cdf[e], cdf[d], strict=True)
            ]
            num = 9_000_000 * sum(
                w[a][s] * (cumulative[s] - cumulative[s - 1]) for s in range(1, n + 17)
            )
            result[n, (a, b, e, d)] = (2 * num + den) // (2 * den)
    return result


def check_tables(row):
    tag, risk, gain, *values = row
    expected = [table[key] for table in (risks(), gains()) for key in sorted(table)]
    require(tag == "T" and list(map(int, values)) == expected, "posterior tables")
    times = (int(risk), int(gain))
    require(min(times) > 0, "table time")
    return times


def index(stream, n):
    while True:
        i, rest = divmod(stream.next() * n, 2**64)
        if rest >= 2**64 % n:
            return i


class Menu(NamedTuple):
    nominal: int
    n: int
    counts: tuple
    order: tuple
    score: int


def fit(masks, nominal, shared, seed):
    n = 2 * nominal - shared
    counts = tuple(a.bit_count() + (b >> shared).bit_count() for a, b in masks)
    top = max(counts)
    ties = [i for i, k in enumerate(counts) if k == top]
    fallback = ties[index(Stream(seed), len(ties))]
    order = tuple(sorted(range(32), key=lambda i: (-counts[i], i != fallback, i)))
    return Menu(
        nominal, n, counts, order, gains()[n, tuple(counts[i] for i in order[:4])]
    )


def menu(row, stream, drift):
    n = (2, 3, 8)[index(stream, 3)]
    j = (0, n // 2, n)[index(stream, 3)]
    rates = [stream.uniform() for _ in range(32)]
    trials = Stream(stream.next())
    seed = stream.next()

    def bits(size):
        return [sum(1 << i for i in range(size) if trials.uniform() < p) for p in rates]

    a, b, h = bits(n), bits(n), bits(16)
    require(
        row[:4] == ["R", str(n), str(j), str(seed)]
        and row[4:] == [f"{x},{y},{z}" for x, y, z in zip(a, b, h, strict=True)],
        "observation masks or forecast size",
    )
    masks = list(zip(a, b, strict=True))
    stable = tuple(9 * p for p in rates)
    future = tuple(9 * drift.uniform() if drift.next() % 32 == 0 else p for p in stable)
    return (
        fit(masks, n, 0, seed),
        fit(masks, n, j, seed),
        tuple(x.bit_count() for x in h),
        stable,
        future,
    )


def allocation(rows, name, budget):
    if name == "zero":
        return (0,) * 8
    width = int(name[1:]) if name in FIXED else 4
    order = range(8)
    if name == "gain":
        order = sorted(order, key=lambda i: -rows[i].score)
    elif name == "nominal":
        order = sorted(order, key=lambda i: rows[i].nominal)
    elif name in ("count", "shift"):
        order = sorted(order, key=lambda i: rows[i].n)
    chosen = order[: budget // (2 * width)]
    return tuple(
        width * int((i + int(name == "shift")) % 8 in chosen) for i in range(8)
    )


def propose(menu, paid):
    initial = menu.order[0]
    if not paid:
        return initial, policy.Proposal(0, 0, False)
    totals = [
        menu.counts[i] + h for i, h in zip(menu.order[: len(paid)], paid, strict=True)
    ]
    best = max(totals)
    t = totals[0]
    if best == t:
        return initial, policy.Proposal(0, 0, False)
    proposal = menu.order[totals.index(best)]
    return proposal, policy.Proposal(
        (best - t) * SCALE // (menu.n + 18), risks()[menu.n, t, best], True
    )


class Decision(NamedTuple):
    widths: tuple
    proposals: tuple
    actions: tuple
    survival: int
    times: tuple


def decision(row, cell, name, rows, hits):
    condition, budget = cell
    require(row[:4] == ["D", condition, str(budget), name], "schedule order")
    times = tuple(map(int, row[5:11]))
    require(
        min(times) >= 0 and times[0] > 0 and times[0] == sum(times[1:]), "stage times"
    )
    widths = allocation(rows, name, budget)
    proposals = []
    items = []
    chosen = []
    for menu, w, h, field in zip(rows, widths, hits, row[11:], strict=True):
        zero, prop, action, visits, initial, recurrent, *paid = map(
            int, field.split(",")
        )
        require(
            zero == menu.order[0] and initial == 1 and visits == recurrent == 2 * w,
            "root or visits",
        )
        require(paid == [h[i] for i in menu.order[:w]], "unpaid or incorrect evidence")
        candidate, item = propose(menu, paid)
        require(candidate == prop, "incorrect readout")
        items.append(item)
        proposals.append(candidate)
        chosen.append(action)
    mask = policy.optimize(items)
    survival = policy.survival(items, mask)
    actions = tuple(
        proposals[i] if mask >> i & 1 else rows[i].order[0] for i in range(8)
    )
    require(
        mask == int(row[4]) and survival >= policy.LIMIT and tuple(chosen) == actions,
        "protected actions",
    )
    return Decision(widths, tuple(proposals), actions, survival, times)


class Pool(NamedTuple):
    panel: str
    index: int
    rows: tuple
    labels: dict
    arms: dict
    draw_ns: int
    table_ns: tuple


def order(i):
    for k in range(4):
        cell = CELLS[(i // 8 + k) % 4]
        yield cell, tuple(METHODS[(i + x) % 8] for x in (0, 1, 7, 2, 6, 3, 5, 4))


def read(path, tasks, signature):
    require(path.is_file(), f"missing panel at {path}")
    with gzip.open(path, "rt", encoding="ascii") as data:
        stream = csv.reader(data, delimiter="\t")

        def pull():
            row = next(stream, None)
            require(row is not None, f"short panel at {path}")
            return row

        table = check_tables(pull())
        for panel, i, seed in tasks:
            p = pull()
            require(
                p[:-1] == ["P", panel, str(i), str(seed)] and int(p[-1]) > 0,
                "pool identifier",
            )
            signature.update(("\t".join(p[:-1]) + "\n").encode())
            stream1, stream2 = Stream(seed), Stream(first_word(f"drift:{seed}"))
            records = [pull() for _ in range(8)]
            independent, overlap, hits, stable, future = zip(
                *(menu(r, stream1, stream2) for r in records), strict=True
            )
            for r in records:
                signature.update(("\t".join(r) + "\n").encode())
            labels = {"stable": stable, "drift": future}
            for cell, names in order(i):
                rows = independent if cell[0] == "independent" else overlap
                arms = {}
                for name in names:
                    r = pull()
                    arms[name] = decision(r, cell, name, rows, hits)
                    signature.update(("\t".join(r[:5] + r[11:]) + "\n").encode())
                if cell[0] == "independent":
                    require(arms["count"][:-1] == arms["nominal"][:-1], "A/A decisions")
                yield cell, Pool(panel, i, rows, labels, arms, int(p[-1]), table)
        require(next(stream, None) is None, "extra panel rows")
