"""Recompute hidden observations and protected actions independently."""

import csv
import gzip
import json
import math
import sys
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PREVIOUS_PATH = sys.path.copy()
sys.path[:0] = [str(HERE.parent / "dependence"), str(HERE.parent)]

import analysis as previous
from oracle import Stream
from plan import digest, require
from reference import Decision, index, policy

sys.path[:] = PREVIOUS_PATH

LEVELS = (8, 10, 12)
SCALE = math.lcm(*(n + 18 for n in LEVELS))
COUNTS = {"dev": 192, "validation": 192, "blind-a": 2112, "blind-b": 2112}
BLIND = ("blind-a", "blind-b")
VIEWS = ("low", "prior", "mixed", "both")
CELLS = tuple(product(VIEWS, (16, 32)))
FIXED = ("w2", "w4", "w8")
METHODS = (
    "zero",
    *FIXED,
    "nominal",
    "equal",
    "raw",
    "moment",
    "ids",
    "proxy",
    "scaled",
    "eqsize",
)


def first_word(s):
    return int(digest(s.encode())[:16], 16)


def jobs(salts, panel):
    for i in range(COUNTS[panel]):
        yield panel, i, first_word(f"latent:{salts[panel]}:{i}")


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
            seeds.add(seed)
    require(len(seeds) == sum(COUNTS.values()), "reused seed")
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


require(previous.COUNTS == COUNTS, "amortization panel sizes")


@cache
def equal_probability(n):
    return sum(
        Fraction(math.comb(n, k) ** 2, (2 * n + 1) * math.comb(2 * n, 2 * k))
        for k in range(n + 1)
    )


@cache
def effective(n, d, v, matches):
    floor = Fraction(1, n)

    def size(x):
        return Fraction(2 * n) / (2 - min(1, max(floor, x)))

    moment = Fraction(2 * n) if v == 0 else size(Fraction((n - 1) * d, v))
    raw = size(Fraction(3 * d, 32 * n))
    q = equal_probability(n)
    level = (Fraction(matches, 32) - q) / (equal_probability(1) - q)
    rho = Fraction(n - 1, n) * min(1, max(0, level))
    return moment, raw, Fraction(2 * n) / (1 + rho)


@cache
def score(n, leaders, size):
    with localcontext() as ctx:
        ctx.prec = 46
        l = Decimal(size.numerator) / size.denominator
        m = [Decimal(x + 1) / (n + 2) for x in leaders]
        var = [16 * x * (1 - x) / ((l + 3) * (l + 18)) for x in m]
        result = sum(
            ((m[0] - m[i]) ** 2 + var[0] + var[i]).sqrt() - (m[0] - m[i])
            for i in range(1, 4)
        )
        return int((4_500_000 * result).to_integral_value(rounding=ROUND_HALF_UP))


class Menu(NamedTuple):
    n: int
    counts: bytes
    order: bytes
    d: int
    v: int
    matches: int
    moment: Fraction
    raw: Fraction
    eqsize: Fraction
    proxy: int
    scaled: int


class Latent(NamedTuple):
    duplicates: int
    rho: float
    shifted: bool
    high: bool


def fit(n, a, b, seed):
    k = bytes(x + y for x, y in zip(a, b, strict=True))
    d = sum((x - y) ** 2 for x, y in zip(a, b, strict=True))
    v = sum(x * (n - x) for x in (*a, *b))
    e = sum(x == y for x, y in zip(a, b, strict=True))
    t = max(k)
    ties = [i for i, x in enumerate(k) if x == t]
    zero = ties[index(Stream(seed), len(ties))]
    order = bytes(sorted(range(32), key=lambda i: (-k[i], i != zero, i)))
    moment, raw, eqsize = effective(n, d, v, e)
    leaders = tuple(k[i] for i in order[:4])
    return Menu(
        2 * n,
        k,
        order,
        d,
        v,
        e,
        moment,
        raw,
        eqsize,
        score(2 * n, leaders, 2 * n),
        score(2 * n, leaders, moment),
    )


def draw(rng, records):
    n = (4, 5, 6)[index(rng, 3)]
    low = 0.125 + 0.25 * rng.uniform()
    strong = bool(rng.next() & 1)
    beta = bool(rng.next() & 1)
    seed = rng.next()
    s = Stream(rng.next())
    offers = []
    for _ in range(32):
        first, second, third = (s.uniform() for _ in range(3))
        pairs = [
            (s.uniform(), s.uniform(), s.uniform() if j else 1.0) for j in range(n)
        ]
        payments = [s.uniform() for _ in range(16)]
        offers.append((first, max(first, second, third), pairs, payments))
    output = []
    for i, row in enumerate(records):
        high = i >= 2 and strong
        shifted = bool(i % 2 and beta)
        r = low + 0.5 * high
        a, b, payment, q = [], [], [], []
        count = 0
        for first, largest, pairs, values in offers:
            p = largest if shifted else first
            a.append(sum(x < p for x, _, _ in pairs))
            b.append(sum((x if t < r else y) < p for x, y, t in pairs))
            count += sum(t < r for _, _, t in pairs)
            payment.append(sum(1 << j for j, v in enumerate(values) if v < p))
            q.append(9 * p)
        f = fit(n, a, b, seed)
        require(
            row[:2] == ["R", VIEWS[i]]
            and tuple(map(int, row[2:9]))
            == (n, seed, count, f.d, f.v, f.proxy, f.scaled),
            "moment or proxy calculation",
        )
        require(
            row[9:] == [f"{x},{y},{z}" for x, y, z in zip(a, b, payment, strict=True)],
            "counts or payment masks",
        )
        output.append(
            (
                f,
                Latent(count, (n - 1) * r / n, shifted, high),
                bytes(x.bit_count() for x in payment),
                tuple(q),
            )
        )
    return output


def allocation(rows, name, budget, ids=None):
    require((name == "ids") == (ids is not None), "identifier access")
    if name == "zero":
        return bytes(8)
    width = int(name[1:]) if name in FIXED else 4

    def rank(i):
        m = rows[i]
        if name == "ids":
            return Fraction(m.n * 16 * m.n, 16 * m.n + ids[i])
        if name == "nominal":
            return m.n
        if name == "equal":
            return m.n, -m.matches
        if name in ("proxy", "scaled"):
            return -getattr(m, name)
        return getattr(m, name)

    seq = range(8) if name in FIXED else sorted(range(8), key=rank)
    chosen = seq[: budget // (2 * width)]
    return bytes(width * int(i in chosen) for i in range(8))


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


def decision(row, cell, name, rows, hits, widths):
    condition, budget = cell
    require(row[:4] == ["D", condition, str(budget), name], "schedule order")
    times = tuple(map(int, row[5:11]))
    require(
        min(times) >= 0 and times[0] > 0 and times[0] == sum(times[1:]), "stage times"
    )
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
    return Decision(widths, bytes(proposals), bytes(actions), survival, times)


class Pool(NamedTuple):
    panel: str
    index: int
    rows: tuple
    labels: dict
    arms: dict
    draw_ns: int
    table_ns: tuple
    audit: tuple


def order(i, blind):
    offsets = (0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6) if blind else (0, 1, 3, 2)
    cells = CELLS if blind else CELLS[:2]
    for k in range(len(cells)):
        cell = (i + i // 24 + k) % len(cells)
        yield (
            cells[cell],
            tuple(METHODS[(i + cell + j) % len(offsets)] for j in offsets),
        )


def read(path, tasks, signature):
    require(path.is_file(), f"missing panel at {path}")
    with gzip.open(path, "rt", encoding="ascii") as data:
        stream = csv.reader(data, delimiter="\t")

        def pull():
            row = next(stream, None)
            require(row is not None, f"short panel at {path}")
            return row

        tag, time, *table = pull()
        require(
            tag == "T"
            and int(time) > 0
            and list(map(int, table)) == [risks()[key] for key in sorted(risks())],
            "risk table",
        )
        for panel, i, seed in tasks:
            header = pull()
            require(
                header[:-1] == ["P", panel, str(i), str(seed)] and int(header[-1]) > 0,
                "pool key",
            )
            signature.update(("\t".join(header[:-1]) + "\n").encode())
            blind = panel.startswith("blind-")
            views = VIEWS if blind else VIEWS[:1]
            rng = Stream(seed)
            records = [[pull() for _ in range(8)] for _ in views]
            for group in records:
                for row in group:
                    signature.update(("\t".join(row) + "\n").encode())
            menus = [draw(rng, x) for x in zip(*records, strict=True)]
            data_by_view = {
                v: tuple(zip(*items, strict=True))
                for v, items in zip(views, zip(*menus, strict=True), strict=True)
            }
            for cell, names in order(i, blind):
                view, budget = cell
                rows, meta, hits, labels = data_by_view[view]
                arms = {}
                for name in names:
                    ids = tuple(x.duplicates for x in meta) if name == "ids" else None
                    widths = allocation(rows, name, budget, ids)
                    row = pull()
                    arms[name] = decision(row, cell, name, rows, hits, widths)
                    signature.update(("\t".join(row[:5] + row[11:]) + "\n").encode())
                yield (
                    cell,
                    Pool(
                        panel,
                        i,
                        rows,
                        {"stable": labels},
                        arms,
                        int(header[-1]),
                        (int(time),),
                        meta,
                    ),
                )
        require(next(stream, None) is None, "extra panel rows")
