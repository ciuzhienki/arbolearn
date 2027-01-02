"""Independent bid streams, policy values, and observation support."""

import csv
import itertools
import math
import sys
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "slope"))
from design import INC, MASK, digest, draw, manifest, require

sys.path.pop(0)
__all__ = ("digest", "draw", "manifest", "require")

LAW = {"external": (0, 0), "feedback": (12, 0), "weak": (12, 4), "strong": (12, 14)}
PANEL = {"development": 8, "screen": 160}
BUDGETS = 4, 32
FULL = "DFEWXBTLN"
GAP = "EJXLN"
RATES = 0.004, 0.016, 0.032
CELLS = tuple(itertools.product(range(7), range(1, 5), range(2)))


def streams():
    spans = []
    inv = pow(INC, -1, 1 << 64)
    deck = {}
    with (HERE / "seeds.tsv").open() as f:
        rows = csv.reader(f, delimiter="\t")
        require(
            next(rows) == ["panel", "law", "index", "initial", "training", "labels"],
            "stream schema",
        )
        for phase, n in PANEL.items():
            for task in LAW:
                group = []
                for i in range(n):
                    p, t, j, init, s, l = next(rows)
                    require(
                        (p, t, int(j)) == (phase, task, i)
                        and (l == "-") == (p == "screen"),
                        "identity",
                    )
                    keys = int(init), int(s), None if l == "-" else int(l)
                    for v, w in zip(keys, (81, 3584, 7168), strict=True):
                        if v is not None:
                            require(0 <= v <= MASK, "unsigned key")
                            start = (v * inv) & MASK
                            require(start + w <= MASK, "stream wrap")
                            spans.append((start, start + w))
                    group.append(keys)
                deck[phase, task] = group
        require(next(rows, None) is None, "surplus stream")
    spans.sort()
    require(
        all(x[1] <= y[0] for x, y in itertools.pairwise(spans)), "counter collision"
    )
    return deck


def rate(task, t, z, j):
    f, h = LAW[task]
    return ((28, 32, 36)[t % 3] + (f if z > 2 else -f) + (h if j else -h)) / 64


def tickets(task, seed, n):
    probabilities = [rate(task, *k) for k in CELLS]
    return [
        [
            (
                int(draw(seed, 112 * p + 2 * i) < v)
                + (int((1 << 51) * draw(seed, 112 * p + 2 * i + 1)) + 0.5) / (1 << 51)
            )
            / 2
            for i, v in enumerate(probabilities)
        ]
        for p in range(n)
    ]


def source(z, t, j, p, hidden):
    a = 0 if z == 4 else ((t + z + j) % 2 if hidden else p % 2)
    return z + a, a


def support(task_mode):
    cells = [k for k in CELLS if task_mode != "gap" or k[1] != 2]
    actions = set()
    for t, z, j in cells:
        for p in (0, 1):
            b, a = source(z, t, j, p, task_mode == "alias")
            require(z == b - a and b <= 4, "infeasible predecessor")
            actions.add((t, b, j, a))
    return len(actions), len({(t, z) for t, z, j in cells}), len(cells)


def group(bank, n, gap=False):
    require(len(bank) >= n and n % 2 == 0, "short log")
    rows = {}
    for k, (t, z, j) in enumerate(CELLS):
        if gap and z == 2:
            continue
        bids = [p[k] for p in bank[:n]]
        if z < 4:
            paths = {(z, 0): [], (z + 1, 1): []}
            for i, bid in enumerate(bids):
                paths[source(z, t, j, i, False)].append(bid)
            require(
                paths[z, 0] == bids[::2] and paths[z + 1, 1] == bids[1::2],
                "alternation",
            )
        rows[t, z, j] = bids
    return rows


def layout(n):
    if n == 28:
        return ((z, None, None) for z in range(1, 5))
    if n == 56:
        return ((z, j, None) for z in range(1, 5) for j in range(2))
    require(n == 98, "continuation length")
    return (
        (z, j, a) for z in range(1, 5) for j in range(2) for a in range(1 + (z < 4))
    )


def expand(v):
    cells = dict(zip(layout(len(v) * 7), v, strict=True))

    def read(z, j, a):
        if not z:
            return 0.0
        return cells[z, j if len(v) > 4 else None, a if len(v) == 14 else None]

    return [(read(b, j, 0), read(b - 1, j, 1)) for b in range(1, 5) for j in (0, 1)]


TERMINAL = [(0.0, 0.0)] * 8


def expanded(w):
    width = len(w) // 7
    return [expand(w[t : t + width]) for t in range(0, len(w), width)] + [TERMINAL]


def tag(policy):
    bits = 0
    for stage in policy:
        for i, (r, a) in enumerate(stage):
            bits = bits * 2 + int(i % 2 / 2 + 0.25 > 4 * (r - a))
    return bits


def fraction(row, j):
    r, a = row
    return min(1.0, max(0.0, (j + 1) - 8 * (r - a)))


def integral(v, j, chosen):
    reject, accept = v
    p = fraction(chosen, j)
    return reject + p * (accept - reject + (j + 1) / 8 - p / 16)


def evaluate(task, policy, optimal):
    next_values = [0.0] * 8
    mismatch = 0.0
    for t in range(7, -1, -1):

        def continuation(z, j, t=t, next_values=next_values):
            if z == 0:
                return 0.0
            f = rate(task, t, z, j)
            left, right = next_values[2 * z - 2 : 2 * z]
            return left + (right - left) * f

        current = []
        for i, chosen in enumerate(policy[t]):
            b, j = i // 2 + 1, i % 2
            sides = (continuation(b, j), continuation(b - 1, j))
            current.append(integral(sides, j, chosen))
            mismatch += abs(fraction(chosen, j) - fraction(optimal[t][i], j))
        next_values = current
    return math.fsum(next_values) / 8, mismatch / 64


def validation(rows, policy):
    future = TERMINAL
    for t in range(6, -1, -1):
        scores = []
        for z in range(1, 5):
            for j in (0, 1):
                bids = rows[t, z, j]
                payoff = 0.0
                for p in bids:
                    k = 2 * z - 2 + int(p >= 0.5)
                    left, right = policy[t + 1][k]
                    reject, accept = future[k]
                    payoff += accept + p / 4 if p / 4 + right > left else reject
                scores.append(payoff / len(bids))
        future = expand(scores)
    return (
        math.fsum(integral(row, i % 2, policy[0][i]) for i, row in enumerate(future))
        / 8
    )


@cache
def sequence(code):
    require(0 <= code < 12, "optimizer choice")
    return int(code >= 6), 14 if code % 6 >= 3 else 1, RATES[code % 3]


def withheld(rows):
    paths = {}
    for (t, z, j), bids in rows.items():
        for k, bid in enumerate(bids):
            b, a = source(z, t, j, k, True)
            paths.setdefault((t, b, j, a), []).append(bid)
    require(
        len(paths) == 56 and all(len(v) > 0 for v in paths.values()),
        "observed source paths",
    )
    missing = {
        (t, z + a, j, a) for t, z, j in CELLS for a in range(1 + (z < 4))
    } - paths.keys()
    require(len(missing) == 42, "undefined D continuations")
    restored = {(t, b - a, j): bids for (t, b, j, a), bids in paths.items()}
    require(restored == rows, "inconsistent reassignment")
    return restored
