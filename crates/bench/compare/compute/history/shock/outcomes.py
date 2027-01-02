"""Independent counter expansion, empirical planning, and exact returns."""

import csv
import itertools
import math
import sys
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "slope"))
import audit as scalar
from design import INC, MASK, RATES, digest, draw, manifest, require

sys.path.pop(0)
__all__ = ("digest", "manifest", "require", "scalar")

TASKS = ("shop", "clinic")
PANELS = {"development": 8, "screen": 48}
ARMS = "ICSBF"
DATES = (32, 256)
CODES = tuple(range(3, 19))
ROWS = 96
STATES = range(32)
BLOCK = 16
scalar.FEATURES = tuple(
    (2 * (s // 8) / 3 - 1, 2 * (s // 2 % 4) / 3 - 1, 2 * (s % 2) - 1, 1.0)
    for s in STATES
)


def seeds():
    bank = {}
    bounds = []
    inv = pow(INC, -1, 1 << 64)
    with (HERE / "seeds.tsv").open() as f:
        rows = csv.reader(f, delimiter="\t")
        require(
            next(rows) == ["panel", "task", "index", "initial", "stream", "labels"],
            "header",
        )
        for panel, n in PANELS.items():
            for task in TASKS:
                items = []
                for i in range(n):
                    phase, law, k, seed, stream, labels = next(rows)
                    require((phase, law, int(k)) == (panel, task, i), "seed identity")
                    require((labels == "-") == (panel == "screen"), "labels")
                    keys = (
                        int(seed),
                        int(stream),
                        None if labels == "-" else int(labels),
                    )
                    for key, width in zip(keys, (227, 81920, 6144), strict=True):
                        if key is not None:
                            require(0 <= key <= MASK, "unsigned stream")
                            start = (key * inv) & MASK
                            require(start + width <= MASK, "counter wrap")
                            bounds.append((start, start + width))
                    items.append(keys)
                bank[panel, task] = items
        require(next(rows, None) is None, "surplus seeds")
    bounds.sort()
    require(all(a[1] <= b[0] for a, b in itertools.pairwise(bounds)), "stream overlap")
    return bank


def decode(code):
    require(code in CODES, "optimizer")
    i = code - 3
    return ("huber" if i >= 8 else "square", 14 if i % 8 >= 4 else 1, RATES[i % 4])


def ordering(i, picks):
    def rotate(items):
        p = i % len(items)
        return items[p:] + items[:p]

    return {
        arm: rotate(
            CODES
            if not picks
            else sorted({picks["G"][0], picks["X"][0], picks[arm][0]})
        )
        for arm in rotate(ARMS)
    }


def permute(stream, section):
    words = iter(range(32768 + 32 * section, 32800 + 32 * section))
    deck = list(range(BLOCK))
    for stop in range(BLOCK, 1, -1):
        while True:
            word = int(draw(stream, next(words)) * (1 << 32))
            i = word % stop
            if word - i + stop <= 1 << 32:
                deck[i], deck[stop - 1] = deck[stop - 1], deck[i]
                break
    return deck


def reproduce(stream, anchor):
    n = DATES[-1] * ROWS
    tapes = {a: bytearray(n) for a in ARMS}
    tapes["I"] = bytearray(int(128 * draw(stream, k)) for k in range(n))
    for s in STATES:
        for b in range(DATES[-1] // BLOCK):
            key = 3 * (32 * b + s)
            idx = [(b * BLOCK + t) * ROWS + 3 * s for t in range(BLOCK)]
            common = [tapes["I"][k + anchor] for k in idx]
            stratified = [
                8 * t + int(8 * draw(stream, n + k // 3)) for t, k in enumerate(idx)
            ]
            ordered = [stratified[t] for t in permute(stream, key)]
            for a in range(3):
                role = (a - anchor) % 3
                order = permute(stream, key + role) if role else range(BLOCK)
                for j, k in enumerate(idx):
                    tapes["C"][k + a] = common[j]
                    tapes["S"][k + a] = common[order[j]]
                    tapes["B"][k + a] = ordered[j]
                    tapes["F"][k + a] = ordered[order[j]]
                for x, y in ("CS", "BF"):
                    require(
                        sorted(tapes[x][k + a] for k in idx)
                        == sorted(tapes[y][k + a] for k in idx),
                        "individual deck",
                    )
    return tapes


def stamp(tape):
    v = 0
    for x in tape:
        v = (v * 0x100000001B3 + x) & MASK
    return v


def demand(signal, ticket):
    if signal:
        return int(ticket >= 7) + int(ticket >= 35) + int(ticket >= 78)
    return int(ticket >= 18) + int(ticket >= 65) + int(ticket >= 105)


def trade(task, k, d):
    i, a = divmod(k, 3)
    level, stock = divmod(i // 2, 4)
    inventory = stock + a - d
    extra = max(0, inventory)
    profit = 8 * (d + min(0, inventory)) - 4 * a
    if task == "clinic":
        profit += 8 * min(0, inventory)
    if level == 3:
        return profit / 32, None
    j = 8 * (level + 1) + 2 * min(extra, 3) + int(d > 1)
    return (profit - extra) / 32, j


@cache
def table(task):
    return tuple(tuple(trade(task, k, d) for d in range(4)) for k in range(ROWS))


def empirical(tape):
    hist = [[0] * 4 for _ in range(ROWS)]
    for p, x in enumerate(tape):
        k = p % ROWS
        hist[k][demand(k // 3 % 2, x)] += 1
    return hist


@cache
def exact(shift):
    return [
        [
            sum(demand(k // 3 % 2, t + 6 * int(shift)) == y for t in range(128))
            for y in range(4)
        ]
        for k in range(ROWS)
    ]


def best(q, i):
    return max(range(3), key=lambda a: q[3 * i + a])


def solve(task, counts, policy=None):
    transitions = table(task)
    scores = [0.0] * ROWS
    values = [0.0] * 32
    n = sum(counts[0])
    require(
        n > 0 and len(counts) == ROWS and all(sum(c) == n for c in counts),
        "inconsistent cell counts",
    )
    for i in reversed(STATES):
        for k in range(3 * i, 3 * i + 3):
            z = 0.0
            for (r, j), frequency in zip(transitions[k], counts[k], strict=True):
                z += frequency * (r + (0.95 * values[j] if j is not None else 0.0))
            scores[k] = z / n
        values[i] = scores[3 * i + best(policy if policy is not None else scores, i)]
    return math.fsum(values[:8]) / 8, scores


def variance(x):
    mean = math.fsum(x) / len(x)
    return math.fsum((z - mean) ** 2 for z in x) / len(x)


def variance_pair(x, y):
    i = variance(x) + variance(y)
    c = variance([p - q for p, q in zip(x, y, strict=True)])
    return i, c, (i - c) / 2


def terminal(task):
    for s in range(24, 32):
        for a, b in itertools.combinations(range(3), 2):
            draws = [
                [trade(task, s * 3 + j, demand(s % 2, t))[0] for t in range(128)]
                for j in (a, b)
            ]
            yield task, s, a, b, *variance_pair(*draws)
