"""Generate independent paired plans and reconstruct returns on a new lattice."""

import itertools
import json
import math
import sys
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
DUEL = HERE.parent / "duel"
LAG = HERE.parent / "lag"
SYSTEM = HERE.parents[1] / "system"
sys.path.insert(1, str(DUEL))
from duel_design import ACTIONS, MASK, STRIDE, Grid, digest, quote, require

TERMS = ("Courier3", "Courier6", "Pairs3")
N = 48
TRIALS = ("B", "Q14", "Q7", "Q14x", "Q7x")
PERIODS = (14, 14, 7, 14, 7)
STOPS = (120, 288)
EXTRA = (139, 334)
ALL_STOPS = tuple(sorted(STOPS + EXTRA))
BANK = 120
ROWS = 192


def jobs():
    p = HERE / "study.seeds"
    require(
        (HERE / "seeds.sha256").read_text() == f"{digest(p)}  {p.name}\n",
        "seed opening",
    )
    bases = json.loads(p.read_text())
    require(list(bases) == ["A", "B"], "blocks")
    result = []
    unit = pow(STRIDE, -1, 2**64)
    occupied = []
    for b, family in enumerate(bases.values()):
        require(list(family) == ["Courier", "Pairs"], "tasks")
        for i in range(N // 2):
            offset = b * N // 2 + i
            for task in TERMS:
                seeds = [s + i + 1 for s in family[task[:-1]]]
                if task != "Courier6":
                    for s, n in zip(
                        seeds, (3 * ROWS * BANK + 2 * BANK, 4, 8 * ROWS), strict=True
                    ):
                        base = s - i - 1
                        require(
                            2**62 <= base < 2**63 and base % 4096 == 0, "seed range"
                        )
                        start = (s * unit + 1) & MASK
                        occupied.append((start, min(start + n, 2**64)))
                        if start + n > 2**64:
                            occupied.append((0, start + n - 2**64))
                order = [(offset + j) % len(TRIALS) for j in range(len(TRIALS))]
                result.append(
                    [task, offset + 1, {"seeds": seeds, "task": task, "order": order}]
                )
    occupied.sort()
    require(
        all(a[1] <= b[0] for a, b in itertools.pairwise(occupied)), "shared counter"
    )
    return result


def coords(seen):
    x = range(-15, 16, 4)
    y = range(-13, 16, 4)
    if not seen:
        x, y = y, x
    return [(i, j, t) for t in range(3) for i in x for j in y]


def old_units(s):
    # The shared score checker and quote routine divide coordinates by six.
    i, j, t = s
    return (6 * i / 16, 6 * j / 16, t)


def reflect(value):
    return int(math.copysign(15 - abs(15 - abs(value)), value))


def edge(task, s, a, move):
    i, j, t = s
    u, v = ACTIONS[a]
    nxt = (
        (reflect(i + 4 * u * move), reflect(j + 4 * v * move), t + 1) if t < 2 else None
    )
    if task == "Pairs3":
        best = max(quote(old_units(nxt), b) for b in range(8)) if nxt else 0.0
        reward = quote(old_units(s), a) - 0.95 * best
    else:
        require(task in ("Courier3", "Courier6"), "task")
        p, q = ((-0.5, 0.25), (0.25, 0.5), (0.5, -0.25))[t]
        x, y = p - i / 16, q - j / 16
        reward = (
            0.45
            - 0.23 * (x * x + y * y)
            + 0.10 * (u * x + v * y)
            - 0.04 * (u * u + v * v)
        )
    return nxt, reward


class Lattice(Grid):
    def __init__(self, task, seen):
        points = coords(seen)
        self.states = list(map(old_units, points))
        self.n = 64
        lookup = {s: i for i, s in enumerate(points)}
        self.edges = []
        for i, s in enumerate(points):
            row = []
            for a in range(8):
                paths = []
                for probability, move in ((0.25, False), (0.75, True)):
                    successor, r = edge(task, s, a, move)
                    dest = lookup[successor] if successor else None
                    require(dest is None or dest > i, "stage order")
                    paths.append((probability, r, dest))
                row.append(paths)
            self.edges.append(row)
        best = [0.0] * ROWS
        uniform = best.copy()
        self.truth = [None] * ROWS

        def backup(index, v):
            return [
                math.fsum(
                    p * (r + 0.95 * (v[d] if d is not None else 0.0))
                    for p, r, d in actions
                )
                for actions in self.edges[index]
            ]

        for i in reversed(range(ROWS)):
            q = backup(i, best)
            best[i] = max(q)
            uniform[i] = math.fsum(backup(i, uniform)) / 8
            self.truth[i] = q
            if task == "Pairs3":
                require(
                    max(abs(v - quote(self.states[i], a)) for a, v in enumerate(q))
                    < 1e-12,
                    "opposed quotes",
                )
        self.top = math.fsum(best[: self.n]) / self.n
        self.random = math.fsum(uniform[: self.n]) / self.n
        self.gap = self.top - self.random
        require(self.gap > 0.0, "degenerate gap")


@cache
def environment(task, seen):
    return Lattice(task, seen)
