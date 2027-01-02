"""Development draw paths and two finite three-decision control problems."""

import json
import math
import struct
import sys
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAG = HERE.parent / "lag"
SYSTEM = HERE.parents[1] / "system"
sys.path.insert(1, str(LAG))
import itertools

from dispatch import digest

TASKS = ("Courier", "Pairs")
STOPS = (120, 288)
EPS = 1e-10
HEADS = ("Q", "B", "D")
RATES = (0.004, 0.002, 0.004, 0.002)
COPIES = (14, 14, 7, 7)
ACTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
MASK = (1 << 64) - 1
STRIDE = 0x9E3779B97F4A7C15
N = 12


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def draw(seed, index):
    x = (seed + (index + 1) * STRIDE) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return ((x ^ (x >> 31)) >> 11) / 2**53


def jobs():
    p = HERE / "development.seeds"
    require(
        (HERE / "development.sha256").read_text() == f"{digest(p)}  {p.name}\n",
        "seed opening",
    )
    bases = json.loads(p.read_bytes())
    require(tuple(bases) == TASKS, "tasks")
    # Transform each SplitMix input to its integer position along the common stream.
    # In that coordinate a job owns three short disjoint intervals.
    unit = pow(STRIDE, -1, 2**64)
    ranges = []
    jobs = []
    for task in TASKS:
        for i in range(1, N + 1):
            seeds = [s + i for s in bases[task]]
            for s, n in zip(seeds, (147 * 288 * 3, 4, 147 * 8), strict=True):
                start = (s * unit + 1) & MASK
                end = start + n
                ranges.append((start, min(end, 2**64)))
                if end > 2**64:
                    ranges.append((0, end - 2**64))
            order = list(range(12))
            j = (i - 1) % 12
            jobs.append(
                [
                    task,
                    i,
                    {
                        "task": task,
                        "order": order[j:] + order[:j],
                        "screen": False,
                        "seeds": seeds,
                    },
                ]
            )
    ranges.sort()
    require(
        all(a[1] <= b[0] for a, b in itertools.pairwise(ranges)),
        "draws overlap",
    )
    return jobs


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def grid(kind):
    xs = range(-6 if kind == "seen" else -5, 7, 2)
    ys = range(-5 if kind == "reserved" else -6, 7, 2)
    return [(i, j, t) for t in range(3) for i in xs for j in ys]


def quote(s, a):
    i, j, t = s
    u, v = ACTIONS[a]
    gain = 0.285 if u * v else 0.38
    return gain * (u * (i / 6 + (t - 1) / 4) + v * (j / 6 - (t - 1) / 4))


def edge(task, s, a, move):
    i, j, t = s
    u, v = ACTIONS[a]

    def fold(x):
        return math.copysign(6 - abs(abs(x) - 6), x)

    target = None
    if t < 2:
        target = (int(fold(i + 2 * u * move)), int(fold(j + 2 * v * move)), t + 1)
    if task == "Pairs":
        r = quote(s, a) - (
            0.95 * max(quote(target, b) for b in range(8)) if target else 0.0
        )
    else:
        require(task == "Courier", "task")
        x, y = ((-0.5, 0.25), (0.25, 0.5), (0.5, -0.25))[t]
        dx, dy = x - i / 6, y - j / 6
        r = (
            0.45
            - 0.23 * (dx**2 + dy**2)
            + 0.1 * (u * dx + v * dy)
            - 0.04 * (u**2 + v**2)
        )
    return target, r


class Grid:
    def __init__(self, task, kind):
        self.states = grid(kind)
        self.n = len(self.states) // 3
        self.index = {s: i for i, s in enumerate(self.states)}
        self.edges = []
        for i, s in enumerate(self.states):
            rows = []
            for a in range(8):
                paths = []
                for p, move in ((0.25, False), (0.75, True)):
                    state, r = edge(task, s, a, move)
                    nxt = None if state is None else self.index[state]
                    require(nxt is None or nxt > i, "wrong successor")
                    paths.append((p, r, nxt))
                rows.append(paths)
            self.edges.append(rows)
        uniform = [0.0] * len(self.states)
        best = uniform.copy()
        self.truth = [None] * len(best)
        for i in reversed(range(len(best))):

            def labels(v, i=i):
                return [
                    math.fsum(
                        p * (r + 0.95 * (v[j] if j is not None else 0.0))
                        for p, r, j in paths
                    )
                    for paths in self.edges[i]
                ]

            q = labels(best)
            self.truth[i] = q
            best[i] = max(q)
            uniform[i] = math.fsum(labels(uniform)) / 8
            if task == "Pairs":
                require(
                    max(abs(v - quote(self.states[i], a)) for a, v in enumerate(q))
                    < 1e-12,
                    "quote cancellation",
                )
        self.top = math.fsum(best[: self.n]) / self.n
        self.random = math.fsum(uniform[: self.n]) / self.n
        self.gap = self.top - self.random
        require(self.gap > 0.4, "no control problem")

    def evaluate(self, policy):
        n = len(self.states)
        require(len(policy) == n, "policy size")
        v = [0.0] * n
        for i in reversed(range(n)):
            v[i] = math.fsum(
                p * (r + 0.95 * (v[j] if j is not None else 0.0))
                for p, r, j in self.edges[i][policy[i]]
            )
        backward = math.fsum(v[: self.n]) / self.n
        mass = [1 / self.n] * self.n + [0.0] * (2 * self.n)
        forward = 0.0
        for i, a in enumerate(policy):
            for p, r, j in self.edges[i][a]:
                forward += mass[i] * p * r
                if j is not None:
                    mass[j] += 0.95 * mass[i] * p
        require(
            abs(backward - forward) < 1e-11 and backward <= self.top + EPS,
            "policy evaluator",
        )
        return backward


@cache
def environment(task, kind):
    return Grid(task, kind)
