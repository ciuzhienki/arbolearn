"""Generate observations independently of held-out queries and score fixed policies."""

import math
import sys
from fractions import Fraction as F
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
LSPI = HERE.parent / "lspi"
STREAM = HERE.parents[1] / "stream"
sys.path.insert(1, str(LSPI))
sys.path.insert(2, str(STREAM))
import collect
from review import require

TASKS = ("recovery", "throughput", "buffer")
METHODS = ("FQI", "Local", "ModelLocal", "Quadratic", "Pooled", "LinearModel")
REGIMES = ("source", "shift")
POSITIONS = tuple(F(k, 16) for k in range(1, 16, 2))
COUNT = 80
N = 2 * COUNT
GAMMA = 0.95
EPS = 1e-10


def law(task, x, t, s, a):
    if task in TASKS[:2]:
        return collect.law(task, x, t, s, a)
    require(task == "buffer", "task")
    p = (6 + 12 * s, 8 + 68 * s + 12 * x, 55 + 15 * s + 25 * x)[a] * F(1, 100)
    r = (s * (12 + 18 * t) - 24 * (1 - s), 2 * s, -9 - 10 * s)[a]
    return p, (r, r)


def namespace(root, task, i):
    return f"first-policy/1/{root}/{task}/{i}"


def roles(root, task, i):
    return namespace(root, task, i) + "/"


def sample(root, task, i):
    prefix = roles(root, task, i)
    anchors = sorted([0, 2, 6, 8, 1 + 6 * collect.Source(prefix, "layout").below(2)])
    mask = collect.Source(prefix, "mask")
    counts = [[[[0, 0, 0] for a in range(3)] for j in range(30)] for u in range(2)]
    for h in range(6):
        sites = mask.order(5)
        order = mask.order(3)
        t, s = divmod(h, 2)
        for j, k in enumerate(sites):
            row = 6 * k + h
            for index in range(2):
                a = order[(j + index) % 3]
                p, (low, high) = law(task, F(anchors[k], 8), t, s, a)
                den, num = p.denominator, p.numerator
                random = collect.Source(prefix, f"draw/{row}/{a}", 256)
                ones = 0
                for width in (1, 0) if index == 0 else (1,):
                    ones += sum(random.below(den) < num for _ in range(128))
                    n = 256 // (1 + width)
                    counts[width][row][a] = [
                        n,
                        low * n + (high - low) * ones,
                        ones if t < 2 else 0,
                    ]
    return anchors, counts


class Process:
    def __init__(self, task, regime):
        require(regime in REGIMES, "regime")
        self.cells = []
        self.starts = []
        for x in POSITIONS:
            self.starts.extend([len(self.cells), len(self.cells) + 1])
            for t in range(3):
                for s in range(2):
                    row = []
                    for a in range(3):
                        p, (low, high) = law(task, x, t, s, a)
                        if regime == "shift":
                            p = F(1, 10) + F(4, 5) * p
                        row.append((float((low + (high - low) * p) / 100), float(p)))
                    self.cells.append(row)
        self.opt, self.actions = self.values("max")
        self.random, _ = self.values("random")
        self.top = self.mean(self.opt)
        self.uniform = self.mean(self.random)
        self.gap = self.top - self.uniform
        require(self.gap > 0, "uniform gap")

    def mean(self, values):
        return math.fsum(values[i] for i in self.starts) / len(self.starts)

    def values(self, policy):
        v = [0.0] * len(self.cells)
        q = [None] * len(v)
        for i in reversed(range(len(v))):
            j = i - i % 2 + 2
            row = [
                r + (0 if i % 6 >= 4 else GAMMA * ((1 - p) * v[j] + p * v[j + 1]))
                for r, p in self.cells[i]
            ]
            q[i] = row
            if policy == "max":
                v[i] = max(row)
            elif policy == "random":
                v[i] = math.fsum(row) / 3
            else:
                v[i] = row[policy[i]]
        return v, q

    def forward(self, policy):
        mass = [0.0] * len(self.cells)
        for i in self.starts:
            mass[i] = 1 / len(self.starts)
        total = 0.0
        for i, a in enumerate(policy):
            r, p = self.cells[i][a]
            total += r * mass[i]
            if i % 6 < 4:
                j = 2 * (i // 2 + 1)
                mass[j] += GAMMA * (1 - p) * mass[i]
                mass[j + 1] += GAMMA * p * mass[i]
        return total

    def evaluate(self, policy):
        require(
            len(policy) == 48 and all(a in (0, 1, 2) for a in policy), "invalid policy"
        )
        v, _ = self.values(policy)
        r = self.mean(v)
        require(
            abs(self.forward(policy) - r) < EPS and r <= self.top + EPS, "policy return"
        )
        hit = sum(self.opt[i] - self.actions[i][a] <= EPS for i, a in enumerate(policy))
        return (
            r,
            math.fsum(v) / len(v),
            max(self.opt[i] - v[i] for i in self.starts),
            hit,
        )


@cache
def process(task, regime):
    return Process(task, regime)
