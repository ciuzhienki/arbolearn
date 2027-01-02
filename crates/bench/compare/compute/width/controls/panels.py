"""Reconstruct states, values, candidate masks, and costs from the returned records."""

import gzip
import math
import sys
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cache
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(1, str(HERE.parent))
import oracle
from plan import POOL, require

PANELS = {"dev": 32, "validation": 32, "blind-a": 128, "blind-b": 128}
WIDTH = {"lake8": 4, "stock": 24, "dispatch": 48}
DRAWS = {"lake8": 10176, "stock": 27648, "dispatch": 39168}
SEVERE = {"lake8": 0.02, "stock": 0.05, "dispatch": 0.05}
CEILING = {"lake8": 1.0, "stock": 15.7, "dispatch": 0.75 * 3.439}
CELLS = [(t, b, p) for t in WIDTH for b in (32, 128) for p in (0, 1)]
NAMES = [h + u for h in "TRUVPQG" for u in ("16", "0", "2", "4", "8", "32", "a")]
SIMPLE = ("first", "mean", "cached", "sweep")
EPS = 1e-9


def jobs(panel, salt, worker):
    for j in range(worker, PANELS[panel], 2):
        for task in WIDTH:
            key = f"controls-v1:{salt}:{panel}:{task}:{j}"
            yield task, j, int.from_bytes(sha256(key.encode()).digest()[:8], "big")


def cap(t, b, name):
    suffix = name[1:]
    k = (8 if b == 32 else 25) if suffix == "a" else int(suffix)
    return min(k, WIDTH[t])


@cache
def aliases(t, b):
    names = {}
    return {name: names.setdefault((name[0], cap(t, b, name)), name) for name in NAMES}


def dispatch(seed):
    """Generate fares again and solve the four legs from the final time."""
    rng = oracle.Stream(seed)
    records = []
    for level in range(4):
        states = []
        for j in range(8 if level == 0 else 48):
            choices = range(48) if level == 0 else (j, j + 1, j + 13)
            states.append(
                [(k % 48, 4 + rng.next() % 9, 2 + rng.next() % 9) for k in choices]
            )
        records.append(states)
    v = [0.0] * 48
    for states in reversed(records):
        q = [
            tuple(
                (
                    p * (fare / 16 + 0.9 * v[k])
                    + (16 - p) * (-0.125 + 0.9 * v[(k + 1) % 48])
                )
                / 16
                for k, p, fare in options
            )
            for options in states
        ]
        v = list(map(max, q))
    rng.next()
    for j, row in enumerate(q):
        yield j, rng.next(), row


@dataclass
class Root:
    truth: tuple
    best: float
    optimal: int
    order: tuple
    direct: tuple
    read_ns: int
    sweep_ns: int


def root(line, expected):
    state, seed, truth = expected
    parts = line.split()
    require(len(parts) == 12 and parts[0] == "R", "root fields")
    x, key, mean, single, i, r, ns, clock = map(int, parts[1:9])
    q, w, label = (tuple(map(float, s.split(","))) for s in parts[9:])
    n = len(truth)
    require(
        (state, seed, i, r) == (x, key, 1, n) and min(ns, clock) >= 0, "initial state"
    )
    require(
        len(q) == len(w) == len(label) == n and all(map(math.isfinite, q + w + label)),
        "row length",
    )
    require(
        max(abs(a - b) for a, b in zip(label, truth, strict=True)) < 1e-9, "reference"
    )
    # Keep the original last bits after checking the independent reference.
    truth = label
    average = tuple((a + b) * 0.5 for a, b in zip(q, w, strict=True))
    require(
        mean == average.index(max(average))
        and 0 <= single < n
        and max(q) - q[single] < 1e-9,
        "simple controls",
    )
    order = list(range(n))
    oracle.Stream(seed ^ oracle.WORD).shuffle(order)
    ranks = oracle.prior_order([average[k] for k in order])
    best = max(truth)
    return Root(
        truth,
        best,
        sum(1 << k for k, v in enumerate(truth) if best - v <= EPS),
        (order, [order[k] for k in ranks]),
        (0, mean, q.index(max(q)), single),
        ns,
        clock,
    )


@dataclass
class Metrics:
    losses: array = field(default_factory=lambda: array("d"))
    actions: bytearray = field(default_factory=bytearray)
    rows: int = 0
    visits: int = 0
    hits: int = 0
    tried: int = 0
    admitted: int = 0
    depth: int = 0
    ns: int = 0

    def act(self, x, a):
        self.actions.append(a)
        d = x.best - x.truth[a]
        self.losses.append(d)
        self.hits += d <= EPS

    def log(self, s, x, k, b, p):
        a, i, r, h, mask, *counts = map(int, s.split(","))
        n = len(x.truth)
        require(0 <= a < n and i == 1 and 0 < r <= b and 0 < h <= r, "row budget")
        require(len(counts) == n and min(counts) >= 0 and sum(counts) == b, "visits")
        visited = sum(1 << j for j, v in enumerate(counts) if v)
        require(mask == oracle.mask(x.order[p], k or n), "candidate mask")
        require(not visited & ~mask and counts[a] > 0, "played outside search")
        self.act(x, a)
        self.visits += b
        self.rows += i + r
        self.depth += h
        self.admitted += bool(mask & x.optimal)
        self.tried += bool(visited & x.optimal)


class Data:
    def __init__(self):
        self.stats = defaultdict(Metrics)
        self.cost = defaultdict(Counter)
        self.span = defaultdict(list)
        self.best = defaultdict(list)

    def get(self, cell, method):
        t, b, _ = cell
        if method in SIMPLE:
            return self.stats[(t, 0, 0), method]
        return self.stats[cell, aliases(t, b)[method]]

    def pool(self, src, t, j, seed):
        fields = next(src).split()
        require(
            len(fields) == 6 and fields[:4] == ["P", t, str(j), str(seed)],
            "wrong task or pool",
        )
        draws, fit = map(int, fields[4:])
        require(draws == DRAWS[t] and fit > 0, "fit")
        refs = dispatch(seed) if t == "dispatch" else oracle.roots(t, seed)
        roots = [root(next(src), expected) for expected in refs]
        require(len(roots) == POOL, "pool size")
        cost = self.cost[t]
        cost.update(
            pools=1,
            draws=draws,
            fit_ns=fit,
            forecasts=2 * (draws // 48 + POOL * WIDTH[t]),
        )
        for x in roots:
            self.span[t].append(x.best - min(x.truth))
            self.best[t].append(x.best)
            for method, a in zip(SIMPLE, x.direct, strict=True):
                m = self.get((t, 0, 0), method)
                m.act(x, a)
                if method == "mean":
                    m.ns += x.read_ns
                if method == "sweep":
                    m.rows += 1 + WIDTH[t]
                    m.ns += x.sweep_ns
        for b in (32, 128):
            missing = {
                (p, name) for name in set(aliases(t, b).values()) for p in (0, 1)
            }
            while missing:
                tag, budget, prior, name, elapsed, *decisions = next(src).split()
                p, ns = int(prior), int(elapsed)
                require(
                    tag == "D" and int(budget) == b and (p, name) in missing and ns > 0,
                    "method identity",
                )
                missing.remove((p, name))
                k = cap(t, b, name)
                m = self.stats[(t, b, p), name]
                for item, x in zip(decisions, roots, strict=True):
                    m.log(item, x, k, b, p)
                m.ns += ns
                cost.update(search_ns=ns, roots=POOL)

    def panel(self, path, which, salt):
        for worker in (0, 1):
            with gzip.open(
                path / f"{which}-{worker}.gz", "rt", encoding="ascii"
            ) as src:
                for t, j, key in jobs(which, salt, worker):
                    self.pool(src, t, j, key)
                require(next(src, None) is None, "trailing records")
        return self
