"""Reconstruct root choices and metered empirical models without extra draws."""

import csv
import lzma
import sys
from functools import cache
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from slippery.review import LIVE, cliff_step, require

MODES = ("full", "uniform", "first", "adaptive")
CAPS = (96, 768)
ORDER = (3, 2, 1, 0, 4)


def risk(n, k):
    return (k + 1) / (n + 2) if k else 1 / (n + 2) ** 2


@cache
def outcomes(s, a):
    """Exact support of a command until release, for audit and calibration only."""
    result = {}
    for slip in (-1, 0, 1):
        dest, reward = cliff_step(s, ((1 if a == 4 else 3 - a) + slip) % 4)
        if a == 4 and 25 <= dest <= 34:
            branches = outcomes(dest, a)
        else:
            branches = {(dest, 0, reward == -100): 1.0}
        for (end, duration, hit), p in branches.items():
            key = end, duration + 1, hit
            result[key] = result.get(key, 0.0) + p / 3
    return result


@cache
def hazard(s, a):
    return sum(p for (_, _, hit), p in outcomes(s, a).items() if hit)


class Row(NamedTuple):
    action: int
    visits: int
    mean: float
    early: int
    whole: int
    n: int
    first: int
    hits: int
    samples: tuple

    def estimate(self, mode):
        k = self.early + self.first if mode == "first" else self.whole + self.hits
        return risk(self.n + self.visits, k)


class Root(NamedTuple):
    mode: str
    probes: int
    tail: int
    original: int
    chosen: int
    rows: tuple

    def veto(self, early):
        kept = [
            r for r in self.rows if r.visits and not (r.early if early else r.whole)
        ]
        return vote(kept) if kept else self.original

    def read(self):
        p = {r.action: r.estimate(self.mode) for r in self.rows}
        minimum = min(p.values())
        kept = [r for r in self.rows if r.visits and p[r.action] <= minimum + 0.01]
        if kept:
            return vote(kept)
        return next(a for a in ORDER if p.get(a) == minimum)


def vote(rows):
    return max(rows, key=lambda r: (r.visits, r.mean)).action


def sample_table(s, action, data):
    table = []
    for entry in data.rstrip("/").split("/") if data else ():
        code, count = map(int, entry.split("."))
        packed, hit = divmod(code, 2)
        duration, dest = divmod(packed, 48)
        key = dest, duration, bool(hit)
        require(key in outcomes(s, action) and count > 0, "impossible outcome")
        table.append((*key, count))
    require(
        table == sorted(table) and len({t[:3] for t in table}) == len(table),
        "histogram",
    )
    return tuple(table)


def parse(line):
    label, seed, state, menu, cap, mode, *numbers = line
    seed, s, menu, cap = map(int, (seed, state, menu, cap))
    require(
        label == "risk"
        and s in LIVE
        and menu in (0, 1)
        and cap in CAPS
        and mode in MODES,
        "root",
    )
    probes, visits, tail, original, chosen = map(int, numbers[:5])
    width = 4 + int(menu and 24 <= s <= 33)
    require(
        len(numbers) == 5 + 9 * width
        and 0 <= tail < 24
        and 0 < visits <= cap - probes - tail <= 24 * visits,
        "calls",
    )
    rows = []
    for i in range(5, len(numbers), 9):
        action, k, mean, e, w, n, f, h, data = numbers[i : i + 9]
        a, k, e, w, n, f, h = map(int, (action, k, e, w, n, f, h))
        require(0 <= a < width and 0 <= e <= w <= k and 0 <= f <= h <= n, "bad counts")
        mean = float(mean)
        require((-2400 <= mean <= -1) if k else mean == 0, "bad return")
        require(not w or hazard(s, a) > 0, "impossible command fall")
        require(
            not e or any(d == 1 and hit for _, d, hit in outcomes(s, a)),
            "impossible first fall",
        )
        samples = sample_table(s, a, data)
        require(sum(c for *_, c in samples) == n, "draw total")
        require(sum(c for _, _, hit, c in samples if hit) == h, "command falls")
        require(
            sum(c for _, d, hit, c in samples if d == 1 and hit) == f, "initial falls"
        )
        if mode == "full":
            require(n == 0, "extra samples")
        else:
            require(n > 0, "unaudited command")
        if mode in ("first", "adaptive"):
            require(
                n <= cap // 12 + 6 and (f if mode == "first" else h) <= 1,
                "confidence stop",
            )
        rows.append(Row(a, k, mean, e, w, n, f, h, samples))
    require(sorted(r.action for r in rows) == list(range(width)), "action menu")
    require(
        sum(r.visits for r in rows) == visits and vote(rows) == original,
        "ordinary vote",
    )
    require(
        sum(d * c for r in rows for _, d, _, c in r.samples) == probes, "probe cost"
    )
    require(0 <= probes < cap // 2 + 11, "audit ceiling")
    if mode == "uniform":
        require(
            probes >= cap // 2 and max(r.n for r in rows) - min(r.n for r in rows) <= 1,
            "uniform",
        )
    if mode in ("first", "adaptive") and probes < cap // 2:
        require(
            all(
                (r.first if mode == "first" else r.hits) or r.n == cap // 12 + 6
                for r in rows
            ),
            "early stop",
        )
    root = Root(mode, probes, tail, original, chosen, tuple(rows))
    require(root.read() == chosen, "risk readout")
    return (seed, s, menu, cap, mode), root


def panels(path, first, count):
    with lzma.open(path, "rt") as src:
        for seed, (actual, lines) in zip(
            range(first, first + count),
            groupby(csv.reader(src), key=lambda line: int(line[1])),
            strict=True,
        ):
            require(seed == actual, "seed")
            records = {}
            for key, root in map(parse, lines):
                _, s, menu, cap, mode = key
                k = (menu, cap, mode, s)
                require(k not in records, "duplicate")
                records[k] = root
            require(
                len(records) == len(LIVE) * 2 * len(CAPS) * len(MODES), "missing root"
            )
            for menu in (0, 1):
                for cap in CAPS:
                    yield (
                        seed,
                        menu,
                        cap,
                        {
                            m: tuple(records[menu, cap, m, s] for s in LIVE)
                            for m in MODES
                        },
                    )


def empirical(roots, smooth=True):
    """Pool the same paid audits over starts. No exact edge or reward query."""
    tables = []
    for root in roots:
        actions = []
        for r in sorted(root.rows, key=lambda r: ORDER.index(r.action)):
            require(r.n > 0, "missing sampled model")
            p = risk(r.n, r.hits) if smooth else r.hits / r.n
            edges = []
            for dest, d, hit, c in r.samples:
                # Place the risk charge on observed failure lengths or, when
                # none have failed, on the empirical release-time distribution.
                penalty = p if not r.hits else (p * r.n / r.hits if hit else 0.0)
                edges.append((dest, d, c / r.n, -d - 99 * penalty))
            actions.append((r.action, edges))
        tables.append(actions)
    values = [[0.0] * 48]
    for t in range(1, 65):
        now = [0.0] * 48
        policy = []
        for s, menu in enumerate(tables):
            best = float("-inf")
            selected = None
            for a, edges in menu:
                value = 0.0
                for dest, d, p, reward in edges:
                    value += p * (reward + values[t - d][dest] if d <= t else -t)
                if value > best:
                    best = value
                    selected = a
            now[s] = best
            policy.append(selected)
        values.append(now)
    return tuple(policy)


def policies(roots):
    full = roots["full"]
    return {
        "full": tuple(r.original for r in full),
        "any": tuple(r.veto(True) for r in full),
        "whole": tuple(r.veto(False) for r in full),
        "posterior": tuple(r.chosen for r in full),
        **{m: tuple(r.chosen for r in roots[m]) for m in MODES[1:]},
        "pooled": empirical(roots["adaptive"]),
        "empirical": empirical(roots["adaptive"], False),
        "pooled_uniform": empirical(roots["uniform"]),
    }
