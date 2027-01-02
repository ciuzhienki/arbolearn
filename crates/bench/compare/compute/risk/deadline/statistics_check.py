"""Paired block intervals, conservative sensitivity, and individual severe gates."""

import math
import random
from collections import defaultdict
from functools import cache
from statistics import NormalDist, fmean, stdev

from build import CAPS, require, table

ALPHA = 0.05 / 3
Z = NormalDist().inv_cdf(1 - ALPHA)
TERMS = ("reward", "goal", "any", "repeat", "two", "shortfall", "idle", "priced")
BASELINES = ("paired", "tuned", "feedback", "literal")
ZERO = ("zero", "zeroRoute", "zeroRefresh", "zeroFree")
LABELS = BASELINES + ZERO


def minimum_gain(label, cap):
    if label == "paired":
        return 0.0
    if label == "literal" or label in ZERO:
        return max(0.1, cap * 0.01 / 20)
    return 0.1


MARGIN = (0.0, -0.001, 0.005, 0.0025, 0.0025, 0.25, 0.5, 0.0)


def cdf(n, k, p):
    if p <= 0:
        return 1.0
    if p >= 1:
        return float(n == k)
    # Sum the shorter side when the candidate is close to an endpoint.
    if k > n // 2:
        return 1 - cdf(n, n - k - 1, 1 - p)
    term = (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )
    if p < (k + 1) / (n + 1) and term < -40:
        return 1.0
    value = total = math.exp(term)
    for i in range(k, 0, -1):
        value *= i * (1 - p) / ((n + 1 - i) * p)
        total += value
    return total


@cache
def upper(n, k):
    require(0 <= k <= n and n > 0, "binomial count")
    if k == n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log(ALPHA) / n)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        if cdf(n, k, p) > ALPHA:
            lo = p
        else:
            hi = p
    return hi


def lower_tail(data):
    a = sorted(data)
    width = len(a) * 0.05
    i = int(width)
    return (sum(a[:i]) + (width - i) * a[i]) / width


def bootstrap(series):
    require(len(series) == 3 and all(len(x) == 2048 for x in series), "bootstrap size")
    rng = random.Random(873510931)
    all_means = [[], [], []]
    for _ in range(4096):
        indices = [
            offset + rng.getrandbits(10) for offset in (0, 1024) for _ in range(1024)
        ]
        for values, store in zip(series, all_means, strict=True):
            store.append(sum(values[i] for i in indices) / 2048)
    return [sorted(x)[67] for x in all_means]


def changes(x, y):
    delta = [x[i] - y[i] for i in (0, 1, 2, 3, 4, 5, 9)]
    return (*delta, delta[0] + 105 * delta[1])


class Cell:
    def __init__(self):
        self.n = 0
        self.sums = [0.0] * 8
        self.bad = self.cost = self.miss = 0
        self.end = self.end_cost = self.end_miss = 0.0
        self.worst = self.lowest = 0.0
        self.traces = {}

    def add(self, delta, d, y, key):
        self.n += 1
        for i, z in enumerate(delta):
            self.sums[i] += z
        cost = delta[0] < -10
        miss = delta[1] < -0.1
        self.bad += cost or miss
        self.cost += cost
        self.miss += miss
        for j, w in enumerate((1 - d.weight, d.weight)):
            hit = d.ends[j] - y[0] < -10
            low = d.ends[2 + j] - y[1] < -0.1
            self.end += w * (hit or low)
            self.end_cost += w * hit
            self.end_miss += w * low
        if delta[0] < self.worst:
            self.worst = delta[0]
            self.traces["reward"] = (self.worst, *key)
        if delta[1] < self.lowest:
            self.lowest = delta[1]
            self.traces["goal"] = (self.lowest, *key)

    def summarize(self):
        require(self.n == 2048, "cell size")
        means = [s / self.n for s in self.sums]
        u = upper(self.n, self.bad)
        flags = (
            means[0] < -0.5,
            means[1] < -0.002,
            means[2] > 0.01,
            means[4] > 0.005,
            u >= 0.005,
            self.end / self.n > 0.005,
        )
        return [
            *means[:5],
            self.bad,
            self.cost,
            self.miss,
            u,
            self.end / self.n,
            self.end_cost / self.n,
            self.end_miss / self.n,
            self.worst,
            self.lowest,
        ], flags


def gates(blocks, cells, ledger):
    bands = [
        [
            "budget",
            "contrast",
            "family",
            "band",
            "deadline",
            *TERMS[:5],
            "severe",
            "loss",
            "miss",
            "upper",
            "endpoint",
            "end_loss",
            "end_miss",
            "worst",
            "lowest",
            "blocked",
        ]
    ]
    reports = [bands.copy() for _ in range(3)]
    flags = defaultdict(lambda: [0] * 6)
    traces = {}
    for key, cell in sorted(cells.items()):
        cap, label, family, band, h = key
        values, violations = cell.summarize()
        check = flags[cap, label, band == 3]
        for j, v in enumerate(violations):
            check[j] += v
        row = [*key, *values, sum(violations)]
        reports[2 if label in ZERO else int(label != "paired")].append(row)
        for name, worst in cell.traces.items():
            idx = (cap, label, band == 3, name)
            item = (*worst, family, band, h)
            if idx not in traces or item < traces[idx]:
                traces[idx] = item
    summary = [
        [
            "budget",
            "contrast",
            "empirical",
            "return_b1",
            "return_b2",
            "changed",
            "sensitivity",
            "bootstrap",
            "worst5",
            "guard",
            "reason",
            *[f"{name}_{k}" for name in TERMS for k in ("mean", "bound")],
        ]
    ]
    panels = [["budget", "contrast", "panel", *TERMS]]
    winners = {}
    boot = dict(
        zip(
            CAPS,
            bootstrap([[x[0] / 30 for x in blocks[cap, "paired"]] for cap in CAPS]),
            strict=True,
        )
    )
    for key, data in sorted(blocks.items()):
        cap, label = key
        require(len(data) == 2048, "block count")
        columns = [[v / 30 for v in a] for a in zip(*data, strict=True)]
        limits = []
        vetoes = []
        for j, series in enumerate(columns):
            sd = stdev(series)
            lower = j in (0, 1, 7)
            target = MARGIN[j]
            if label != "paired" and j == 0:
                target = minimum_gain(label, cap)
            average = fmean(series)
            bound = average + (-1 if lower else 1) * Z * sd / math.sqrt(len(data))
            limits.extend((average, bound))
            if sd == 0 or (bound <= target if lower else bound >= target):
                vetoes.append(TERMS[j])
        values = columns[0]
        direction = []
        for j in range(2):
            row = [fmean(v[1024 * j : 1024 * j + 1024]) for v in columns]
            panels.append([cap, label, j + 1, *row])
            direction.append(row[0])
        changed = sum(abs(v) > 1e-8 for v in values)
        if changed < 10 or min(direction) <= 0:
            vetoes.append("direction")
        if ledger.blocked(cap, label):
            vetoes.append("solver")
        if label != "paired" and ledger.mean(cap, "tuned") >= 32:
            vetoes.append("work")
        guard = flags[cap, label, False]
        if any(guard):
            vetoes.append("cells")
        winners[key] = not vetoes
        sensitivity = fmean(values) - 1332 * math.sqrt(
            -math.log(ALPHA) / (2 * len(values))
        )
        summary.append(
            [
                cap,
                label,
                int(not vetoes),
                *direction,
                changed,
                sensitivity,
                boot[cap] if label == "paired" else "NA",
                lower_tail(values),
                ",".join(map(str, guard)),
                ",".join(vetoes) or "-",
                *limits,
            ]
        )
    cases = [
        [
            "budget",
            "contrast",
            "shift",
            "metric",
            "loss",
            "panel",
            "task",
            "family",
            "band",
            "deadline",
        ]
    ]
    cases.extend(
        [*idx[:2], int(idx[2]), idx[3], *item] for idx, item in sorted(traces.items())
    )
    final = [
        [
            "budget",
            "empirical",
            "practical_scenario",
            "shift_paired_screen",
            "shift_tuned_screen",
            "preparation_fallbacks",
            "ordinary_fallbacks",
            "shift_fallbacks",
            "shared_fallbacks",
            "tuned_fallbacks",
            "shift_shared_fallbacks",
            "shift_tuned_fallbacks",
            "shared_solves",
            "tuned_solves",
            "shift_paired_counts",
            "shift_tuned_counts",
        ]
    ]
    for cap in CAPS:
        expected = LABELS if cap else BASELINES
        passed = all(winners[cap, name] for name in expected)
        transfer = flags[cap, "paired", True]
        tuned = flags[cap, "tuned", True]
        final.append(
            [
                cap,
                int(winners[cap, "paired"]),
                int(passed),
                int(not any(transfer) and not ledger.failed[cap, 1, "shared"]),
                int(not any(tuned) and not ledger.failed[cap, 1, "tuned"]),
                ledger.preparation[cap],
                ledger.failed[cap, 0, "all"],
                ledger.failed[cap, 1, "all"],
                ledger.failed[cap, 0, "shared"],
                ledger.failed[cap, 0, "tuned"],
                ledger.failed[cap, 1, "shared"],
                ledger.failed[cap, 1, "tuned"],
                ledger.mean(cap, "shared"),
                ledger.mean(cap, "tuned"),
                ",".join(map(str, transfer)),
                ",".join(map(str, tuned)),
            ]
        )
    return {
        "effects.tsv": table(summary),
        "panels.tsv": table(panels),
        "cells.tsv": table(reports[0]),
        "screens.tsv": table(reports[1]),
        "zero.tsv": table(reports[2]),
        "cases.tsv": table(cases),
        "decisions.tsv": table(final),
    }


def descriptive(rows):
    labels = ["budget", "shift", "pair", "reward_b1", "reward_b2"]
    labels.extend(f"{name}_{part}" for name in TERMS for part in ("mean", "lo", "hi"))
    out = [labels]
    for (cap, shift, pair), data in sorted(rows.items()):
        width = 10 if shift else 30
        interval = []
        series = [v[0] / width for v in data]
        for values in zip(*data, strict=True):
            center = fmean(values) / width
            margin = Z * stdev(values) / math.sqrt(2048) / width
            interval.extend((center, center - margin, center + margin))
        out.append(
            [cap, shift, pair, fmean(series[:1024]), fmean(series[1024:]), *interval]
        )
    return table(out)
