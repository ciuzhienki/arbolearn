"""Paired harm contrasts with simultaneous, conservative exact binomial limits."""

import itertools
import math
import statistics
from array import array
from collections import defaultdict
from statistics import fmean

from pilot import FAMILIES
from scale_data import (
    BLIND,
    BUDGETS,
    METHODS,
    PANELS,
    SEVERE,
    VIEWS,
    independent,
    require,
    text,
)

ALPHA = 0.03 / 96
Z = statistics.NormalDist().inv_cdf(1 - 0.02 / 48)
PRIMARY = ("MB", "MF")
PAIRS = (*PRIMARY, "FB", "EB", "ME", "MQ", "MC", "MR", "MP", "PB", "RB")
SETTINGS = tuple(itertools.product(FAMILIES, BUDGETS))
TIE = 1e-10


def upper(k, n):
    require(0 <= k <= n and n > 0, "bad event count")
    if k == n:
        return 1.0
    if not k:
        return -math.expm1(math.log(ALPHA) / n)
    norm = math.log(math.comb(n, k))
    low, high = k / n, 1.0
    for _ in range(55):
        p = (low + high) * 0.5
        if p >= 1:
            break
        peak = norm + k * math.log(p) + (n - k) * math.log1p(-p)
        term = total = 1.0
        for i in range(k, 0, -1):
            term *= i * (1 - p) / ((n - i + 1) * p)
            total += term
            if term < 1e-18:
                break
        if peak + math.log(total) > math.log(ALPHA):
            low = p
        else:
            high = p
    return high


def limits(new, avoided, n):
    require(0 <= new <= n - avoided <= n, "overlapping discordant counts")
    nl, nh = 1 - upper(n - new, n), upper(new, n)
    al, ah = 1 - upper(n - avoided, n), upper(avoided, n)
    return nl, nh, al, ah, al - nh, ah - nl


def discordant(first, second):
    counts = [0] * 4
    for x, y in zip(first, second, strict=True):
        counts[2 * (x >= SEVERE) + (y >= SEVERE)] += 1
    neither, avoided, new, both = counts
    return neither, both, new, avoided


def untie(x):
    return 0.0 if abs(x) <= TIE else x


class Sample:
    def __init__(self):
        self.keys = []
        self.table = defaultdict(lambda: array("d"))
        self.positions = defaultdict(bytearray)
        self.outer = bytearray()

    def add(self, row):
        r = row.radius
        c = row.center
        self.keys.append((row.panel, row.index, "narrow" if r < 0.1 else "wide"))
        self.outer.append(sum(abs(x - c) >= r for x in independent.TARGETS))
        for m, arm in row.arms.items():
            for j, x in enumerate(arm.metrics()):
                self.table[m, j].append(x)
            a, s = arm
            for j, x in enumerate((a.pos, a.outer_pos, s.pos, a.state, s.state)):
                self.positions[m, j].append(x)
            self.table[m, 6].append(a.state_gap)
            self.table[m, 7].append(s.state_gap)

    def indices(self, subset):
        return [i for i, (_, _, r) in enumerate(self.keys) if subset in ("all", r)]

    def check(self, panels):
        expected = ((p, j) for p in panels for j in range(PANELS[p]))
        require(
            all((p, i) == v for (p, i, _), v in zip(self.keys, expected, strict=True)),
            "wrong panel order",
        )


def matrix(sample, key, subset):
    ix = sample.indices(subset)
    outer = [sample.outer[i] for i in ix]
    require(outer and min(outer) > 0, "empty subset")
    for m in METHODS:
        cols = [[sample.table[m, j][i] for i in ix] for j in range(8)]
        yield (
            *key,
            subset,
            m,
            len(ix),
            min(outer),
            max(outer),
            fmean(outer),
            *[fmean(v) for v in cols[:3]],
            *[sum(x >= SEVERE for x in v) for v in cols[3:]],
            *[fmean(v) for v in cols[3:]],
            *[max(v) for v in cols[3:]],
        )


def observations(sample, pair, j, ix):
    l, r = pair
    changes = [untie(sample.table[l, j][i] - sample.table[r, j][i]) for i in ix]
    a = [sample.table[l, j + 3][i] for i in ix]
    b = [sample.table[r, j + 3][i] for i in ix]
    return changes, a, b


def secondary(sample, key, subset):
    ix = sample.indices(subset)
    for p in PAIRS:
        data = []
        for j in range(3):
            changes, a, b = observations(sample, p, j, ix)
            _, _, new, avoided = discordant(a, b)
            data.extend((fmean(changes), new, avoided, (avoided - new) / len(ix)))
        yield *key, subset, p, len(ix), *data


def gates(view, lo, hi, low, high, panels):
    target = 0.01 if view == "all" else -0.01
    mean = lo is not None and lo > -0.0005
    event = low > target and (view != "all" or min(panels) > 0)
    risk_rejected = high <= target
    return tuple(
        map(int, (mean, event, hi is not None and hi <= -0.0005, risk_rejected))
    )


def infer(sample, key, pair, j):
    view = VIEWS[j]
    ix = sample.indices("all")
    changes, a, b = observations(sample, pair, j, ix)
    n = len(changes)
    panels = []
    for start in (0, n // 2):
        group = slice(start, start + n // 2)
        _, _, added, saved = discordant(a[group], b[group])
        panels.append((saved - added) / (n // 2))
    counts = discordant(a, b)
    _, _, new, avoided = counts
    d = (avoided - new) / n
    bounds = limits(new, avoided, n)
    se = math.sqrt(((new + avoided) / n - d * d) / (n - 1))
    mu = fmean(changes)
    sd = statistics.stdev(changes)
    half = sd * Z / math.sqrt(n)
    lo, hi = (mu - half, mu + half) if sd else (None, None)
    flags = gates(view, lo, hi, bounds[-2], bounds[-1], panels)
    header = (*key, pair, view)
    report = (
        *header,
        n,
        mu,
        sd,
        lo if sd else "",
        hi if sd else "",
        *counts,
        d,
        se,
        *panels,
        *bounds,
        *flags,
    )
    worst = min(ix, key=changes.__getitem__)
    details = [
        *header,
        changes[worst],
        *sample.keys[worst],
        fmean(sorted(changes)[:820]),
        sum(x <= -0.025 for x in changes),
    ]
    for m, peaks in zip(pair, (a, b), strict=True):
        i = max(ix, key=peaks.__getitem__)
        details.extend((peaks[i], *sample.keys[i], sample.positions[m, j][i]))
    return report, details, bool(flags[0] and flags[1])


MATRIX = (
    "family",
    "sweeps",
    "radius",
    "method",
    "laws",
    "outside_min",
    "outside_max",
    "outside_mean",
    *VIEWS,
    *(
        f"{k}_{v}"
        for k in ("events", "mean_peak", "maximum")
        for v in (*VIEWS, "state", "smooth_state")
    ),
)
CONTRASTS = (
    "family",
    "sweeps",
    "pair",
    "view",
    "laws",
    "mean",
    "sd",
    "lo",
    "hi",
    "neither",
    "both",
    "new",
    "avoided",
    "reduction",
    "paired_se",
    "a",
    "b",
    "new_lower",
    "new_upper",
    "avoided_lower",
    "avoided_upper",
    "lower",
    "upper",
    "mean_pass",
    "risk_pass",
    "return_excluded",
    "risk_excluded",
    "joint",
    "eligible",
    "recommend",
)
CASES = (
    "family",
    "sweeps",
    "pair",
    "view",
    "worst_change",
    "panel",
    "index",
    "radius",
    "tail_820",
    "declines_025",
    *(
        f"{v}_{k}"
        for v in ("first", "second")
        for k in ("regret", "panel", "index", "radius", "position")
    ),
)
OTHER = (
    "family",
    "sweeps",
    "radius",
    "pair",
    "laws",
    *(f"{k}_{v}" for v in VIEWS for k in ("mean", "new", "avoided", "reduction")),
)


def validation(groups):
    rows = [MATRIX]
    for key in SETTINGS:
        sample = groups[key]
        sample.check(("validation",))
        rows.extend(matrix(sample, key, "all"))
    return text(rows)


def summarize(groups, eligibility):
    primary = [CONTRASTS]
    cases = [CASES]
    scores = [MATRIX]
    others = [OTHER]
    for key in SETTINGS:
        sample = groups[key]
        sample.check(BLIND)
        for subset in ("all", "narrow", "wide"):
            scores.extend(matrix(sample, key, subset))
            others.extend(secondary(sample, key, subset))
        conclusions = {p: [infer(sample, key, p, j) for j in range(3)] for p in PRIMARY}
        success = {p: all(r[-1] for r in rows) for p, rows in conclusions.items()}
        eligible = eligibility[key[1], "M"]
        valid = eligible and all(success.values())
        for p, rows in conclusions.items():
            for report, d, _ in rows:
                primary.append((*report, int(success[p]), int(eligible), int(valid)))
                cases.append(d)
    require(len(primary) == 25 and len(cases) == 25, "primary count")
    across = int(all(line[-1] for line in primary[1:]))
    primary = [
        (*primary[0], "recommend_all"),
        *((*line, across) for line in primary[1:]),
    ]
    outputs = {
        "matrix.tsv": scores,
        "diagnostics.tsv": others,
        "cases.tsv": cases,
        "contrasts.tsv": primary,
    }
    for rows in outputs.values():
        require(all(len(r) == len(rows[0]) for r in rows), "ragged summary")
    return {k: text(v) for k, v in outputs.items()}
