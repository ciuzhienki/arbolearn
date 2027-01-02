"""Paired return and harm summaries at the law level."""

import itertools
import math
import statistics
from array import array
from collections import defaultdict
from statistics import fmean

from site_data import BUDGETS, FAMILIES, METHODS, PAIRS, PANELS, TIE, require, text
from verify_sites import SITES

ALPHA = 0.015 / 32
Z = statistics.NormalDist().inv_cdf(1 - 0.02 / 16)
SEVERE = 0.025
LOCAL = 0.1
USEFUL = 0.0005
PRIMARY = PAIRS[:2]
DIAGNOSTICS = (
    *PAIRS,
    "RA",
    "TA",
    "TB",
    "KB",
    "BU",
    "GU",
    "HU",
    "MU",
    "AV",
    "AS",
    "BP",
    "BL",
)
SETTINGS = tuple(itertools.product(FAMILIES, BUDGETS))


def upper(k, n):
    """Solve Pr[Binomial(n,p) <= k] = ALPHA via stable backward summation."""
    require(0 <= k <= n and n > 0, "bad event count")
    if k == n:
        return 1.0
    if not k:
        return -math.expm1(math.log(ALPHA) / n)
    factor = math.log(math.comb(n, k))
    low, high = k / n, 1.0
    for _ in range(55):
        p = (low + high) / 2
        if p == 1.0:
            break
        log_peak = factor + k * math.log(p) + (n - k) * math.log1p(-p)
        total = term = 1.0
        for i in range(k, 0, -1):
            term *= i * (1 - p) / ((n - i + 1) * p)
            total += term
            if term < 1e-18:
                break
        if log_peak + math.log(total) > math.log(ALPHA):
            low = p
        else:
            high = p
    return high


def risk(k, n, threshold):
    lo = 1 - upper(n - k, n)
    hi = upper(k, n)
    return (k, k / n, lo, hi, int(hi < threshold), int(lo > threshold))


def decision(lo, hi, panels, passed, reverse):
    if lo is None:
        return "unresolved"
    if lo > USEFUL and min(panels) > 0 and passed:
        return "gain"
    if hi < -USEFUL and max(panels) < 0 and reverse:
        return "loss"
    if -USEFUL < lo <= hi < USEFUL and passed and reverse:
        return "equivalent"
    return "unresolved"


class Pool:
    """Keep numeric margins and counts without retaining each policy."""

    def __init__(self):
        self.laws = []
        self.data = defaultdict(lambda: array("d"))

    def append(self, row):
        job = row.job
        radius = job.radius
        center = job.center
        near = [i for i, x in enumerate(SITES) if abs(x - center) < radius]
        require(near and job.panel in ("validation", "a", "b"), "invalid unit")
        self.laws.append((job.panel, job.index, "narrow" if radius < 0.1 else "wide"))
        self.data["best"].append(row.best)
        for method, a in row.arms.items():
            self.data[method].append(a.value)
            self.data[method, "local"].append(a.gap)
            self.data[method, "observed"].append(21 - a.counts.count(0))
            self.data[method, "near"].append(
                sum(a.counts[i] for i in near) / row.budget
            )
        for pair in DIAGNOSTICS:
            a, b = (row.arms[k] for k in pair)
            self.data[pair, "match"].append(a.counts == b.counts)
            self.data[pair, "policy"].append(a.actions == b.actions)
            if pair in PAIRS:
                e = row.local[pair]
                self.data[pair, "loss"].append(e.decline)
                self.data[pair, "gain"].append(e.high)
                self.data[pair, "location"].append(e.low_index)
                self.data[pair, "other"].append(e.high_index)

    def indices(self, scope):
        rows = [
            i for i, (_, _, width) in enumerate(self.laws) if scope in ("all", width)
        ]
        require(rows, "empty group")
        return rows

    def matrix(self, key, scope):
        ix = self.indices(scope)
        n = len(ix)
        optimum = fmean(self.data["best"][i] for i in ix)
        for m in METHODS:
            v = fmean(self.data[m][i] for i in ix)
            bad = sum(self.data["best"][i] - self.data[m][i] >= SEVERE for i in ix)
            local = [self.data[m, "local"][i] for i in ix]
            observed = fmean(self.data[m, "observed"][i] for i in ix)
            near = [self.data[m, "near"][i] for i in ix]
            yield (
                *key,
                scope,
                m,
                n,
                v,
                optimum,
                optimum - v,
                bad,
                fmean(local),
                max(local),
                sum(x >= LOCAL for x in local),
                observed,
                near.count(0.0),
                fmean(near),
            )


def change(pool, pair, ix):
    def untie(x):
        return 0.0 if abs(x) <= TIE else x

    a, b = pair
    return [untie(pool.data[a][i] - pool.data[b][i]) for i in ix]


def diagnostics(pool, key, scope):
    ix = pool.indices(scope)
    for pair in DIAGNOSTICS:
        d = change(pool, pair, ix)
        local = ("", "")
        if pair in PAIRS:
            local = tuple(
                sum(pool.data[pair, field][i] >= LOCAL for i in ix)
                for field in ("loss", "gain")
            )
        yield (
            *key,
            scope,
            pair,
            len(d),
            fmean(d),
            min(d),
            max(d),
            sum(x <= -SEVERE for x in d),
            sum(x >= SEVERE for x in d),
            *local,
            int(sum(pool.data[pair, "match"][i] for i in ix)),
            int(sum(pool.data[pair, "policy"][i] for i in ix)),
        )


def contrast(pool, key, pair):
    ix = pool.indices("all")
    d = change(pool, pair, ix)
    n = len(d)
    require(
        n == PANELS["a"] + PANELS["b"]
        and all(
            (p, i) == (panel, index)
            for (p, i, _), (panel, index) in zip(
                pool.laws,
                ((p, j) for p in ("a", "b") for j in range(PANELS[p])),
                strict=True,
            )
        ),
        "panel order",
    )
    m = fmean(d)
    sd = statistics.stdev(d)
    half = Z * sd / math.sqrt(n)
    lo, hi = (m - half, m + half) if sd else (None, None)
    panels = fmean(d[: n // 2]), fmean(d[n // 2 :])
    worst = pool.data[pair, "loss"]
    opposite = pool.data[pair, "gain"]
    risks = []
    for k, v in enumerate((d, [-x for x in d])):
        local = opposite if k else worst
        direct = pair[::-1] if k else pair
        risks.append(
            (*key, direct, "overall", n, *risk(sum(x <= -SEVERE for x in v), n, 0.01))
        )
        risks.append(
            (*key, direct, "local", n, *risk(sum(x >= LOCAL for x in local), n, 0.05))
        )
    passed = all(x[-2] for x in risks[:2])
    reverse = all(x[-2] for x in risks[2:])
    verdict = decision(lo, hi, panels, passed, reverse)
    entry = (
        *key,
        pair,
        n,
        *panels,
        m,
        sd,
        lo if sd else "",
        hi if sd else "",
        int(sd > 0 and hi < USEFUL),
        int(sd > 0 and lo > -USEFUL),
        int(passed),
        int(reverse),
        verdict,
    )
    cases = []
    for k, v in enumerate((d, [-x for x in d])):
        losses = opposite if k else worst
        loc = "other" if k else "location"
        low = min(ix, key=v.__getitem__)
        high = max(ix, key=losses.__getitem__)
        cases.append(
            (
                *key,
                pair[::-1] if k else pair,
                min(v),
                *pool.laws[low],
                fmean(sorted(v)[:410]),
                losses[high],
                *pool.laws[high],
                int(pool.data[pair, loc][high]),
                fmean(sorted(losses, reverse=True)[:410]),
            )
        )
    return entry, risks, cases


MATRIX = (
    "family",
    "sweeps",
    "radius",
    "method",
    "laws",
    "return",
    "optimal",
    "regret",
    "overall_regret_events",
    "mean_worst_regret",
    "worst_regret",
    "local_regret_events",
    "sites",
    "missed",
    "fraction_inside",
)


def validation(groups):
    rows = [MATRIX]
    for key in SETTINGS:
        require(len(groups[key].laws) == PANELS["validation"], "incomplete validation")
        rows.extend(groups[key].matrix(key, "all"))
    return text(rows)


def summaries(groups):
    matrix = [MATRIX]
    secondary = [
        (
            "family",
            "sweeps",
            "radius",
            "pair",
            "laws",
            "mean",
            "worst",
            "best",
            "declines",
            "gains",
            "local_declines",
            "local_gains",
            "same_counts",
            "same_policy",
        )
    ]
    contrasts = [
        (
            "family",
            "sweeps",
            "pair",
            "laws",
            "a",
            "b",
            "mean",
            "sd",
            "lower",
            "upper",
            "excludes_gain",
            "excludes_loss",
            "both_risks_pass",
            "reverse_pass",
            "verdict",
        )
    ]
    risks = [
        (
            "family",
            "sweeps",
            "pair",
            "event",
            "laws",
            "count",
            "rate",
            "lower",
            "upper",
            "pass",
            "excess",
        )
    ]
    cases = [
        (
            "family",
            "sweeps",
            "pair",
            "minimum",
            "panel",
            "index",
            "radius",
            "tail_410",
            "largest_local_decline",
            "local_panel",
            "local_index",
            "local_radius",
            "position_index",
            "local_tail_410",
        )
    ]
    for key in SETTINGS:
        pool = groups[key]
        for scope in ("all", "narrow", "wide"):
            matrix.extend(pool.matrix(key, scope))
            secondary.extend(diagnostics(pool, key, scope))
        for pair in PRIMARY:
            c, r, w = contrast(pool, key, pair)
            contrasts.append(c)
            risks.extend(r)
            cases.extend(w)
    require(len(contrasts) == 9 and len(risks) == 33, "comparison count")
    return {
        "matrix.tsv": text(matrix),
        "diagnostics.tsv": text(secondary),
        "contrasts.tsv": text(contrasts),
        "risks.tsv": text(risks),
        "cases.tsv": text(cases),
    }
