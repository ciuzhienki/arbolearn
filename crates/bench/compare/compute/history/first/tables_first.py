"""Use one paired history per task, and common triplets for resampling."""

import itertools
import math
import statistics as st
from functools import cache
from operator import itemgetter

from world import (
    COUNT,
    EPS,
    METHODS,
    REGIMES,
    TASKS,
    N,
    collect,
    process,
    require,
    roles,
)

# isort: split
from intervals import critical, inverse

PAIRS = list(itertools.combinations(METHODS, 2))
ALPHA = 0.05 / len(METHODS)
SCREEN = critical(N, ALPHA)
MARGINAL = critical(N, 0.025)
ADJUSTED = critical(N, 0.025 / (len(PAIRS) * len(TASKS) * 2 * len(REGIMES)))


def table(header, rows):
    names = header.split()
    require(len(names) == len(set(names)), "duplicate field")
    out = ["\t".join(names)]
    for row in rows:
        require(len(row) == len(names), "table width")
        out.append(
            "\t".join(f"{v:.10f}" if isinstance(v, float) else str(v) for v in row)
        )
    return "\n".join(out) + "\n"


@cache
def upper(k, n=N, alpha=ALPHA):
    require(0 <= k <= n, "binomial count")
    if k == n:
        return 1.0
    weights = [math.comb(n, i) for i in range(k + 1)]
    return inverse(
        lambda p: math.fsum(
            w * p**i * (1 - p) ** (n - i) for i, w in enumerate(weights)
        ),
        alpha,
        1.0,
    )


def boundary(values):
    limit = len(values) // 10
    require(10 * limit == len(values) and limit > 0, "lower tenth")
    cutoff = sorted(values)[limit - 1]
    fraction = (limit - sum(v < cutoff for v in values)) / values.count(cutoff)
    return [1.0 if v < cutoff else fraction if v == cutoff else 0.0 for v in values]


def bottom(v):
    # All uses have integral tail mass. Tied boundary values contribute equally.
    return st.fmean(sorted(v)[: len(v) // 10])


def sections(values, op):
    return op(values[:COUNT]), op(values[COUNT:])


def difference(x, y):
    return x - y if abs(x - y) > EPS else 0.0


def changes(x, y):
    return [difference(a, b) for a, b in zip(x, y, strict=True)]


def uncertainty(x):
    return st.stdev(x) / math.sqrt(len(x))


def interval(v):
    require(len(v) == 2000, "bootstrap count")
    x = sorted(v)
    return x[50], x[-51]


class Column:
    def __init__(self, task, regime, rows):
        m = process(task, regime)
        self.env = m
        values, all_states, worst, hits = zip(*rows, strict=True)
        self.raw = values
        self.all = st.fmean(all_states)
        self.worst = max(worst)
        self.hits = st.fmean(hits)
        self.regret = [m.top - x for x in values]
        self.z = [(x - m.uniform) / m.gap for x in values]
        self.high = [g >= m.gap / 2 for g in self.regret]
        self.weights = boundary(values)
        require(abs(math.fsum(self.weights) - N / 10) < EPS, "tail mass")
        self.bootstrap = []

    def describe(self):
        v = self.raw
        k = sum(self.high)
        return (
            self.env.top,
            self.env.uniform,
            st.fmean(v),
            uncertainty(v),
            *sections(v, st.fmean),
            min(v),
            bottom(v),
            *sections(v, bottom),
            *interval(self.bootstrap),
            st.fmean(self.z),
            bottom(self.z),
            self.all,
            self.worst,
            self.hits,
            st.fmean(self.regret),
            sum(g >= 0.025 for g in self.regret),
            sum(g >= 0.05 for g in self.regret),
            k,
            k / N,
            upper(k, N, 0.05),
            upper(k),
        )


def bootstrap(data, root):
    draw = collect.Source(roles(root, "bootstrap", 0), "resample", 2000 * N)
    columns = [v for rows in data.values() for v in rows.values()]
    for _ in range(2000):
        select = itemgetter(*(draw.below(N) for _ in range(N)))
        for c in columns:
            c.bootstrap.append(bottom(select(c.raw)))


def contrast(a, b):
    v = changes(a.raw, b.raw)
    delta = st.fmean(v)
    se = uncertainty(v)
    overlap = math.fsum(min(x, y) for x, y in zip(a.weights, b.weights, strict=True))
    counts = [0] * 4
    for x, y in zip(a.high, b.high, strict=True):
        counts[int(x) + 2 * int(y)] += 1
    return (
        delta,
        se,
        delta - MARGINAL * se,
        delta + MARGINAL * se,
        delta - ADJUSTED * se,
        delta + ADJUSTED * se,
        sum(x > 0 for x in v),
        v.count(0),
        sum(x < 0 for x in v),
        min(v),
        max(v),
        bottom(v),
        bottom([-u for u in v]),
        sum(x <= -0.025 for x in v),
        sum(x >= 0.025 for x in v),
        bottom(a.raw) - bottom(b.raw),
        *interval(changes(a.bootstrap, b.bootstrap)),
        overlap,
        *counts,
    )


def cross(x, y):
    def counts(sign):
        p = [sign * v >= 0.025 for v in x]
        q = [sign * v >= 0.025 for v in y]
        both = sum(a and b for a, b in zip(p, q, strict=True))
        return sum(p), sum(q), both, sum(p) + sum(q) - both

    return *counts(-1), *counts(1)


def guards(data, width, method):
    worst_mean = worst_tail = math.inf
    high = delta = -math.inf
    for (task, k, regime), group in data.items():
        if k != width:
            continue
        a = group[method]
        risk = sum(a.high)
        high = max(high, risk)
        for label, b in group.items():
            if label == method:
                continue
            worst_mean = min(worst_mean, st.fmean(changes(a.z, b.z)))
            worst_tail = min(worst_tail, bottom(a.z) - bottom(b.z))
            delta = max(delta, risk - sum(b.high))
    return (
        worst_mean,
        worst_tail,
        high,
        upper(high),
        delta,
        int(
            worst_mean >= -0.02
            and worst_tail >= -0.05
            and delta <= N * 0.025
            and upper(high) < 0.10
        ),
    )


def decision(data):
    summary = []
    pairs = []
    for x in METHODS:
        rows = []
        for y in METHODS:
            if x == y:
                continue
            cell = [
                changes(data[t, 1, "source"][x].z, data[t, 1, "source"][y].z)
                for t in TASKS
            ]
            triplets = [st.fmean(u) for u in zip(*cell, strict=True)]
            gain = st.fmean(triplets)
            se = uncertainty(triplets)
            a, b = sections(triplets, st.fmean)
            low = gain - SCREEN * se
            passes = int(gain > 0.02 and low > 0 and min(a, b) > 0)
            rows.append((y, gain, low, a, b, passes))
            pairs.append(
                (x, y, N, *(st.fmean(u) for u in cell), gain, se, low, a, b, passes)
            )
        control, minimum, *_ = min(rows, key=lambda r: r[1])
        primary = guards(data, 1, x)
        wide = guards(data, 2, x)
        ok = int(all(r[-1] for r in rows))
        summary.append(
            (
                x,
                control,
                minimum,
                min(r[2] for r in rows),
                min(min(r[3], r[4]) for r in rows),
                ok,
                *primary,
                *wide,
                int(ok and primary[-1]),
            )
        )
    require(sum(s[-1] for s in summary) <= 1, "multiple candidates")
    return summary, pairs


def report(sample, root):
    data = {}
    for t in TASKS:
        require(len(sample[t]) == N, "history count")
        for k in (1, 2):
            for j, g in enumerate(REGIMES):
                data[t, k, g] = {
                    m: Column(t, g, [row[k - 1][j][i] for row in sample[t]])
                    for i, m in enumerate(METHODS)
                }
    bootstrap(data, root)
    summary, screen = decision(data)
    policies = []
    pairs = []
    risk = []
    for key, group in data.items():
        for name, c in group.items():
            policies.append((*key, name, N, *c.describe()))
        for x, y in PAIRS:
            pairs.append((*key, x, y, N, *contrast(group[x], group[y])))
            t, w, g = key
            if g == "source":
                shift = data[t, w, "shift"]
                risk.append(
                    (
                        t,
                        w,
                        x,
                        y,
                        N,
                        *cross(
                            changes(group[x].raw, group[y].raw),
                            changes(shift[x].raw, shift[y].raw),
                        ),
                    )
                )
    return {
        "policies.tsv": table(
            "task visible dynamics method n optimal uniform mean se block_a block_b worst low10 low10_a low10_b low10_lo low10_hi mean_z low10_z all_starts worst_start_regret hits_of_48 mean_regret regret025 regret050 high high_rate upper95 upper_screen",
            policies,
        ),
        "pairs.tsv": table(
            "task visible dynamics left right n mean se low high adjusted_low adjusted_high wins ties losses worst best paired_low10 reverse_low10 severe gains tail_diff tail_lo tail_hi shared_tail high_neither high_left_only high_right_only high_both",
            pairs,
        ),
        "joint.tsv": table(
            "task visible left right n loss_source loss_shift loss_both loss_either gain_source gain_shift gain_both gain_either",
            risk,
        ),
        "source.tsv": table(
            "candidate control n recovery throughput buffer mean_z se lower block_a block_b advantage",
            screen,
        ),
        "summary.tsv": table(
            "method strongest min_gain min_lower min_block advantage min_cell min_tail max_high max_upper max_excess safe wide_min_cell wide_min_tail wide_max_high wide_max_upper wide_max_excess wide_safe continue",
            summary,
        ),
    }
