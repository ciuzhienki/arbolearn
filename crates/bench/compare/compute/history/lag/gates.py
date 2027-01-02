"""Paired returns. Only the independent, conditional stage gets intervals."""

import math
import statistics as st

from design_lag import ALL, BUDGETS, EPS, PAIRS, TASKS, require, text
from results import ALPHA, upper
from stats import SCALE, resampled

TAIL = 0.0125 / 80
Z = st.NormalDist().inv_cdf(1 - TAIL)
DRAWS = 131072
RANK = 20
MARGIN = 0.0005
LIMIT = 0.025


def delta(x, y):
    d = x - y
    return 0.0 if abs(d) <= EPS else d


def se(values):
    return st.stdev(values) / math.sqrt(len(values))


def losses(values):
    return sum(d <= -LIMIT for d in values)


def blocks(values):
    h = len(values) // 2
    return st.fmean(values[:h]), st.fmean(values[h:])


def summary(values):
    n = len(values)
    k = math.ceil(n * 0.05)
    return (
        n,
        st.fmean(values),
        se(values),
        *blocks(values),
        sum(v > 0 for v in values),
        values.count(0.0),
        sum(v < 0 for v in values),
        losses(values),
        sum(v >= LIMIT for v in values),
        min(values),
        max(values),
        st.fmean(sorted(values)[:k]),
    )


def contrasts(rows, n):
    cells = {}
    for task in TASKS:
        for end in BUDGETS:
            v = rows[task, end]
            require(
                len(v) == n and all(len(p) == len(ALL) for p in v), "missing policies"
            )
            for k, (a, b) in enumerate(PAIRS):
                cells[task, end, k] = [delta(p[a], p[b]) for p in v]
    return cells


def screen(cells, task):
    pairs = [[cells[task, t, k] for t in BUDGETS] for k in range(10)]
    require(all(len(v) == 128 for row in pairs for v in row), "screen size")
    combined = [[st.fmean(p) for p in zip(*row, strict=True)] for row in pairs]

    def safe(k):
        return all(losses(v) <= 1 for v in pairs[k])

    def gain(k):
        return safe(k) and all(st.fmean(v) > 0 for v in pairs[k])

    main = combined[0]
    useful = st.fmean(main) > MARGIN + se(main)
    opens = (
        useful
        and min(blocks(main)) > 0
        and gain(0)
        and all(st.fmean(combined[k]) > 0 and safe(k) for k in (1, 2))
    )
    return (
        *summary(main)[:5],
        st.fmean(combined[1]),
        st.fmean(combined[2]),
        int(opens),
        int(all(gain(k) for k in range(3, 7))),
        int(gain(7)),
    )


LABELS = (
    "task",
    "updates",
    "left",
    "right",
    "n",
    "mean",
    "se",
    "first",
    "second",
    "wins",
    "ties",
    "declines",
    "severe",
    "reverse",
    "worst",
    "best",
    "bottom5",
)


def row(key, values):
    task, t, k = key
    a, b = PAIRS[k]
    return (task, t, ALL[a], ALL[b], *summary(values))


def screening(rows):
    cells = contrasts(rows, 128)
    flags = [(task, *screen(cells, task)) for task in TASKS]
    out = [
        (
            "task",
            "n",
            "mean",
            "se",
            "first",
            "second",
            "vs_F",
            "vs_H28",
            "open",
            "tuned",
            "planner",
        ),
        *flags,
    ]
    table = [LABELS, *(row(key, v) for key, v in cells.items())]
    return any(r[-3] for r in flags), text(out), text(table)


def confidence(v, draws):
    require(
        len(v) == 1024 and len(draws) == DRAWS and ALPHA == 0.025 / 40,
        "interval settings",
    )
    mean = st.fmean(v)
    error = se(v)
    scale = SCALE * len(v)
    draws.sort()
    low, high = draws[RANK - 1] / scale, draws[-RANK] / scale
    bound = upper(losses(v), len(v))
    gain = error > 0 and min(blocks(v)) > 0 and min(mean - Z * error, low) > MARGIN
    return (
        mean - Z * error,
        mean + Z * error,
        low,
        high,
        bound,
        int(gain),
        int(gain and bound < 0.01),
    )


def test_results(rows):
    cells = contrasts(rows, 1024)
    draws = resampled(list(cells.values()), DRAWS, 17291)
    out = [
        (
            *LABELS,
            "normal_low",
            "normal_high",
            "bootstrap_low",
            "bootstrap_high",
            "risk_upper",
            "gain",
            "pass",
        )
    ]
    gates = {}
    for (key, v), sums in zip(cells.items(), draws, strict=True):
        interval = confidence(v, sums)
        out.append((*row(key, v), *interval))
        gates[key] = interval[-2:]
    decisions = [("task", "controlled_gain", "neural", "planning")]
    for task in TASKS:

        def passed(stop, column, task=task):
            return int(
                all(gates[task, t, k][column] for t in BUDGETS for k in range(stop))
            )

        decisions.append((task, passed(3, 0), passed(7, 1), passed(8, 1)))
    return text(out), text(decisions)
