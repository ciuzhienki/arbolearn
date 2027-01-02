"""Paired inference for the registered menu, calibration, and planning contrasts."""

import math
import statistics as st
from functools import cache
from itertools import product

import design as d
import intervals
from draws import ordered
from outcomes import N, gap
from records import BUDGETS, require
from tables import LIMIT, table

COMPARISONS = (
    ("prefix_matched", "all_fixed"),
    ("prefix_fixed", "all_fixed"),
    ("prefix_grid", "all_grid"),
    ("prefix_fixed", "all_grid"),
    ("prefix_fixed", "planner"),
    ("prefix_best", "all_best"),
    ("prefix_best", "planner"),
    ("all_fixed", "planner"),
    ("prefix_grid", "planner"),
)
KEYS = tuple(product(d.SETTINGS, d.c.TASKS, BUDGETS))
TESTS = len(KEYS) * len(COMPARISONS)
TAIL = 0.05 / (2 * TESTS)
ORDER = math.floor(intervals.BOOTSTRAP * TAIL)
CRITICAL = intervals.critical(N, TAIL)


def binomial(count, p):
    if p == 1:
        return 0.0
    if not p:
        return 1.0
    # For p at or above the observed rate, start at the largest mass in the sum.
    current = math.exp(
        math.log(math.comb(N, count))
        + count * math.log(p)
        + (N - count) * math.log1p(-p)
    )
    total = current
    for j in range(count, 0, -1):
        current *= j * (1 - p) / ((N - j + 1) * p)
        total += current
        if current < 1e-20:
            break
    return total


@cache
def upper(count):
    require(0 <= count <= N, "wrong number of severe events")
    if count == N:
        return 1.0
    lo, hi = count / N, 1.0
    for _ in range(70):
        p = (lo + hi) / 2
        if binomial(count, p) > 2 * TAIL:
            lo = p
        else:
            hi = p
    return hi


def location(setting, gaps):
    i = gaps.index(min(gaps))
    panel = "a" if i < N // 2 else "b"
    return (panel if setting == "steady" else "late_" + panel, 1 + i % (N // 2))


def stats(setting, task, live, start, percentiles):
    require(len(live) == len(start) == N, "wrong fit count")
    a, b = st.fmean(live[: N // 2]), st.fmean(live[N // 2 :])
    avg = st.fmean(live)
    se = st.stdev(live) / math.sqrt(N)
    low, high = avg - CRITICAL * se, avg + CRITICAL * se
    gain = se > 0 and min(a, b, low, percentiles[0]) > 0
    harm = se > 0 and max(a, b, high, percentiles[1]) < 0
    severe = sum(min(x, y) < -LIMIT[task] for x, y in zip(live, start, strict=True))
    bound = upper(severe)
    wins, ties, losses, worst = intervals.counts(live)
    panel, index = location(setting, live)
    reset_panel, offset = location(setting, start)
    return {
        "a": a,
        "b": b,
        "delta": avg,
        "se": se,
        "low": low,
        "high": high,
        "boot_low": percentiles[0],
        "boot_high": percentiles[1],
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "worst": worst,
        "panel": panel,
        "offset": index,
        "bottom5": st.fmean(sorted(live)[: math.ceil(0.05 * N)]),
        "reset_delta": st.fmean(start),
        "reset_losses": sum(v < 0 for v in start),
        "reset_worst": min(start),
        "reset_panel": reset_panel,
        "reset_offset": offset,
        "severe_mean": sum(v < -LIMIT[task] for v in live),
        "severe_reset": sum(v < -LIMIT[task] for v in start),
        "severe": severe,
        "risk_upper": bound,
        "gain": int(gain),
        "harm": int(harm),
        "passes": int(gain and bound < 0.05),
    }


def gates(tests):
    require(len(tests) == TESTS, "missing comparison")
    data = []
    totals = [0] * 8
    for key in KEYS:
        cell = [tests[*key, *pair] for pair in COMPARISONS]
        support = all(item["passes"] for item in cell[:4])
        row = [
            sum(x["gain"] for x in cell),
            sum(x["harm"] for x in cell),
            sum(x["risk_upper"] < 0.05 for x in cell),
            sum(x["passes"] for x in cell),
            int(support),
            int(support and cell[4]["passes"]),
            cell[5]["gain"],
            cell[6]["gain"],
        ]
        totals = [a + b for a, b in zip(totals, row, strict=True)]
        data.append((*key, *row))
    data.append(("all", "both", "both", *totals))
    return table(
        "setting task updates gains harms risk_clear passes learner beats_plan best_gain best_over_plan",
        data,
    )


def report(cells, pure):
    require(
        TESTS == 108 and ORDER == 46 and upper(29) < 0.05 <= upper(30),
        "incorrect correction or risk limit",
    )
    differences = {}
    means = {}
    for key in KEYS:
        group = cells[key]
        require(len(group) == N, "incomplete comparisons")
        for left, right in COMPARISONS:
            rows = [(v[left], v[right]) for v in group]
            live = tuple(gap(x.mean, y.mean) for x, y in rows)
            start = tuple(gap(x.start, y.start) for x, y in rows)
            name = (*key, left, right)
            differences[name] = (live, start)
            means[name] = (
                st.fmean(x.mean for x, y in rows),
                st.fmean(y.mean for x, y in rows),
            )
    vectors = list(dict.fromkeys(x for x, y in differences.values()))
    run = ordered.python if pure else ordered.rust
    percentiles = run(vectors, intervals.SEED, intervals.BOOTSTRAP, ORDER)
    bounds = dict(zip(vectors, percentiles, strict=True))
    tests = {}
    rows = []
    for key, (live, start) in differences.items():
        tests[key] = stats(*key[:2], live, start, bounds[live])
        rows.append((*key, N, *means[key], *tests[key].values()))
    header = "setting task updates left right fits left_mean right_mean " + " ".join(
        next(iter(tests.values()))
    )
    return {"summary.tsv": table(header, rows), "gates.tsv": gates(tests)}
