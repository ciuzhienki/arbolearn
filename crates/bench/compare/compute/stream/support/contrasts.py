"""Paired cluster intervals and separate exact checks on severe losses."""

import math
import statistics as st
import sys
from functools import cache
from itertools import product
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))

import intervals
from cohort import BLIND, BUDGETS, TASKS, TOL, require
from tables import LIMIT, table

METHODS = ("pooled", "repeated")
FIXED_CONTROLS = ("fixed", "grid", "uniform", "exchange")
CONTROLS = (*FIXED_CONTROLS, "planner")
COMPARISONS = (*product(METHODS, CONTROLS), ("repeated", "pooled"))
TESTS = len(COMPARISONS) * len(BUDGETS) * len(TASKS)
TAIL = 0.05 / (2 * TESTS)
N = sum(BLIND.values())
PAIRS = N // 2
CUTOFF = math.floor(intervals.BOOTSTRAP * TAIL)


def event_cdf(count, rate):
    return math.fsum(
        math.comb(PAIRS, i) * rate**i * (1 - rate) ** (PAIRS - i)
        for i in range(count + 1)
    )


@cache
def upper(count):
    require(0 <= count <= PAIRS, "risk count")
    if count == PAIRS:
        return 1.0
    return intervals.inverse(lambda p: event_cdf(count, p), 2 * TAIL, 1.0)


def delta(left, right):
    gap = left - right
    return 0.0 if abs(gap) <= TOL else gap


def risk(gaps, resets, bound):
    require(len(gaps) == len(resets) == N, "wrong panel sizes")
    live = [g < -bound for g in gaps]
    reset = [g < -bound for g in resets]
    either = [a or b for a, b in zip(live, reset, strict=True)]
    marked = sum(a or b for a, b in zip(either[::2], either[1::2], strict=True))
    return {
        "severe_mean": sum(live),
        "severe_reset": sum(reset),
        "severe": sum(either),
        "severe_pairs": marked,
        "risk_upper": upper(marked),
    }


def location(changes):
    i = changes.index(min(changes))
    return ("a", i + 1) if i < BLIND["a"] else ("b", i + 1 - BLIND["a"])


def inference(gaps, resets, bound, percentiles):
    severe = risk(gaps, resets, bound)
    clusters = intervals.clusters(gaps)
    a = st.fmean(clusters[: BLIND["a"] // 2])
    b = st.fmean(clusters[BLIND["a"] // 2 :])
    center = st.fmean(clusters)
    se = st.stdev(clusters) / math.sqrt(PAIRS)
    half = intervals.critical(PAIRS, TAIL) * se
    low, high = center - half, center + half
    gain = se > 0 and min(a, b, low, percentiles[0]) > 0
    harm = se > 0 and max(a, b, high, percentiles[1]) < 0
    wins, ties, losses, worst = intervals.counts(gaps)
    panel, index = location(gaps)
    first, offset = location(resets)
    return {
        "a": a,
        "b": b,
        "delta": center,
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
        "bottom5": st.fmean(sorted(gaps)[: math.ceil(0.05 * N)]),
        "reset_delta": st.fmean(resets),
        "reset_losses": sum(g < 0 for g in resets),
        "reset_worst": min(resets),
        "reset_panel": first,
        "reset_offset": offset,
        **severe,
        "gain": int(gain),
        "harm": int(harm),
        "passes": int(gain and severe["risk_upper"] < 0.05),
    }


def gates(tests):
    require(len(tests) == TESTS, "missing tests")
    summary = []
    totals = [0] * 9
    for task, end in product(TASKS, BUDGETS):
        cell = {k: tests[task, end, *k] for k in COMPARISONS}
        fits = []
        planning = []
        for method in METHODS:
            ok = all(cell[method, k]["passes"] for k in FIXED_CONTROLS)
            fits.append(int(ok))
            planning.append(int(ok and cell[method, "planner"]["passes"]))
        counts = [
            sum(x["gain"] for x in cell.values()),
            sum(x["harm"] for x in cell.values()),
            sum(x["risk_upper"] < 0.05 for x in cell.values()),
            sum(x["passes"] for x in cell.values()),
            *fits,
            *planning,
            int(planning[1] and cell["repeated", "pooled"]["passes"]),
        ]
        summary.append((task, end, *counts))
        totals = [i + j for i, j in zip(totals, counts, strict=True)]
    summary.append(("all", "both", *totals))
    return table(
        "task updates gains harms risk_clear passes pooled_fit repeated_fit pooled_planner repeated_planner prefer_repeated",
        summary,
    )


def report(groups):
    vectors = {}
    differences = {}
    paired = {}
    for task, end in product(TASKS, BUDGETS):
        samples = groups[task, end]
        require(len(samples) == N, "incomplete pair list")
        for method, control in COMPARISONS:
            label = "exchange_" + method if control == "exchange" else control
            rows = [
                (sample.outcomes[method], sample.outcomes[label]) for sample in samples
            ]
            gaps = [delta(a.mean, b.mean) for a, b in rows]
            resets = [delta(a.start, b.start) for a, b in rows]
            key = (task, end, method, control)
            vectors[key] = tuple(intervals.clusters(gaps))
            paired[key] = (
                st.fmean(a.mean for a, b in rows),
                st.fmean(b.mean for a, b in rows),
            )
            differences[key] = (gaps, resets)
    # The earlier routine takes a zero-based floor. Select rank 113 from both ends.
    boot = intervals.bootstrap(
        {v: v for v in vectors.values()}, alpha=(CUTOFF - 0.5) / intervals.BOOTSTRAP
    )
    tests = {}
    output = []
    for key, values in differences.items():
        tests[key] = inference(*values, LIMIT[key[0]], boot[vectors[key]])
        output.append((*key, N, PAIRS, *paired[key], *tests[key].values()))
    header = "task updates selector control fits pairs mean baseline " + " ".join(
        next(iter(tests.values()))
    )
    return {"summary.tsv": table(header, output), "gates.tsv": gates(tests)}
