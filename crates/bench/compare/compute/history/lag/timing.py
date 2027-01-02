"""Costs of one instrumented, paired experiment. Times in nanoseconds."""

import statistics as st
from collections import defaultdict

from design_lag import BUDGETS, CLOCKS, require, text

FIT = ("optimizer", "feedback", "exports", "capture", "averaging", "predict")
TABLE = (
    "complete",
    "pool",
    "local_fit",
    "quadratic_fit",
    "pooled_fit",
    "local_query",
    "quadratic_query",
    "pooled_query",
)


def times(ns):
    require(all(type(x) is int and x >= 0 for x in ns), "negative duration")


def unpack(cost):
    data = cost["data"]
    common = [cost["initial"], data["setup"], data["sampling"], cost["plan"]]
    times(common)
    require(0 < common[2] <= common[1] and all(common), "setup time")
    for metric, ns in zip(
        ("initial", "setup", "sampling", "plan"), common, strict=True
    ):
        yield ("both", "all", metric), ns
    previous = 0
    for end, (table, values) in zip(BUDGETS, data["plans"], strict=True):
        times([table, *values])
        require(table >= previous, "noncumulative table")
        previous = table
        yield (end, "table", "accumulate"), table
        for metric, ns in zip(TABLE, values, strict=True):
            yield (end, "table", metric), ns
    for clock, rows in zip(CLOCKS, cost["arms"], strict=True):
        previous = [0] * 4
        for end, (*cumulative, window) in zip(BUDGETS, rows, strict=True):
            values = [*cumulative, *window]
            times(values)
            require(
                all(x >= y for x, y in zip(cumulative, previous, strict=True)),
                "noncumulative fit",
            )
            previous = cumulative
            for metric, ns in zip(FIT, values, strict=True):
                yield (end, clock, metric), ns


def summary(panels):
    rows = [("panel", "updates", "method", "metric", "n", "median_us", "total_ms")]
    for name, measurements in panels.items():
        values = defaultdict(list)
        for sample in measurements:
            for k, t in unpack(sample):
                values[k].append(t)
        for key, v in values.items():
            rows.append((name, *key, len(v), st.median(v) / 1000, sum(v) / 1e6))
    return text(rows)
