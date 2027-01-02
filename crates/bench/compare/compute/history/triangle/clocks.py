"""Separate shared preparation, online work, offline readouts, and checks."""

import statistics as st
from collections import defaultdict

from design_triangle import ONLINE, STOPS, d, require
from timing import TABLE, times

PAYLOAD = 227 * 4


def clocks(row, witness):
    fit = row["fit"]
    data = row["data"]
    shared = (
        row["initial"],
        data["setup"],
        data["sampling"],
        row["plan"],
        fit["restore"],
        row["verification"],
    )
    times(shared)
    require(all(shared[:-1]) and (shared[-1] > 0) == witness, "shared timers")
    for name, value in zip(
        ("initial", "setup", "sampling", "prepare", "restore", "uninterrupted"),
        shared,
        strict=True,
    ):
        if name != "uninterrupted" or witness:
            yield ("both", name), value
    spent = data["sampling"]
    previous = [0] * 9
    for stop, (elapsed, values), parts in zip(
        STOPS, data["plans"], fit["windows"], strict=True
    ):
        (
            train,
            sync,
            online,
            exports,
            control,
            predict,
            check,
            precise,
            audit_forward,
        ) = parts
        cumulative = [elapsed, train, sync, *online, exports, check, precise]
        times([*cumulative, *values, *control, *predict, audit_forward])
        require(
            all(a >= b for a, b in zip(cumulative, previous, strict=True)),
            "noncumulative timers",
        )
        previous = cumulative
        spent += sum(values)
        fields = (
            "accumulate",
            "optimizer",
            "sync",
            *ONLINE,
            "exports",
            "record",
            "precision",
        )
        yield from (((stop, k), v) for k, v in zip(fields, cumulative, strict=True))
        local = (
            *TABLE,
            "references",
            "forecasts",
            *(f"predict_{k}" for k in ONLINE),
            "predict_precision",
        )
        yield from (
            ((stop, k), v)
            for k, v in zip(
                local, (*values, *control, *predict, audit_forward), strict=True
            )
        )
    require(spent + previous[0] <= data["setup"], "shared setup timer")


def costs(measurements):
    times_by_key = defaultdict(list)
    for task, witness, row in measurements:
        for (stop, name), nanos in clocks(row, witness):
            times_by_key[task, stop, name].append(nanos)
    return d.text(
        [
            ("task", "stop", "metric", "n", "median_us", "total_ms"),
            *(
                (*key, len(v), st.median(v) / 1e3, sum(v) / 1e6)
                for key, v in times_by_key.items()
            ),
        ]
    )


def traffic(steps, period):
    """One vector copy at initialization, two reads, and a write on updates."""
    count = sum(t // period for t in steps)
    starts = len(steps)
    return count, (starts + 2 * count) * PAYLOAD, (starts + count) * PAYLOAD
