"""Descriptive paired development criteria with each map as one observation."""

import math
import statistics as st

from check import METHODS, blocks, errors


def se(values):
    return st.stdev(values) / math.sqrt(len(values))


def work(n, m, g, checks):
    roots = 32 * n
    evaluation = 0
    bounds = 0
    predictions = 0
    macs = 0
    if m == "Full":
        roots = 32768
        evaluation = 7 * 32768
    elif m == "Lazy":
        bounds = 7168
    elif m != "Z":
        evaluation = 1024 * g
        if m == "AN":
            predictions = 32 * g
            macs = 12416 * predictions
        if m in ("M", "G"):
            predictions = g
            macs = 11520 * g
        if m == "R":
            bounds = 6144
    return [
        g,
        roots,
        evaluation,
        bounds,
        224 if m == "Lazy" else 0,
        checks,
        predictions,
        macs,
    ]


def ratio(times, n, m):
    return st.median(x / y for x, y in zip(times[n, "G"], times[n, m], strict=True))


def clocks(runs):
    service = [
        (
            "roots",
            "method",
            "maps",
            "groups",
            "initial_moves",
            "later_moves",
            "bounds",
            "sorted_rows",
            "penalties",
            "predictions",
            "macs",
        )
    ]
    latency = [
        ("roots", "method", "median_ns", "total_ns", "median_G_ratio", "faster_maps")
    ]
    times = {}
    for n, m, g, checks, ns in runs:
        times.setdefault((n, m), []).append(ns)
    for n in (1, 32):
        for m in METHODS:
            data = [work(a, b, g, k) for a, b, g, k, _ in runs if (a, b) == (n, m)]
            assert len(data) == 24
            service.append((n, m, len(data), *map(sum, zip(*data, strict=True))))
            t = times[n, m]
            faster = sum(x < y for x, y in zip(times[n, "G"], t, strict=True))
            latency.append((n, m, st.median(t), sum(t), ratio(times, n, m), faster))
    passed = all(
        st.median(times[32, "G"]) < st.median(times[32, m])
        and ratio(times, 32, m) <= 0.95
        for m in ("AN", "Full", "Lazy")
    )
    return service, latency, passed


def effects(changes):
    gain, tail, severe = blocks(changes)
    worst = min(changes)
    rate = int(st.mean(tail) == 0)
    flags = (
        (st.stdev(tail) > 0 or rate)
        and st.fmean(tail) + se(tail) <= 2
        and worst >= -6
        and severe <= 3
    )
    return (
        st.fmean(gain),
        se(gain),
        st.fmean(tail),
        se(tail),
        int(st.stdev(tail) > 0),
        1 - 0.05 ** (1 / len(tail)) if rate else "NA",
        sum(d > 0 for d in changes),
        sum(d < 0 for d in changes),
        sum(d <= -4 for d in changes),
        severe,
        worst,
        int(flags),
    )


def results(rows, runs, fits):
    service, latency, clock = clocks(runs)
    quality = [
        [
            "method",
            "roots",
            "mean",
            "regret",
            "opt",
            "lose4",
            "worst",
            "centered_mae",
            "gap_mae",
            "concordance",
        ]
    ]
    pairs = [
        [
            "control",
            "gain",
            "gain_se",
            "tail",
            "tail_se",
            "tail_variable",
            "zero_upper",
            "better",
            "worse",
            "down4",
            "maps_down4",
            "worst",
            "risk_pass",
            "opt_gain",
            "opt_se",
            "mean_pass",
            "seed",
            "root",
            "action",
            "value",
            "ref_action",
            "ref_value",
            "optimal",
        ]
    ]
    values = {}
    hits = {}
    for m in METHODS:
        data = rows[m]
        values[m] = [q[a] for _, _, q, _, a in data]
        regret = [max(q) - q[a] for _, _, q, _, a in data]
        hits[m] = [int(r == 0) for r in regret]
        _, _, center, gap, credit, total = zip(
            *(errors(q, p) for _, _, q, p, _ in data), strict=True
        )
        quality.append(
            (
                m,
                len(data),
                st.fmean(values[m]),
                st.fmean(regret),
                sum(hits[m]),
                sum(r >= 4 for r in regret),
                max(regret),
                st.fmean(center),
                st.fmean(gap),
                math.fsum(credit) / sum(total),
            )
        )

    risk = mean = True
    for m in ("AL", "AN", "M", "R"):
        delta = [x - y for x, y in zip(values["G"], values[m], strict=True)]
        diff = [x - y for x, y in zip(hits["G"], hits[m], strict=True)]
        opt = blocks(diff)[0]
        row = effects(delta)
        i = delta.index(min(delta))
        seed, root, q, _, a = rows["G"][i]
        ref = rows[m][i][4]
        effect = (
            row[0] >= (0.0625 if m in ("AL", "AN") else 0.03125) and row[0] > row[1]
        )
        pairs.append(
            (
                m,
                *row,
                st.fmean(opt),
                se(opt),
                int(effect),
                seed,
                root,
                a,
                q[a],
                ref,
                q[ref],
                max(q),
            )
        )
        risk &= bool(row[-1])
        mean &= effect
    hits = sum(hits["G"]) > sum(hits["AL"])
    keep = mean and risk and hits and clock
    return {
        "fit": [("method", "epoch", "mean_loss"), *fits],
        "quality": quality,
        "pairs": pairs,
        "work": service,
        "latency": latency,
        "decision": [
            ("gain", "tail", "optimal", "time", "advance"),
            tuple(map(int, (mean, risk, hits, clock, keep))),
        ],
    }
