"""Distinguish exact evidence equality from work and latency screens."""

import math
import struct
from fractions import Fraction
from itertools import groupby
from statistics import median

from oracle import GOAL
from record import BUDGETS, METHODS, PASSES, STAGES, TASKS, encode, require


def tab(rows):
    def field(x):
        return f"{float(x):.10g}" if isinstance(x, (float, Fraction)) else str(x)

    cols = tuple(rows[0])
    out = ["\t".join(cols)]
    for row in rows:
        require(tuple(row) == cols, "result columns")
        out.append("\t".join(field(x) for x in row.values()))
    return ("\n".join(out) + "\n").encode()


def saving(sample):
    baseline = sum(sum(row[0][0]) for row in sample)
    merged = sum(sum(row[0][2]) for row in sample)
    return 1 - Fraction(merged, baseline)


def cases(panel, t, b):
    return [
        row for (_, task, budget), row in panel.runs.items() if (task, budget) == (t, b)
    ]


def advance(panel):
    return any(
        all(10 * saving(cases(panel, t, b)) >= 1 for b in BUDGETS) for t in range(2)
    )


def interval(sample):
    n = len(sample)
    require(n == 96, "validation size")
    tails = 0
    for i in range(n):
        tails += math.comb(n, i)
        if 480 * tails > 1 << n:
            x = sorted(sample)
            return x[i - 1], x[-i]
    raise ValueError("unbounded interval")


def elapsed(row, method):
    return median(p[method] for p in row[3])


def contrast(sample, validate):
    result = {"n": len(sample)}
    limits = []
    for name, j in (("saved", None), ("plain", 0), ("wave", 1)):
        if j is None:
            values = [saving([row]) for row in sample]
            total = saving(sample)
        else:
            values = [Fraction(elapsed(row, 2), elapsed(row, j)) for row in sample]
            total = Fraction(
                sum(elapsed(row, 2) for row in sample),
                sum(elapsed(row, j) for row in sample),
            )
        low, high = interval(values) if validate else ("NA", "NA")
        result[name] = median(values)
        result[name + "_low"] = low
        result[name + "_high"] = high
        result[name + "_total"] = total
        limits.append(low if j is None else high)
    work, latency = "NA", "NA"
    if validate:
        work = "yes" if 5 * limits[0] >= 1 else "no"
        latency = "yes" if work == "yes" and 10 * max(limits[1:]) < 9 else "no"
    return {**result, "work": work, "latency": latency}


def work_limit(records):
    # A shared suffix requires matching endpoints, lengths, and final streams.
    lower = len(records)
    rounds = 0
    for _, group in groupby(records, key=lambda v: v[1]):
        endings = {(v[5], v[6], v[7], *v[12:16]) for v in group}
        lower += sum(end[1] - 1 for end in endings)
        rounds += max(end[1] for end in endings)
    return lower, rounds


def work(sample):
    episodes = sum(len(q[2]) for q in sample)
    limits = [work_limit(q[2]) for q in sample]
    lower, rounds = map(sum, zip(*limits, strict=True))
    require(
        all(lo <= sum(q[0][2]) for (lo, _), q in zip(limits, sample, strict=True)),
        "endpoint bound",
    )
    for j, method in enumerate(METHODS):
        first, last = map(sum, zip(*(q[0][j] for q in sample), strict=True))
        ns = [elapsed(q, j) for q in sample]
        steps = first + last
        yield {
            "method": method,
            "episodes": episodes,
            "first": first,
            "final": last,
            "steps": steps,
            "minimum_steps": lower,
            "charged": PASSES * steps,
            "feedback": steps - episodes,
            "rounds": rounds,
            "equivalent_lanes": steps / rounds,
            "median_us": median(ns) / 1000,
            "total_ns": sum(ns),
            "steps_s": steps * 1e9 / sum(ns),
            "jobs_s": len(sample) * 1e9 / sum(ns),
        }


def risk(sample, task, initial=None):
    for arm in range(4):
        rows = [
            v
            for q in sample
            for v in q[2]
            if v[0] == arm and (initial is None or v[1] < initial)
        ]
        masks = [sum(word << (64 * j) for j, word in enumerate(v[8:12])) for v in rows]
        failures = [mask.bit_count() for mask in masks]
        first = [(mask & -mask).bit_length() for mask in masks if mask]
        n = len(rows)
        starts = sum(v[4] for v in rows)
        goals = sum(v[7] and v[5] == GOAL[task] for v in rows)
        scores = sorted(v[3] for v in rows)
        k = (n + 19) // 20
        yield {
            "arm": arm,
            "n": n,
            "return": sum(scores) / n,
            "worst": scores[0],
            "low_tail": sum(scores[:k]) / k,
            "steps": sum(v[6] for v in rows),
            "starts": starts,
            "goals": goals,
            "timeouts": sum(1 - v[7] for v in rows),
            "failure_episodes": len(first),
            "first_failure_step": sum(first) / len(first) if first else "NA",
            "failures": sum(failures),
            "repeats": sum(max(0, x - 1) for x in failures),
        }


def value(x):
    return struct.unpack(">d", x.to_bytes(8, "big"))[0]


def evidence(sample):
    for slot in range(4):
        results = [q[1] for q in sample]
        retained = [r for r in results if slot in r[2:4]]
        j = 6 + 4 * slot
        shifts = []
        for r in retained:
            k = r[2:4].index(slot)
            require(
                r[j + 2] == r[26 + 4 * k] and r[j + 1] == r[25 + 4 * k], "retained slot"
            )
            shifts.append(value(r[36 + 4 * k]) - value(r[j + 2]))
        yield {
            "arm": slot,
            "n": len(results),
            "ranked": sum(r[1] for r in results),
            "visits": sum(r[j + 1] for r in results),
            "root_mean": sum(value(r[j + 2]) for r in results) / len(results),
            "survived": len(retained),
            "selected": sum(r[0] == slot for r in results),
            "adjusted": sum(x != 0 for x in shifts),
            "largest_adjustment": max(map(abs, shifts), default=0),
        }


def export(panels):
    comparisons, calls, risks, estimates, runs = [], [], [], [], []
    for stage, panel in panels.items():
        for t, label in enumerate(TASKS):
            for budget in (0, *BUDGETS):
                key = {"stage": stage, "task": label, "budget": budget}
                sample = cases(panel, t, budget)
                require(len(sample) == STAGES[stage], "missing block")
                validate = stage == "validation" and budget != 0
                comparisons.append({**key, **contrast(sample, validate)})
                calls.extend({**key, **row} for row in work(sample))
                risks.extend({**key, "scope": "all", **row} for row in risk(sample, t))
                if budget:
                    risks.extend(
                        {**key, "scope": "initial", **row}
                        for row in risk(sample, t, budget // 8)
                    )
                    estimates.extend({**key, **row} for row in evidence(sample))
            controls = comparisons[-3:]
            ok = all(r["latency"] == "yes" for r in controls if r["budget"])
            for r in controls:
                r["both_budgets"] = (
                    ("yes" if ok else "no")
                    if stage == "validation" and r["budget"]
                    else "NA"
                )
        meta = panel.meta
        runs.append(
            {
                **{
                    k: meta[k]
                    for k in (
                        "stage",
                        "system",
                        "arch",
                        "python",
                        "elapsed_ns",
                        "worker_ns",
                        "cpu_ns",
                        "peak_kib",
                        "steps",
                    )
                },
                "walk": panel.walks,
                "training": 210_000,
                "training_ns": panel.train_ns,
                "audit_steps": panel.walks
                + sum(sum(x[0][0]) for x in panel.runs.values()),
                **dict(
                    zip(("trial", "visit", "cliff", "lake"), panel.sizes, strict=True)
                ),
            }
        )
    return {
        "contrast.tsv": tab(comparisons),
        "work.tsv": tab(calls),
        "risk.tsv": tab(risks),
        "evidence.tsv": tab(estimates),
        "runs.tsv": tab(runs),
        "actors.json": encode(
            dict(zip(TASKS, panels["development"].actors, strict=True))
        ),
    }
