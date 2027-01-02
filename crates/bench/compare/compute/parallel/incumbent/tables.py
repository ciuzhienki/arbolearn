"""Small public summaries of deterministic outcomes, paid work, and hot block clocks."""

from collections import defaultdict
from fractions import Fraction as F
from math import sqrt
from statistics import mean, median, stdev

from audit import (
    BLOCK,
    DENSITY,
    DIRECT,
    EXACT,
    FLOOR,
    JOINT,
    LIMITS,
    PASS,
    SLOTS,
    WARM,
    require,
)
from screen import CONTROLS, NAMES, adjusted, scale


def paired(xs):
    pairs = [(a + b) / 2 for a, b in zip(xs[::2], xs[1::2], strict=True)]
    return {
        "mean": mean(pairs),
        "se": stdev(pairs) / sqrt(len(pairs)),
        "first": mean(pairs[:12]),
        "second": mean(pairs[12:]),
        "short": mean(xs[::2]),
        "long": mean(xs[1::2]),
        "worst_seed": min(pairs),
        "median_seed": median(pairs),
        "worst_case": min(xs),
    }


def ratios(a, b):
    return [1 - F(x, y) for x, y in zip(a, b, strict=True)]


def contrasts(out, phase, jobs, slot, method):
    difference = []
    pops = []
    clocks = []
    warm = WARM + slot
    for job in jobs:
        rows, _, timing, chosen, _ = job
        base = (
            method + slot
            if isinstance(method, int) and method != DIRECT
            else DIRECT
            if method == DIRECT
            else chosen
        )
        value = adjusted(job)[0] if method == "Guarded" else rows[base][4]
        difference.append(F(rows[warm][4] - value, scale(rows)))
        pops.append((rows[warm][7], rows[base][7]))
        clocks.append((timing[warm], timing[base]))
    tag = {"stage": phase, "stop": label(slot), "control": NAMES.get(method, method)}
    severe = [x <= -F(1, 20) for x in difference]
    out["returns"].append(
        {
            **tag,
            **paired(difference),
            "declines": sum(x < 0 for x in difference),
            "severe": sum(severe),
            "seeds": sum(
                a or b for a, b in zip(severe[::2], severe[1::2], strict=True)
            ),
        }
    )
    if method == "Guarded":
        return
    for name, values in (("visits", pops), ("time", clocks)):
        x, y = zip(*values, strict=True)
        if min(y) > 0:
            out["costs"].append(
                {
                    **tag,
                    "unit": name,
                    **paired(ratios(x, y)),
                    "total_ratio": F(sum(x), sum(y)),
                }
            )


def label(slot):
    return LIMITS[slot] if slot != 11 else "full"


def cells(out, phase, plans, jobs):
    for code in sorted(jobs[0][0]):
        method, slot = code - code % 16, code % 16
        div = 1 if method in (FLOOR, EXACT) else BLOCK
        priced = method not in (EXACT, DIRECT)
        axis = 3 * int(priced)
        columns = axis + int(method in (JOINT, DIRECT))
        stop = "full" if method == EXACT else label(slot)
        for g in (0, 1):
            cases = plans[g::2]
            length = len(cases[0].stages)
            data = jobs[g::2]
            rows = [j[0][code] for j in data]
            opt = [j[0][EXACT] for j in data]
            free = [scale(j[0]) for j in data]
            times = [F(j[2][code], div) for j in data]
            tag = {"stage": phase, "n": length, "rule": NAMES[method], "stop": stop}
            out["quality"].append(
                {
                    **tag,
                    "cases": len(rows),
                    "gain": mean(r[4] for r in rows),
                    "regret": mean(
                        F(o[4] - r[4], s)
                        for r, o, s in zip(rows, opt, free, strict=True)
                    ),
                    "gap": mean(
                        F(r[6] - r[4], s) for r, s in zip(rows, free, strict=True)
                    ),
                    "hits": sum(r[4] == o[4] for r, o in zip(rows, opt, strict=True)),
                    "canonical": sum(
                        r[5] == o[5] for r, o in zip(rows, opt, strict=True)
                    ),
                    "mean_ns": mean(times),
                    "median_ns": median(times),
                }
            )
            fields = {
                7: "entered",
                8: "cuts",
                9: "leaves",
                10: "pending",
                12: "checks",
                13: "failed",
                14: "greedy",
                15: "sort",
                16: "memo",
                19: "reserve",
                20: "misses",
                21: "repair",
                22: "rejected",
                23: "rank",
                24: "proposals",
            }
            totals = {
                k: sum(r[t] for r in rows if len(r) > t) for t, k in fields.items()
            }
            entries = len(cases[0].stages[0]) * length * len(cases)
            paid = entries - length * len(cases)
            comparisons = 2 if method == DIRECT else int(method in (PASS, DENSITY))
            out["work"].append(
                {
                    **tag,
                    **totals,
                    "peak": max(r[11] for r in rows),
                    "axis_items": 2 * paid * priced,
                    "hull_sorts": 2 * len(rows) * priced,
                    "features": entries * int(method == JOINT),
                    "root_trials": sum(r[2] for r in rows),
                    "trial_entries": sum(r[2] for r in rows)
                    * length
                    * len(cases[0].stages[0]),
                    "scores": entries * columns,
                    "offers": 2 * paid * comparisons,
                    "thresholds": 2
                    * length
                    * len(cases)
                    * int(method in (PASS, DIRECT)),
                    "bound_terms": totals["entered"] * columns,
                    "terminal_terms": totals["pending"] * columns,
                }
            )


def calibration(out, phase, jobs):
    for i in range(1, len(LIMITS)):
        selected = [j for j in jobs if j[3] == i]
        if not selected:
            continue
        out["matching"].append(
            {
                "stage": phase,
                "axis": label(i),
                "count": len(selected),
                "nonmonotone": sum(
                    any(j[1][k + 1] < j[1][k] for k in range(1, 11)) for j in selected
                ),
                "substituted": sum(adjusted(j)[1] for j in selected),
                "allowance_ns": mean(F(j[4], BLOCK) for j in selected),
                "axis_ns": mean(F(j[2][i], BLOCK) for j in selected),
                "warm_ns": mean(F(j[2][WARM + 1], BLOCK) for j in selected),
                "axis_drift": median(F(j[2][i], j[1][i]) for j in selected),
                "warm_drift": median(
                    F(j[2][WARM + 1], j[1][WARM + 1]) for j in selected
                ),
            }
        )


def render(evidence):
    out = defaultdict(list)
    for stage, (plans, jobs) in evidence.items():
        cells(out, stage, plans, jobs)
        calibration(out, stage, jobs)
        for slot in SLOTS:
            for rule in CONTROLS:
                contrasts(out, stage, jobs, slot, rule)
        for rule in (DIRECT, "Matched", "Guarded"):
            contrasts(out, stage, jobs, 1, rule)

    def fmt(x):
        return format(float(x), ".9g") if isinstance(x, (float, F)) else str(x)

    for name, rows in out.items():
        header = tuple(rows[0])
        require(all(tuple(r) == header for r in rows), "shape")
        lines = ["\t".join(header), *("\t".join(map(fmt, r.values())) for r in rows)]
        yield name + ".tsv", "\n".join(lines) + "\n"
