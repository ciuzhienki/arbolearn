"""Compute predeclared gate decisions after checking both sets of worker clocks."""

from fractions import Fraction as F
from statistics import mean

from audit import AXIS, DENSITY, DIRECT, EXACT, FLOOR, JOINT, PASS, WARM, require
from start import UNIT

NAMES = {
    AXIS: "Axis",
    WARM: "Warm",
    PASS: "Pass",
    DENSITY: "Density",
    JOINT: "Joint",
    DIRECT: "Direct",
    FLOOR: "Floor",
    EXACT: "Exact",
}
CONTROLS = (AXIS, PASS, DENSITY, JOINT)


def scale(rows):
    return rows[DIRECT][3] // UNIT


def adjusted(job):
    rows, _, cost, rung, _ = job
    replace = cost[rung] < cost[WARM + 1]
    return rows[EXACT if replace else rung][4], replace


def groups(values):
    return [mean(g) for g in (values[::2], values[1::2], values[:24], values[24:])]


def completion(jobs, omit=None):
    ids = [i for i in range(len(jobs)) if i // 2 != omit]

    def total(code, time):
        return sum(jobs[i][2][code] if time else jobs[i][0][code][7] for i in ids)

    visits = {n: F(total(WARM + 11, False), total(n + 11, False)) for n in CONTROLS}
    wall = {n: F(total(WARM + 11, True), total(n + 11, True)) for n in CONTROLS}
    effects = {
        n: {i: 1 - F(jobs[i][0][WARM + 11][7], jobs[i][0][n + 11][7]) for i in ids}
        for n in CONTROLS
    }
    relative = {n: mean(v.values()) for n, v in effects.items()}
    strata = [
        mean(v for i, v in effects[AXIS].items() if i in selected)
        for selected in (range(0, 48, 2), range(1, 48, 2), range(24), range(24, 48))
    ]
    original = (
        visits[AXIS] <= F(9, 10)
        and all(relative[n] > 0 for n in (PASS, DENSITY, JOINT))
        and all(v <= F(19, 20) for v in wall.values())
    )
    valid = original and min(strata) > 0
    return valid, {
        "original": original,
        "pop_groups": list(map(str, strata)),
        "pop_ratios": {NAMES[k]: str(v) for k, v in visits.items()},
        "mean_savings": {NAMES[k]: str(v) for k, v in relative.items()},
        "time_ratios": {NAMES[k]: str(v) for k, v in wall.items()},
    }


def assess(jobs):
    require(len(jobs) == 48, "incomplete split")
    gains, observed = [], []
    margins = {k: [] for k in (*CONTROLS, DIRECT)}
    for job in jobs:
        rows = job[0]
        warm = rows[WARM + 1][4]
        unit = scale(rows)
        gains.append(F(warm - adjusted(job)[0], unit))
        observed.append(F(warm - rows[job[3]][4], unit))
        for m, values in margins.items():
            baseline = rows[m if m == DIRECT else m + 1][4]
            values.append(F(warm - baseline, unit))

    def qualify(xs):
        return (
            mean(xs) >= F(1, 50)
            and min(groups(xs)) > 0
            and all(
                mean(margins[n]) >= F(1, 100) for n in (PASS, DENSITY, JOINT, DIRECT)
            )
        )

    early = qualify(gains)
    complete, details = completion(jobs)
    exclusions = [completion(jobs, i) for i in range(24)]
    return {
        "early": early,
        "complete": complete,
        "pass": early or complete,
        "unadjusted": qualify(observed),
        "observed": str(mean(observed)),
        "substitutions": sum(adjusted(j)[1] for j in jobs),
        "adjusted": str(mean(gains)),
        "groups": list(map(str, groups(gains))),
        "fixed": {NAMES[k]: str(mean(v)) for k, v in margins.items()},
        "leave_out_successes": sum(ok for ok, _ in exclusions),
        "max_visit_ratio": str(max(F(r["pop_ratios"]["Axis"]) for _, r in exclusions)),
        "max_time_ratio": str(
            max(F(v) for _, r in exclusions for v in r["time_ratios"].values())
        ),
        "min_saving": str(
            min(F(v) for _, r in exclusions for v in r["mean_savings"].values())
        ),
        **details,
    }
