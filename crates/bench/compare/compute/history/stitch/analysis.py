"""Evaluate fixed and independently selected policies. Pair entire histories."""

import math
import statistics as st
import time
from collections import defaultdict

from design import (
    DENSITY,
    EPS,
    HORIZON,
    PANELS,
    RATES,
    STOPS,
    arms,
    forward,
    greedy,
    interpolate,
    metrics,
    positions,
    require,
    solve,
    table,
)


def tune(checked, base):
    scores = {density: defaultdict(list) for density in DENSITY}
    output = []
    chosen = {density: {} for density in DENSITY}
    for row, evidence in checked:
        args = row["args"]
        task = args[4]
        laws = table(task, positions(args), seed=base + int(args[6]))
        for density, models in evidence.items():
            for code, model in models.items():
                for pair in model[0]:
                    for r, pred in zip("LU", pair, strict=True):
                        a = greedy(pred)
                        ret = forward(task, laws, a)
                        require(
                            abs(ret - st.fmean(solve(task, laws, a)[0])) < 1e-12,
                            "development evaluation",
                        )
                        scores[density][code + r].append(ret)
    for density, grid in scores.items():
        require(
            all(len(v) == 2 * PANELS["development"] for v in grid.values()), "labels"
        )

        def rank(code):
            return (
                code[0],
                int(code[1 : code.index("-")]),
                RATES[int(code[-2])],
                code[-1],
            )

        values = {k: st.fmean(grid[k]) for k in sorted(grid, key=rank)}
        for rule in "DTJ":
            for period, label in ((None, rule), (1, rule + "1")):
                eligible = {
                    k: v
                    for k, v in values.items()
                    if k[0] == rule and (not period or rank(k)[1] == period)
                }
                best = max(eligible.values())
                chosen[density][label] = next(
                    k for k, v in eligible.items() if best - v <= EPS
                )
        for key, v in values.items():
            output.append(
                (
                    task,
                    density,
                    *rank(key),
                    v,
                    int(key == chosen[density][key[0]]),
                    int(key == chosen[density][key[0] + "1"]),
                )
            )
    return chosen, output


def planner(task, row, xs):
    outcome = row["tape"][0]
    pred = []
    times = []
    for stop in STOPS:
        start = time.monotonic_ns()
        raw = table(task, xs[:5], outcomes=outcome, count=stop)
        elapsed = time.monotonic_ns() - start
        begin = time.monotonic_ns()
        _, q = solve(task, interpolate(xs[:5], raw, xs[5:]))
        pred.append(q)
        times.append((elapsed, time.monotonic_ns() - begin))
    return pred, times


def evaluate(checked, choices):
    results = defaultdict(list)
    costs = defaultdict(list)
    planner_ns = [0] * 4
    for row, proof in checked:
        task = row["args"][4]
        xs = positions(row["args"])
        p, times = planner(task, row, xs)
        for k, (a, b) in enumerate(times):
            planner_ns[k * 2] += a
            planner_ns[k * 2 + 1] += b
        for density in DENSITY:
            for j, t in enumerate(STOPS):
                candidates = {"P": p[j]}
                factors = proof[density]
                for name, key in arms(density, choices[density]):
                    model = factors[key[:-1]]
                    candidates[name] = model[0][j]["LU".index(key[-1])]
                    costs[task, density, t, name].append(
                        (*model[1][j], model[6], *model[5][j])
                    )
                bound = HORIZON[task] * 30
                for cell, xx, part in (
                    ("seen", xs[:5], slice(None, bound)),
                    ("gap", xs[5:], slice(bound, None)),
                ):
                    if not xx:
                        continue
                    laws = table(task, xx)
                    best = solve(task, laws)
                    for method, pred in candidates.items():
                        key = task, density, t, cell, method
                        results[key].append(metrics(task, laws, best, pred[part]))
    return results, costs, planner_ns


def differences(results, task, density, t, case, method, control):
    main = results[task, density, t, case, method]
    ref = results[task, density, t, case, control]
    return [a[0] - b[0] for a, b in zip(main, ref, strict=True)]


def gate(task, results):
    rows = []
    passed = True
    for density in DENSITY:
        for ctl in ("D", "T"):
            early, late = (
                differences(results, task, density, t, "gap", "J", ctl) for t in STOPS
            )
            paired = list(zip(early, late, strict=True))
            require(len(paired) == PANELS["screen"], "development stop")
            combined = list(map(st.fmean, paired))
            change = st.fmean(combined)
            se = st.stdev(combined) / math.sqrt(len(combined))
            low = min(early + late)
            severe = sum(min(x) <= -0.025 for x in paired)
            a, b = st.fmean(early), st.fmean(late)
            useful = (
                (change >= 0.001 and change > se and min(a, b) > 0)
                if (task, ctl) == ("relay", "D")
                else change > -0.0025
            )
            safe = ctl != "D" or (severe <= 2 and low > -0.05)
            if density == "dense":
                passed = passed and useful and safe
            rows.append(
                (
                    task,
                    density,
                    ctl,
                    a,
                    b,
                    change,
                    se,
                    severe,
                    low,
                    int(useful),
                    int(safe) if ctl == "D" else "",
                    int(density == "dense"),
                )
            )
    return passed, rows


def interval(diff, primary):
    mean = st.fmean(diff)
    se = st.stdev(diff) / math.sqrt(len(diff))
    lo = mean - 3.1 * se
    confirmed = len(diff) == PANELS["a"] + PANELS["b"]
    if confirmed:
        a, b = st.fmean(diff[: PANELS["a"]]), st.fmean(diff[PANELS["a"] :])
    severe = sum(x <= -0.025 for x in diff)
    if primary and confirmed:
        fit = (mean >= 0.0005 and lo > 0) if primary == "D" else lo > -0.0025
        planned = (lo, int(fit and min(a, b) > 0 and severe == 0))
    else:
        planned = ("", "")
    return (
        len(diff),
        mean,
        se,
        sum(x < -EPS for x in diff),
        severe,
        min(diff),
        st.fmean(sorted(diff)[:2]),
        a if confirmed else "",
        b if confirmed else "",
        *planned,
    )


def comparison(results):
    for task in sorted({k[0] for k in results}):
        for density in DENSITY:
            for t in STOPS:
                for case in ("gap", "seen"):
                    for method, controls in (
                        ("J", ("D", "T", "D1", "T1", "P")),
                        ("J1", ("D1", "T1")),
                        ("JL", ("DL", "TL")),
                        ("JU", ("DU", "TU")),
                    ):
                        for control in controls:
                            diff = differences(
                                results, task, density, t, case, method, control
                            )
                            primary = (
                                control
                                if case == "gap"
                                and method == "J"
                                and control in ("D", "T")
                                else None
                            )
                            yield (
                                task,
                                density,
                                t,
                                case,
                                method,
                                control,
                                *interval(diff, primary),
                            )
