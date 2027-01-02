"""Choose fixed controls on development and apply probe policies without seeing evaluation scores."""

import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean

from intake_data import BASE, METHODS, SCHEDULE, SIGNS, e, m, require, w
from intake_details import individual

sys.path.insert(0, str(BASE / "twins"))
import policies as plan
from values import legal, score

U9 = METHODS.index("uniform")
U6 = METHODS.index("swa6")


def planners(job, rows, probe, points):
    """Apply the old four planners at a configurable deployment grid."""
    xs = job.xs
    full = m.complete(xs, rows)[0]
    i = xs.index(0.75)
    full[18 * i : 18 * i] = plan.observed(probe)
    grid = xs[:i] + (0.5,) + xs[i:]
    pool = []
    for k, (r, h, n) in enumerate(probe):
        part = rows[k::18]
        scale = n + sum(t[2] for t in part)
        pool.append(
            (
                (math.fsum(t[0] for t in part) + r) / scale,
                (sum(t[1] for t in part) + h) / scale,
            )
        )
    q = plan.solve(full)[1]
    global_pi = e.panel.policy(plan.solve(pool)[1])
    shrunk = plan.solve(
        [
            (0.75 * r + 0.25 * pool[k % 18][0], 0.75 * p + 0.25 * pool[k % 18][1])
            for k, (r, p) in enumerate(full)
        ]
    )[1]
    coefficients = list(plan.coefficients(grid, q))

    def policies(at):
        return (
            plan.interpolate(grid, q, at),
            e.panel.policy(
                [c + x * (b + x * a) for x in at for c, b, a in coefficients]
            ),
            global_pi * len(at),
            plan.interpolate(grid, shrunk, at),
        )

    return tuple(a + b for a, b in zip(policies(xs), policies(points), strict=True))


def estimate(model, policies):
    values = [plan.solve(model, policy[-6:])[0] for policy in policies]
    require(
        len(values) == len(METHODS) and all(map(math.isfinite, values)),
        "bad probe scores",
    )
    return values


def evaluate(laws, clocks):
    cache = {}
    bound = legal(laws)

    def value(actions):
        if actions not in cache:
            x = score(laws, actions)[0]
            require(math.isfinite(x) and x <= bound + 1e-10, "return exceeds optimum")
            clocks["scored_starts"] += len(actions)
            cache[actions] = x
        return cache[actions]

    return value, bound


@dataclass
class Condition:
    cell: tuple
    index: int
    sign: int
    schedule: str
    scores: dict
    rankings: dict
    optimum: tuple
    evidence: tuple = ()


def conditions(stream, clocks):
    for job, v, t, rows, probes in stream:
        cell = (job.family, v, t)
        known, ka = evaluate(job.law(job.xs), clocks)
        for sign in SIGNS:
            begin = time.perf_counter_ns()
            table = planners(job, rows["observed"], probes[sign], job.points)
            clocks["plans_ns"] += time.perf_counter_ns() - begin
            if job.index == 0:
                check = plan.planners(job.xs, rows["observed"], probes[sign])
                require(
                    planners(job, rows["observed"], probes[sign], e.MIDPOINTS)
                    == tuple(a.anchor + a.gap for a in check),
                    "planning drift",
                )
            begin = time.perf_counter_ns()
            center = plan.observed(probes[sign])
            short = estimate(center, rows["short"])
            clocks["rank_ns"] += time.perf_counter_ns() - begin
            replays = {}
            for schedule in SCHEDULE:
                begin = time.perf_counter_ns()
                replays[schedule] = estimate(center, rows[schedule, "replay"])
                clocks["rank_ns"] += time.perf_counter_ns() - begin

            laws = job.law(job.points, sign), job.law(job.xs)
            gap, kg = evaluate(laws[0], clocks)

            def values(policies, gap=gap, known=known):
                return tuple((gap(pi[30:126]), known(pi[:30])) for pi in policies)

            common = {
                "H": values(table),
                "B": values(rows["full"]),
                "I": values(rows["short"]),
            }
            for schedule in SCHEDULE:
                candidate = {
                    name: values(rows[schedule, key])
                    for name, key in (("D", sign), ("A", "anchor"), ("Y", "replay"))
                }
                yield Condition(
                    cell,
                    job.index,
                    sign,
                    schedule,
                    common | candidate,
                    {"I": short, "Y": replays[schedule]},
                    (kg, ka),
                    (
                        {
                            "D": rows[schedule, sign],
                            "A": rows[schedule, "anchor"],
                            "Y": rows[schedule, "replay"],
                            "B": rows["full"],
                            "I": rows["short"],
                            "H": table,
                        },
                        laws,
                    )
                    if job.gap
                    else (),
                )


def tune(stream):
    rows = defaultdict(list)
    for x in stream:
        if not x.sign:
            continue
        for name in ("D", "A", "Y"):
            rows[x.cell, name, x.schedule].append(x.scores[name])
        rows[x.cell, "K", "both"].append(x.scores["D"])
        if x.schedule == "early":
            for name in ("I", "B", "H"):
                rows[x.cell, name, "both"].append(x.scores[name])

    fixed = {}
    summary = [
        (
            "family",
            "actions",
            "updates",
            "control",
            "schedule",
            "candidate",
            "index",
            "return",
        )
    ]
    for (cell, name, schedule), scores in sorted(rows.items()):
        means = [fmean(item[0] for item in col) for col in zip(*scores, strict=True)]
        rules = w.TABLES if name == "H" else METHODS
        require(len(means) == len(rules), "tuning shapes")
        subsets = [(name, 0, len(means))]
        if name == "K":
            subsets.extend([("avg", 0, 10), ("single", 10, 19)])
        if name == "I":
            subsets.append(("I7", 0, 7))
        for key, lo, hi in subsets:
            pick = lo + e.screen.choose(means[lo:hi], 0)
            fixed[cell, key, schedule] = pick
            summary.append((*cell, key, schedule, rules[pick], pick, means[pick]))
    return fixed, w.text(summary)


def restart(schedule):
    require(schedule in SCHEDULE, "schedule")
    return (U9, U6) if schedule == "early" else (U6, U9)


def choose(cell, schedule, rankings, fixed):
    def index(name):
        return fixed[cell, name, schedule if name in ("D", "A", "Y") else "both"]

    r, x = restart(schedule)
    return {
        "R": ("D", r),
        "X": ("D", x),
        "U6": ("D", U6),
        "U9": ("D", U9),
        "K": ("D", index("K")),
        "avg": ("D", index("avg")),
        "single": ("D", index("single")),
        "final": ("D", 18),
        "D": ("D", index("D")),
        "B": ("B", index("B")),
        "A": ("A", index("A")),
        "AD": ("A", index("D")),
        "YD": ("Y", index("D")),
        "I": ("I", e.screen.choose(rankings["I"], index("I"))),
        "I7": ("I", e.screen.choose(rankings["I"][:7], index("I7"))),
        "Y": ("Y", e.screen.choose(rankings["Y"], index("Y"))),
        "H": ("H", index("H")),
        **{key: ("H", i) for i, key in enumerate(w.TABLES)},
    }


@dataclass
class Case:
    cell: tuple
    index: int
    sign: int
    schedule: str
    values: dict
    starts: dict | None = None


def deploy(x, fixed):
    selected = choose(x.cell, x.schedule, x.rankings, fixed)
    values = {key: x.scores[group][i] for key, (group, i) in selected.items()}
    for label, group in (("T19", "D"), ("N19", "I")):
        values[label] = max(x.scores[group], key=lambda z: z[0])
    values["optimal"] = x.optimum
    result = Case(x.cell, x.index, x.sign, x.schedule, values)
    if x.evidence:
        result.starts = individual(*x.evidence, selected, values)
    return result
