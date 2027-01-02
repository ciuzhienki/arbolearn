"""Check legality, rankings, averaging weights, projected parameters, and policy returns."""

import json
import math
import statistics as st
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit
from design import MEANS, PANELS, calibration, candidates, cases, select
from records import (
    BUDGETS,
    TASKS,
    canonical,
    checkpoints,
    coefficients,
    dates,
    require,
    scope,
)

ALL_READS = sorted(set().union(*map(checkpoints, BUDGETS)))
MATCHES = {1: None, 2: "swa2", 3: "swa3", 5: "swa5", 7: "swa7", 9: "uniform"}


@dataclass
class Run:
    task: str
    end: int
    parameters: int
    tail: float
    retained: int
    partner: int
    outcomes: dict


def integer_trace(points):
    """Accumulate counts directly, independently of the worker's stored change fractions."""
    require(len(points) == 9, "nine probes required")
    trace = [[1, 1]]
    total = 0
    for n, (previous, current) in enumerate(pairwise(points)):
        changes, count = audit.reversal(previous, current)
        require(count > 0, "empty probe")
        keep = n * changes <= total
        trace.append([1, trace[-1][1] + 1 if keep else 1])
        total += changes
    return trace


def observed(task, inputs, run):
    _, live, truth = audit.oracle(task)
    legal = inputs["legal"]
    for menu, row in zip(legal, truth, strict=True):
        require(
            all(type(a) is int for a in menu) and sorted(menu) == list(range(len(row))),
            "invalid menu",
        )
    parameters = (len(truth) + 1) * 127 + max(map(len, truth)) * 128
    require(inputs["parameters"] == parameters, "wrong model size")
    menus = [legal[s] for s in live]
    target = [[truth[s][a] for a in legal[s]] for s in live]
    frames, q, scores = {}, {}, {}
    for point, step in zip(run["checkpoints"], ALL_READS, strict=True):
        require(
            point["step"] == step and point["age"] == step % 28,
            "missing checkpoint or wrong target age",
        )
        audit.vector(point["projections"], 2)
        frames[step] = point
        q[step] = audit.decode(point["q"], menus)
        scores[step] = audit.policy(task, menus, target, q[step], point["quality"])
    return frames, q, scores, menus, target


def check_window(task, pair, read, side, index):
    end = BUDGETS[index]
    window = pair["runs"][side]["windows"][index]
    require(
        window["end"] == end and set(window["averages"]) == set(MEANS),
        "incorrect horizon or means",
    )
    tail = window["tail"]
    require(audit.finite(tail) and tail >= 0, "late training loss")
    frames, q, scores, menus, target = read[side]
    points = [frames[t] for t in dates(end)]
    values = [q[t] for t in dates(end)]
    traces = audit.schedules(values)[0]
    traces["stable"] = integer_trace(values)
    traces["exchange_stable"] = integer_trace(
        [read[1 - side][1][t] for t in dates(end)]
    )
    outcomes = {str(t): scores[t] for t in checkpoints(end)}
    for name in MEANS:
        row = window["averages"][name]
        require(
            row["bytes"] == audit.checkpoint_bytes(task, name)
            and row["trace"] == traces[name],
            f"unexpected {name} weights",
        )
        audit.projections(points, row, coefficients(traces[name]))
        raw = audit.decode(row["q"], menus)
        outcomes[name] = audit.policy(task, menus, target, raw, row["quality"])
    for alias, name in (("guard", "stable"), ("exchange", "exchange_stable")):
        retained = traces[name][-1][1]
        if retained in MATCHES:
            source = MATCHES[retained]
            same = window["averages"][source] if source else frames[end]
            require(
                same["q"] == window["averages"][name]["q"],
                "identical suffixes produced different predictions",
            )
        selected = "uniform" if retained == 1 else name
        require(window[alias] == selected, "fallback mismatch")
        outcomes[alias] = outcomes[selected]
    return Run(
        task,
        end,
        pair["inputs"][side]["parameters"],
        tail,
        traces["stable"][-1][1],
        traces["exchange_stable"][-1][1],
        outcomes,
    )


def panel(folder, bases, name):
    grouped = defaultdict(list)
    for task, pair in cases(folder, name, bases):
        reads = []
        for inputs, run in zip(pair["inputs"], pair["runs"], strict=True):
            require(len(run["windows"]) == 2, "incorrect number of horizons")
            reads.append(observed(task, inputs, run))
        for side, index in product(range(2), range(2)):
            checked = check_window(task, pair, reads, side, index)
            grouped[scope(task, "huber", checked.end)].append(checked)
    for task, end in product(TASKS, BUDGETS):
        rows = grouped[scope(task, "huber", end)]
        require(len(rows) == PANELS[name], "incomplete panel")
        require(
            all(
                (a.retained, a.partner) == (b.partner, b.retained)
                for a, b in zip(rows[::2], rows[1::2], strict=True)
            ),
            "unmatched partner schedule",
        )
    print(
        f"{name} checked {PANELS[name] * len(TASKS)} Huber fits",
        file=sys.stderr,
        flush=True,
    )
    return grouped


def confirmed(folder, bases):
    previous = None
    independent = None
    for name in ("development", "validation"):
        original = calibration(folder, bases, name, previous)
        stored = (folder / f"{name}.json").read_bytes()
        require(stored == canonical(original), "different calibration data")
        groups = panel(folder, bases, name)
        means = {
            key: {
                method: st.fmean(row.outcomes[method].mean for row in rows)
                for method in candidates(rows[0].end)["fixed"]
            }
            for key, rows in groups.items()
        }
        independent = select(means, independent)
        require(
            independent["picks"] == original["picks"]
            and all(
                math.isclose(x, original["means"][k][m], rel_tol=0, abs_tol=1e-9)
                for k, values in means.items()
                for m, x in values.items()
            ),
            "independent returns select different controls",
        )
        previous = json.loads(stored)
    return previous["picks"]
