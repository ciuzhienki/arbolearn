"""Committed seed blocks, the Huber record format, and two independent fixed searches."""

import json
import lzma
import math
import statistics as st
from collections import defaultdict
from itertools import product

from prepare import DIR
from records import (
    BUDGETS,
    FIXED,
    HERE,
    TASKS,
    checkpoints,
    digest,
    preference,
    require,
    scope,
    seeds,
)

PANELS = {"development": 96, "validation": 96, "a": 512, "b": 512}
CONTROL = ("fixed", "ema_swa", "uniform", "stable", "exchange")
MEANS = (*FIXED, "stable", "exchange_stable")
TOLERANCE = 1e-10


def blocks(path):
    require(
        (DIR / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "seed reveal differs from commitment",
    )
    bases = {}
    used = {s for pair in seeds(HERE / "seeds.tsv").values() for s in pair}
    for (panel, count), line in zip(
        PANELS.items(), path.read_text().splitlines(), strict=True
    ):
        name, left, right, total = line.split("\t")
        require((name, int(total)) == (panel, count), "wrong seed panel")
        bases[panel] = (int(left), int(right))
        for base in bases[panel]:
            require(
                base in range(10**14, 9 * 10**14, 10_000) and base not in used,
                "unknown or reused seed block",
            )
            used.add(base)
    return bases


def identify(row, task, replay, initial):
    require(
        set(row) == {"inputs", "runs"} and len(row["runs"]) == 2,
        "expected paired fits",
    )
    for data, side in zip(row["inputs"], range(2), strict=True):
        expected = {
            "task": task,
            "seed": replay + side,
            "steps": 1536,
            "batch": TASKS[task],
            "hidden": 127,
            "engine": "schedule",
            "method": "double",
            "sync": 28,
            "gamma": 0.95,
            "rate": 0.004,
            "boundary": "fit",
            "inference": "resident",
        }
        require(
            data["spec"] == expected and data["initial"] == initial + side,
            "unexpected Huber trajectory",
        )


def cases(folder, panel, bases):
    first, second = bases[panel]
    with lzma.open(folder / f"{panel}.jsonl.xz") as stream:
        for offset in range(1, PANELS[panel] + 1, 2):
            for task in TASKS:
                line = stream.readline()
                require(line.endswith(b"\n"), f"incomplete {panel} pair {offset}")
                pair = json.loads(line)
                identify(pair, task, first + offset, second + offset)
                yield task, pair
        require(not stream.read(1), "unexpected observations")


def shortlist(scores, pool, count):
    choices = set(pool)
    order = []
    for _ in range(count):
        highest = max(scores[n] for n in choices)
        winner = max(
            (n for n in choices if highest - scores[n] <= TOLERANCE),
            key=preference,
        )
        order.append(winner)
        choices.remove(winner)
    return order


def candidates(end):
    return {
        "fixed": (*map(str, checkpoints(end)), *FIXED),
        "ema_swa": FIXED[1:],
    }


def select(means, development=None):
    finalists = {}
    for task, end in product(TASKS, BUDGETS):
        key = scope(task, "huber", end)
        pools = candidates(end)
        require(set(means[key]) == set(pools["fixed"]), "incomplete controls")
        if development is None:
            finalists[key] = {
                name: shortlist(means[key], names, 2) for name, names in pools.items()
            }
        else:
            finalists[key] = {
                name: shortlist(means[key], names, 1)[0]
                for name, names in development["picks"][key].items()
            }
    return {"means": means, "picks": finalists}


def calibration(folder, bases, panel, development=None):
    values = defaultdict(lambda: defaultdict(list))
    for task, pair in cases(folder, panel, bases):
        for run in pair["runs"]:
            frames = {str(f["step"]): f for f in run["checkpoints"]}
            for window, end in zip(run["windows"], BUDGETS, strict=True):
                require(window["end"] == end, "training budget")
                cell = values[scope(task, "huber", end)]
                for name in candidates(end)["fixed"]:
                    row = frames[name] if name.isdecimal() else window["averages"][name]
                    cell[name].append(row["quality"]["mean"])
    means = {}
    for key, group in values.items():
        means[key] = {}
        for method, scores in group.items():
            require(
                len(scores) == PANELS[panel] and all(map(math.isfinite, scores)),
                "missing calibration scores",
            )
            means[key][method] = st.fmean(scores)
    return select(means, development)
