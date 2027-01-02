"""Use only matched development and validation data to choose the fixed controls."""

import statistics as st
from collections import defaultdict
from itertools import product

from cohort import (
    BUDGETS,
    CALIBRATION,
    COUNTS,
    FIXED,
    MODELS,
    TASKS,
    TOL,
    read,
    require,
)
from evidence import audit, inspect
from tables import table


def options():
    return [f"{model}/{m}" for m in (*COUNTS, 0) for model in MODELS] + [
        f"plan/{m}" for m in COUNTS
    ]


def shortlist(labels, means, n=3):
    pool = list(labels)
    result = []
    for _ in range(n):
        high = max(means[name] for name in pool)
        choice = next(name for name in pool if high - means[name] <= TOL)
        pool.remove(choice)
        result.append(choice)
    return result


def finalists(dev):
    return {
        "fixed": shortlist((f"{name}/1" for name in FIXED), dev),
        "grid": [
            entry
            for m in (*COUNTS, 0)
            for entry in shortlist((f"{name}/{m}" for name in MODELS), dev)
        ],
        "planner": shortlist((f"plan/{m}" for m in COUNTS), dev),
    }


def score(fit, label):
    name, m = label.split("/")
    return audit.returns(fit.task, fit.policy(name, int(m)))[0]


def measure(folder, name, bases, development):
    require(
        name in CALIBRATION and (name == "development") == (development is None),
        "calibration order",
    )
    cells = {}
    for task, end in product(TASKS, BUDGETS):
        key = f"{task}.{end}"
        labels = (
            options()
            if development is None
            else sorted(
                {
                    label
                    for group in finalists(development[key]).values()
                    for label in group
                }
            )
        )
        cells[key] = {k: [] for k in labels}
    for rows in read(folder, name, bases):
        for task, row in zip(TASKS, rows, strict=True):
            for fit in inspect(task, row, [0, 0]):
                for label, values in cells[f"{task}.{fit.end}"].items():
                    values.append(score(fit, label))
    result = defaultdict(dict)
    for key, block in cells.items():
        for tag, returns in block.items():
            require(
                len(returns) == CALIBRATION[name], "wrong number of calibration fits"
            )
            result[key][tag] = st.fmean(returns)
    return dict(result)


def choose(development, validation):
    rows = []
    winners = {}
    for task, end in product(TASKS, BUDGETS):
        key = f"{task}.{end}"
        dev, val = development[key], validation[key]
        require(set(dev) == set(options()), "incomplete development grid")
        groups = finalists(dev)
        require(
            {k for labels in groups.values() for k in labels} == set(val),
            "unexpected validation candidates",
        )
        picks = {
            group: shortlist(labels, val, 1)[0] for group, labels in groups.items()
        }
        fixed, grid, plan = (picks[g] for g in ("fixed", "grid", "planner"))
        winners[key] = {
            "fixed": fixed.split("/")[0],
            "grid": grid,
            "planner": int(plan.split("/")[1]),
        }
        rows.append(
            (
                task,
                end,
                len(dev),
                len(val),
                fixed,
                val[fixed],
                grid,
                val[grid],
                plan,
                val[plan],
            )
        )
    return winners, table(
        "task updates dev_per_fit validation_per_fit fixed score_fixed grid score_grid planner score_plan",
        rows,
    )


def reproduce(folder, bases, panels):
    dev = None
    for name in CALIBRATION:
        measured = measure(folder, name, bases, dev)
        require(measured == panels[name]["labels"], "different calibration scores")
        if name == "development":
            dev = measured
    return choose(dev, measured)
