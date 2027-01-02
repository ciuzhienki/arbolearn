"""Five clocks, two objectives, fixed controls, and predeclared screening rules."""

import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAG = HERE.parent / "lag"
sys.path.insert(1, str(LAG))

import design_lag as d
import gates
import timing
from design_lag import BUDGETS, PANELS, TABLES, TASKS, require

CLOCKS = tuple(
    f"{clock}_{loss}"
    for loss in ("H", "Q")
    for clock in ("H1", "H7", "H14", "H28", "F")
)
timing.CLOCKS = CLOCKS
STAGES = ("development", "screen")
GRID = [(c, r) for c in range(10) for r in range(16)]
FIXED = [(c, r) for r in (0, 15) for c in range(10)]
SELECTED = ("H1_H*", "H14_H*", "hard_H*", "H1_Q*", "H14_Q*", "hard_Q*", "I", "C")
NAMES = (
    *(f"{CLOCKS[c]}_{'U' if r == 0 else 'last'}" for c, r in FIXED),
    *SELECTED,
    *TABLES,
    "P",
)
PAIRS = (
    (0, 2),
    (5, 7),
    (5, 0),
    (7, 2),
    (20, 21),
    (23, 24),
    (20, 22),
    (23, 25),
    (26, 27),
    (26, 31),
    (0, 10),
    (5, 15),
    (0, 22),
    (5, 22),
    (25, 22),
    (26, 22),
)


def name(pair):
    c, r = pair
    return f"{CLOCKS[c]}_{d.RULES[r]}"


def bases(stages):
    hashes = dict(
        row.split() for row in (HERE / "seeds.sha256").read_text().splitlines()
    )
    require(tuple(hashes) == tuple(PANELS), "panels")
    used = set()
    for stage in stages:
        require(stage in STAGES, "no blind data")
        path = HERE / f"{stage}.seeds"
        require(d.digest(path) == hashes[stage], "seed digest")
        tasks = json.loads(path.read_text())
        require(set(tasks) == set(TASKS), "tasks")
        for task in TASKS:
            seed = tasks[task]
            require(len(seed) == 4 + (stage == "development"), "roles")
            for x in seed:
                require(
                    type(x) is int
                    and 2**55 <= x < 2**61
                    and x % 4096 == 0
                    and x not in used,
                    "seed collision or range",
                )
                used.add(x)
        yield tasks


def jobs(panel, roots, fixed):
    for task in TASKS:
        recipe = [
            GRID if panel == "development" else FIXED + fixed[task, n][0]
            for n in BUDGETS
        ]
        for i in range(1, PANELS[panel] + 1):
            seeds = [base + i for base in roots[task]]
            request = {
                "seeds": seeds[:4],
                "throughput": task == "throughput",
                "blind": False,
                "witness": i == 1,
                "rotation": (i - 1) % 10,
                "recipe": recipe,
            }
            yield task, i, request, seeds[4] if panel == "development" else None


def pick(means):
    require(len(means) == 163, "grid size")
    immediate = [0, 5]
    hard = [1, 2, 3, 4, 6, 7, 8, 9]
    sets = [[0], [2], hard[:4], [5], [7], hard[4:], immediate, hard]
    choices = [
        GRID[d.choose(means, [i for i, (arm, _) in enumerate(GRID) if arm in clocks])]
        for clocks in sets
    ]
    return choices, d.choose(means[160:], range(3))


def develop(scores):
    rows = [("task", "updates", *map(name, GRID), *TABLES)]
    choices = [("task", "updates", *SELECTED, "P")]
    fixed = {}
    for task in TASKS:
        for t in BUDGETS:
            values = scores[task, t]
            require(len(values) == 64, "development size")
            means = [st.fmean(col) for col in zip(*values, strict=True)]
            rows.append((task, t, *means))
            fitted, planner = pick(means)
            choices.append((task, t, *map(name, fitted), TABLES[planner]))
            fixed[task, t] = (fitted, planner)
    return fixed, d.text(rows), d.text(choices)


def passes(values, margin):
    require(len(values) == 128, "screen size")
    useful = min(gates.blocks(values)) > margin and st.fmean(
        values
    ) > margin + gates.se(values)
    return int(useful), int(gates.losses(values) <= 1)


def screen(scores, fixed):
    contrasts = [(*gates.LABELS, "mean_tolerance", "mean_gain", "risk")]
    flags = [
        (
            "task",
            "updates",
            "opportunity",
            "first",
            "second",
            "guard",
            "margin",
            "mean",
            "risk",
            "joint",
        )
    ]
    results = [("task", "same_loss", "simple", "tuned", "objective")]
    for task in TASKS:
        eligible = []
        same = int(len({fixed[task, n][0][6][0] for n in BUDGETS}) == 1)
        for t in BUDGETS:
            rows = scores[task, t]
            require(
                len(rows) == 128 and all(len(r) == len(NAMES) for r in rows),
                "missing screen",
            )
            changes = []
            for x, y in PAIRS:
                values = [gates.delta(row[x], row[y]) for row in rows]
                changes.append(values)
                contrasts.append(
                    (
                        task,
                        t,
                        NAMES[x],
                        NAMES[y],
                        *gates.summary(values),
                        passes(values, -0.0005)[0],
                        *passes(values, 0.0005),
                    )
                )
            selected = fixed[task, t][0][6][0]
            require(selected in (0, 5), "immediate selection")
            criteria = (
                ("simple", 1, 13, -0.0005),
                ("tuned", 9, 7 + int(selected == 5), -0.0005),
                ("objective", 4, 15, 0.0005),
            )
            qualified = []
            for label, a, b, margin in criteria:
                ids = (a, b, 16) if label == "tuned" else (a, b)
                mean, risk = map(
                    min,
                    zip(*(passes(changes[i - 1], margin) for i in ids), strict=True),
                )
                flags.append(
                    (
                        task,
                        t,
                        label,
                        a,
                        b,
                        16 if label == "tuned" else "-",
                        margin,
                        mean,
                        risk,
                        mean * risk,
                    )
                )
                qualified.append(mean * risk * (same if label == "tuned" else 1))
            eligible.append(qualified)
        results.append((task, same, *map(min, zip(*eligible, strict=True))))
    return d.text(results), d.text(contrasts), d.text(flags)
