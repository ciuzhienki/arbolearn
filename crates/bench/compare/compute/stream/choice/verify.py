"""Verify the action order, both parameter projections, policy selection, and exact returns."""

import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit
import empirical
from experiment import CALIBRATION, PANELS, fixed, panel, prior
from records import BUDGETS, FIXED, TASKS, dates, require


@dataclass
class Readout:
    task: str
    end: int
    names: dict
    outcomes: dict
    advantage: float
    planned: bytes


def weights(method):
    if method == "uniform":
        return [1 / 9] * 9
    n = int(method[3:])
    if method.startswith("swa"):
        return [0.0] * (9 - n) + [1 / n] * n
    factor = 1 - 1 / n
    return [factor**8] + [factor**i / n for i in reversed(range(8))]


def predictions(window, old):
    if old is None:
        data = window["predictions"]
        frames = [{"projections": p} for p in data["points"]]
        records = [
            {"q": q, "projections": checks}
            for q, checks in zip(data["q"], data["projections"], strict=True)
        ]
    else:
        indexed = {p["step"]: p for p in old["checkpoints"]}
        frames = [indexed[t] for t in dates(window["end"])]
        previous = old["windows"][BUDGETS.index(window["end"])]
        require(previous["end"] == window["end"], "calibration horizon")
        records = [previous["averages"][name] for name in FIXED]
    for frame in frames:
        audit.vector(frame["projections"], 2)
    for name, row in zip(FIXED, records, strict=True):
        audit.projections(frames, row, weights(name))
    return records


def policy(task, menus, truth, bits):
    q = audit.decode(bits, menus)
    actions = bytes(
        menu[row.index(max(row))] for menu, row in zip(menus, q, strict=True)
    )
    mean, start = audit.returns(task, actions)
    measure = audit.decisions(list(zip(q, truth, strict=True)))
    return audit.Outcome(
        mean,
        start,
        measure["regret"],
        measure["concordance"],
        measure["optimal"],
        measure["gap_mae"],
        actions,
    )


def read(task, masks, window, controls, old):
    end = window["end"]
    _, live, truth = audit.oracle(task)
    for menu, options in zip(masks, truth, strict=True):
        require(
            all(type(x) is int for x in menu)
            and sorted(menu) == list(range(len(options))),
            "invalid order",
        )
    menus = [masks[s] for s in live]
    target = [[truth[s][a] for a in masks[s]] for s in live]
    records = predictions(window, old)
    outcomes = {}
    for name, row in zip(FIXED, records, strict=True):
        outcomes[name] = policy(task, menus, target, row["q"])
        if old is not None:
            require(
                abs(row["quality"]["mean"] - outcomes[name].mean) < 1e-9,
                "calibration policy return",
            )

    kernels = empirical.tables(window["cells"], masks, end)
    values = []
    for table, reported in zip(kernels, window["estimates"], strict=True):
        estimates = [
            empirical.estimate(table, outcomes[name].actions) for name in FIXED
        ]
        audit.vector(reported, len(FIXED))
        require(
            all(abs(v - w) < 1e-9 for v, w in zip(estimates, reported, strict=True)),
            "empirical return",
        )
        values.append(estimates)
    anchor = FIXED.index(controls["fixed"])
    robust, _ = empirical.choose(values[:2], anchor)
    pooled, _ = empirical.choose(values[2:], anchor)
    require(
        (robust, pooled) == (window["selected"], window["comparison"]),
        "independent selection mismatch",
    )
    planned = empirical.greedy_table(kernels[-1], masks)
    require(planned == window["tabular"], "different empirical planning policy")
    advantage = empirical.choose(window["estimates"][2:], anchor)[1]
    names = controls | {
        "uniform": "uniform",
        "choice": FIXED[robust],
        "pooled": FIXED[pooled],
    }
    return Readout(
        task, end, names, outcomes, advantage, bytes(planned[s] for s in live)
    )


def verified(folder, guard, name, bases):
    controls = fixed()
    inputs = prior(guard, name) if name in CALIBRATION else None
    runs = defaultdict(list)
    for rows in panel(folder, name, bases):
        previous = next(inputs) if inputs else None
        for i, (task, row) in enumerate(zip(TASKS, rows, strict=True)):
            old = None
            if previous:
                info, old = previous[i]
                require(
                    all(info[key] == row[key] for key in ("legal", "initial", "spec")),
                    "different calibration problem",
                )
            for end, window in zip(BUDGETS, row["windows"], strict=True):
                result = read(task, row["legal"], window, controls[task, end], old)
                runs[task, end].append(result)
    require(inputs is None or next(inputs, None) is None, "extra old trajectories")
    require(
        len(runs) == 6 and all(len(group) == PANELS[name] for group in runs.values()),
        "missing trajectories",
    )
    print(
        f"{name} checked {PANELS[name] * 3} trajectories", file=sys.stderr, flush=True
    )
    return runs
