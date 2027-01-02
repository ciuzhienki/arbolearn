"""Count all paired work separately from a standalone method at one budget."""

import gzip
from collections import Counter
from itertools import product

from worlds import BLIND, BUDGETS, CLOCK, CUTS, MASKS, PANELS, TABLES, e, require, text

CLOCK_KEYS = (
    "sample",
    "fit",
    "ring",
    *(f"avg{k}" for k in range(7)),
    "train_pi",
    "probe_pi",
    *(f"gap{k}" for k in range(8)),
    "step",
)
MODEL = e.data.MODEL.size
PROBES = 5


def times(folder, name):
    total = Counter()
    with gzip.open(folder / f"{name}.time.gz") as stream:
        for _ in range(2 * PANELS[name]):
            values = e.records.numbers(stream, CLOCK)
            require(all(x > 0 for x in values[:PROBES]), "probe clocks")
            total.update({("probe", k): x for k, x in enumerate(values[:PROBES])})
            pos = PROBES
            for main, v, t in product((True, False), MASKS, CUTS):
                part = values[pos : pos + len(CLOCK_KEYS)]
                pos += len(CLOCK_KEYS)
                require(
                    part[-1] == t
                    and all(x > 0 for x in part[:3])
                    and (
                        all(x > 0 for x in part[11:20])
                        if main
                        else not any(part[11:20])
                    ),
                    "fit clock structure",
                )
                total.update(
                    {
                        (main, v, t, key): n
                        for key, n in zip(CLOCK_KEYS, part, strict=True)
                    }
                )
            require(pos == len(values), "timer count")
        require(not stream.read(1), "trailing timers")
    return total


def panels(env):
    rows = [
        (
            "panel",
            "paired_jobs",
            "fitted_trajectories",
            "train_labels",
            "distinct_train_draws",
            "probe_labels",
            "distinct_probe_draws",
            "updates",
            "online_rows",
            "target_rows",
            "backups",
            "copies",
            "average_pushes",
            "anchor_rows",
            "probe_rows",
            "gap_rows",
            "K_old_policy_starts",
            "P_old_policy_starts",
            "H_old_policy_starts",
            "seconds",
            "checks",
        )
    ]
    for panel, n in PANELS.items():
        jobs = 2 * n
        # 672 draws on one action and 224 each on the other two, per state and per role.
        workload = (
            4,
            4 * 672 * 30,
            2 * 30 * (672 + 2 * 224),
            5 * 2520,
            2520,
            4 * 672,
            4 * 672 * 30,
            4 * 25 * 20,
            4 * 20 * 672,
            4 * 24,
            4 * 4 * 7 * 9,
            4 * 4 * 8 * 30,
            2 * 4 * 8 * 18,
            2 * 4 * 8 * 96,
            *(
                (2 * 4 * 7 * 96, 2 * 2 * 4 * 96, 2 * 2 * 4 * 96)
                if panel == "development"
                else (0, 0, 0)
            ),
        )
        rows.append(
            (
                panel,
                jobs,
                *(jobs * q for q in workload),
                env["panels"][panel]["seconds"],
                env.get(panel + "_seconds", 0.0),
            )
        )
    return text(rows)


def planning_cost(method, center):
    locations = 5 + int(center)
    pooled = method == "pooled"
    return (
        18 if pooled else 18 * locations,
        144 if pooled else 432 if center or method == "quadratic" else 288,
    )


def costs(timings, controls):
    """All times are in nanoseconds. Python planning and ranking get operation counts."""
    rows = [
        (
            "visible",
            "budget",
            "method",
            "training_labels",
            "probe_labels",
            "updates",
            "target_rows",
            "target_choices",
            "average_pushes",
            "rank_rows",
            "rank_backups",
            "plan_backups",
            "average_bytes",
            "deploy_bytes",
            "sample_ns",
            "fit_ns",
            "ring_ns",
            "probe_ns",
            "chosen_infer_ns_per_state",
        )
    ]
    n = sum(2 * PANELS[k] for k in BLIND)
    ns = Counter()
    for name in BLIND:
        ns.update(timings[name])

    def mean(*key):
        return ns[key] / n

    for v, t in product(MASKS, BUDGETS):
        for name in ("K", "U", "F", "S", "X", "A", "I", "J", "P", "H"):
            step = t - 84 if name in ("I", "A", "H", "J") else t
            table = name in ("P", "H")
            probe = step < t
            runs = 1 + int(name == "X")
            updates = step * runs * int(not table)
            pushes = {
                "K": 9,
                "U": 9,
                "F": 0,
                "S": 63,
                "X": 72,
                "A": 63,
                "I": 63,
                "J": 63,
            }.get(name, 0)
            rank = 42 if name in ("A", "I", "J") else 210 if name in ("S", "X") else 0
            if table:
                plans, deployed = planning_cost(TABLES[controls[v, t, name]], probe)
            else:
                plans, deployed = 0, MODEL
            sample = mean(True, v, step, "sample")
            fit = 0 if table else mean(True, v, step, "fit")
            copies = mean(True, v, step, "ring") if pushes else 0.0
            if name == "X":
                sample += mean(False, v, step, "sample")
                fit += mean(False, v, step, "fit")
                copies += mean(False, v, step, "ring")
            location = 0 if name == "A" else 3 if name == "J" else 1
            probe_ns = mean("probe", location) if probe else 0.0
            if probe and location:
                probe_ns = (probe_ns + mean("probe", location + 1)) / 2
            # Variable choices and planners use one action at inference. No time is imputed.
            idx = {"K": controls[v, t, "K"], "U": 0, "F": 7}.get(name)
            predict = mean(True, v, step, f"gap{idx}") / 96 if idx is not None else ""
            rows.append(
                (
                    v,
                    t,
                    name,
                    30 * step * runs,
                    2520 * probe,
                    updates,
                    20 * (runs + updates // 28) if updates else 0,
                    20 * updates,
                    pushes,
                    rank,
                    rank,
                    plans,
                    0 if not pushes else (9 + min(7, pushes // 9)) * MODEL,
                    deployed,
                    sample,
                    fit,
                    copies,
                    probe_ns,
                    predict,
                )
            )
    return text(rows)
