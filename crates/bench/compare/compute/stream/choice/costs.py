"""Charge both prefixes once and report individual-horizon counters separately."""

import json
from itertools import product

import audit
from experiment import BLIND, PANELS
from records import BUDGETS, FIXED, TASKS, dates, require
from tables import table

ORIGINAL = ("wall_s", "worker_s", "controller_s", "peak_child_kib")
PREFIX = ("table_ns", "train_ns", "shared_exports_ns")
ENDING = (
    "updates_ns",
    "forward_ns",
    "greedy_ns",
    "split_ns",
    "pooled_ns",
    "tabular_ns",
)


def cardinalities(n, trained):
    fits = n * len(TASKS) if trained else 0
    observed = n * sum(TASKS.values()) * max(BUDGETS)
    points = [step for end in BUDGETS for step in dates(end)]
    return (
        fits,
        0 if trained else n * len(TASKS),
        observed if trained else 0,
        observed,
        len(set(points)) * fits,
        len(points) * len(FIXED) * fits,
        len(BUDGETS) * len(FIXED) * fits,
    )


def ledger(folder):
    panels, timings = [], []
    for name, n in PANELS.items():
        info = json.loads((folder / f"{name}-cost.json").read_bytes())
        meters = info["sums_ns"]
        peak = info["peak_bytes"]
        for task in TASKS:
            require(
                all(
                    meters[f"{task}.{min(BUDGETS)}"][k]
                    <= meters[f"{task}.{max(BUDGETS)}"][k]
                    for k in PREFIX
                ),
                "decreasing cumulative timer",
            )
        total = [
            sum(
                meters[f"{task}.{end}"][field]
                for task, end in product(TASKS, BUDGETS)
                if end == max(BUDGETS) or field in ENDING
            )
            for field in PREFIX + ENDING
        ]
        panels.append(
            (
                name,
                n,
                info["jobs"],
                *cardinalities(n, name in BLIND),
                *(info[k] for k in ORIGINAL),
                (folder / f"{name}.jsonl.xz").stat().st_size,
                *(x * 1e-9 for x in total),
            )
        )
        for task, end in product(TASKS, BUDGETS):
            key = f"{task}.{end}"
            clock = meters[key]
            buffers = peak[key]["average_bytes"]
            _, live, truth = audit.oracle(task)
            size = (len(truth) + 1) * 127 + max(map(len, truth)) * 128
            require(
                buffers >= 8 * size * len(FIXED) if name in BLIND else buffers == 0,
                "missing accumulator capacity",
            )
            require(
                clock["exports_ns"] <= clock["shared_exports_ns"]
                and (
                    end != min(BUDGETS)
                    or clock["exports_ns"] == clock["shared_exports_ns"]
                ),
                "inconsistent shared export times",
            )
            timings.append(
                (
                    name,
                    task,
                    end,
                    n,
                    len(live),
                    size,
                    4 * size,
                    8 * size,
                    buffers,
                    peak[key]["table_bytes"],
                    *(clock[k] / n / 1_000 for k in PREFIX + ("exports_ns",) + ENDING),
                )
            )
    return (
        table(
            "panel seeds jobs fits reused train_rows replay_rows exports pushes forward_batches "
            + " ".join(ORIGINAL)
            + " compressed_bytes "
            + " ".join(k.removesuffix("_ns") + "_s" for k in PREFIX + ENDING),
            panels,
        ),
        table(
            "panel task end seeds live parameters deployed_f32_bytes single_f64_bytes "
            "eight_bytes table_bytes "
            + " ".join(
                k.removesuffix("_ns") + "_us" for k in PREFIX + ("exports_ns",) + ENDING
            ),
            timings,
        ),
    )
