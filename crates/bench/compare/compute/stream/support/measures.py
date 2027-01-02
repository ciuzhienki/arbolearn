"""Validate phase clocks and count work without double charging overlapping reads."""

import json
import math
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))

import audit
from cohort import (
    BUDGETS,
    CALIBRATION,
    COUNTS,
    DATES,
    FIXED,
    PANELS,
    TASKS,
    digest,
    require,
)
from records import dates
from tables import table

PREFIX = ("setup", "train", "table", "exports", "reads")
WINDOW = ("updates", "forward", "mask", "score", *(f"plan{m}" for m in COUNTS))
RAM = ("table_bytes", "count_bytes", "average_bytes")
CLOCKS = ("wall_s", "worker_cpu_s", "controller_cpu_s", "stage_child_peak_kib")


def parameter_count(task):
    _, _, truth = audit.oracle(task)
    return (len(truth) + 1) * 127 + max(map(len, truth)) * 128


def validate(task, rows):
    previous = None
    for end, values in zip(BUDGETS, rows, strict=True):
        require(
            set(values) == {*PREFIX, *WINDOW, *RAM, "solo_exports"}
            and all(type(v) is int and v > 0 for v in values.values()),
            "component measurement",
        )
        if previous is None:
            require(values["exports"] == values["solo_exports"], "shared short reads")
        else:
            require(
                all(values[k] >= previous[k] for k in PREFIX)
                and values["setup"] == previous["setup"]
                and values["exports"] <= previous["exports"] + values["solo_exports"],
                "overlapping prefixes",
            )
        require(
            values["exports"] >= values["solo_exports"]
            and values["average_bytes"] >= 8 * parameter_count(task) * len(FIXED),
            "accumulator payload",
        )
        previous = values


class Meter:
    def __init__(self):
        self.totals = defaultdict(Counter)
        self.peak = defaultdict(Counter)

    def add(self, task, meters):
        values = []
        for end, item in zip(BUDGETS, meters, strict=True):
            row = {key.removesuffix("_ns"): v for key, v in item.pop("prefix").items()}
            row.update(
                {
                    f"plan{floor}": v
                    for floor, v in zip(COUNTS, item.pop("plan_ns"), strict=True)
                }
            )
            row.update({key.removesuffix("_ns"): v for key, v in item.items()})
            values.append(row)
            key = f"{task}.{end}"
            for name, v in row.items():
                if name in RAM:
                    self.peak[key][name] = max(self.peak[key][name], v)
                else:
                    self.totals[key][name] += v
        validate(task, values)

    def result(self):
        return {key: dict(v | self.peak[key]) for key, v in self.totals.items()}


def metadata(folder, name, binary, source, lock):
    info = json.loads((folder / f"{name}.json").read_bytes())
    require(
        info["panel"] == name
        and info["seeds"] == PANELS[name]
        and info["jobs"] >= 1
        and info["sha256"] == digest(folder / f"{name}.jsonl.xz")
        and info["worker"] == binary
        and info["source"] == source
        and info["lock"] == lock,
        "mismatched collection",
    )
    clocks = CLOCKS
    if name in CALIBRATION:
        clocks += ("scoring_s", "scoring_cpu_s")
        require("labels" in info, "missing calibration labels")
    else:
        require(
            not {"labels", "scoring_s", "scoring_cpu_s"}.intersection(info),
            "blind labels",
        )
    require(all(math.isfinite(info[k]) and info[k] > 0 for k in clocks), "invalid cost")
    for task in TASKS:
        validate(
            task, [info["sums_ns_peaks_bytes"][f"{task}.{end}"] for end in BUDGETS]
        )
    return info


def work(n):
    fits = n * len(TASKS)
    rows = n * max(BUDGETS) * sum(TASKS.values())
    reads = len(DATES) * fits
    calls = fits * len(BUDGETS) * len(FIXED)
    updates = fits * len(FIXED) * sum(len(dates(end)) for end in BUDGETS)
    return (
        fits,
        rows,
        reads,
        updates,
        calls,
        calls + reads,
        calls,
        fits * len(BUDGETS) * len(COUNTS),
    )


def reports(folder, panels):
    totals = []
    timing = []
    for name, n in PANELS.items():
        info = panels[name]
        meters = info["sums_ns_peaks_bytes"]
        summed = Counter()
        for task, end in product(TASKS, BUDGETS):
            v = meters[f"{task}.{end}"]
            summed.update({k: v[k] for k in WINDOW})
            if end == max(BUDGETS):
                summed.update({k: v[k] for k in PREFIX})
            p = parameter_count(task)
            timing.append(
                (
                    name,
                    task,
                    end,
                    n,
                    p,
                    4 * p,
                    8 * p,
                    *(v[k] for k in RAM),
                    *(v[k] / n / 1000 for k in (*PREFIX, "solo_exports", *WINDOW)),
                )
            )
        totals.append(
            (
                name,
                n,
                info["jobs"],
                *work(n),
                *(info[k] for k in CLOCKS),
                n * sum(len(v) for v in info.get("labels", {}).values()),
                info.get("scoring_s", 0),
                info.get("scoring_cpu_s", 0),
                (folder / f"{name}.jsonl.xz").stat().st_size,
                *(summed[k] * 1e-9 for k in PREFIX + WINDOW),
            )
        )
    return {
        "panels.tsv": table(
            "panel seeds jobs fits samples exports pushes mean_calls total_calls policies plans "
            + " ".join(CLOCKS)
            + " label_scores audit_wall_s audit_cpu_s bytes "
            + " ".join(k + "_s" for k in PREFIX + WINDOW),
            totals,
        ),
        "timing.tsv": table(
            "panel task updates seeds parameters deployed_f32_bytes mean_f64_bytes "
            + " ".join(RAM)
            + " "
            + " ".join(k + "_us" for k in (*PREFIX, "solo_exports", *WINDOW)),
            timing,
        ),
    }
