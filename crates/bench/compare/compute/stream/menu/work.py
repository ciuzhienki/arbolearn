"""Check cumulative clocks and distinguish panel totals from single-horizon work."""

from collections import Counter, defaultdict
from itertools import product
from statistics import median

import design as d
from measures import parameter_count
from records import BUDGETS, FIXED, dates, require
from tables import table

PREFIX = (
    "sampling_both_ns",
    "setup_both_ns",
    "proof_both_ns",
    "train_ns",
    "exports_union_ns",
    "reads_union_ns",
)
EXTRA = ("solo_exports_ns", "solo_reads_ns", "updates_ns", "forward_ns")
PLANNER = ("table_ns", "plan1_ns", "plan2_ns", "plan4_ns", "plan8_ns")
MODELS = (*PREFIX, *EXTRA)
RAM = ("average_bytes", "table_bytes", "count_bytes")
CLOCKS = ("wall_s", "worker_cpu_s", "driver_cpu_s", "driver_child_high_water_kib")


def check(task, rows):
    require(len(rows) == len(BUDGETS), "missing budget timing")
    for item in rows:
        if "table_ns" in item:
            require(set(item) == {*PLANNER, *RAM[1:]}, "planner fields")
            require(rows[0]["table_ns"] <= rows[1]["table_ns"], "shorter table clock")
        else:
            require(set(item) == {*MODELS, RAM[0]}, "model fields")
            require(
                rows[0]["exports_union_ns"] == rows[0]["solo_exports_ns"]
                and rows[1]["exports_union_ns"]
                <= rows[0]["exports_union_ns"] + rows[1]["solo_exports_ns"]
                and rows[0]["setup_both_ns"] == rows[1]["setup_both_ns"]
                and rows[0]["proof_both_ns"] == rows[1]["proof_both_ns"]
                and all(rows[0][k] <= rows[1][k] for k in PREFIX)
                and item["setup_both_ns"]
                > item["proof_both_ns"] + item["sampling_both_ns"]
                and rows[0]["sampling_both_ns"] == rows[1]["sampling_both_ns"]
                and rows[0]["reads_union_ns"] == rows[0]["solo_reads_ns"]
                and item["reads_union_ns"] >= item["solo_reads_ns"]
                and rows[1]["reads_union_ns"]
                <= rows[0]["reads_union_ns"] + rows[1]["solo_reads_ns"]
                and item["solo_exports_ns"] <= item["exports_union_ns"]
                and item[RAM[0]] >= parameter_count(task) * 8 * len(FIXED),
                "inconsistent trajectory clocks",
            )
        require(
            all(type(n) is int and n > 0 for n in item.values()), "invalid measurement"
        )


class Meter:
    def __init__(self):
        self.totals = defaultdict(Counter)

    def add(self, task, measured):
        for method, rows in zip((*d.ARMS, "planner"), measured, strict=True):
            if method == "planner":
                for item in rows:
                    item.update(zip(PLANNER[1:], item.pop("plan_ns"), strict=True))
            check(task, rows)
            for end, item in zip(BUDGETS, rows, strict=True):
                target = self.totals[f"{task}.{method}.{end}"]
                for name, v in item.items():
                    if name in RAM:
                        target[name] = max(target[name], v)
                    else:
                        target[name] += v

    def result(self):
        return {key: dict(value) for key, value in self.totals.items()}


def latency(rows):
    result = []
    for task, row in zip(d.c.TASKS, rows, strict=True):
        require(
            set(row) == {"task", "network", "lookup"} and row["task"] == task,
            "latency fields",
        )
        for method in ("network", "lookup"):
            values = row[method]
            require(
                len(values) == d.BLOCKS
                and all(type(n) is int and n > 0 for n in values),
                "latency timing",
            )
            times = [v / d.CALLS for v in values]
            result.append(
                (
                    task,
                    method,
                    d.WARM,
                    d.BLOCKS,
                    d.CALLS,
                    min(times),
                    median(times),
                    max(times),
                )
            )
    return result


def report(folder, infos):
    totals = []
    timing = []
    measurements = latency(infos["development"]["latency"])
    for name, n in d.PANELS.items():
        info = infos[name]
        memory = info["sums_ns_peak_bytes"]
        for task, mode in product(d.c.TASKS, (*d.ARMS, "planner")):
            rows = [memory[f"{task}.{mode}.{end}"] for end in BUDGETS]
            check(task, rows)
            for end, v in zip(BUDGETS, rows, strict=True):
                weights = 0 if mode == "planner" else 4 * parameter_count(task)
                mask = memory[f"{task}.planner.{end}"]["count_bytes"]
                timing.append(
                    (
                        name,
                        task,
                        mode,
                        end,
                        n,
                        weights,
                        mask,
                        v.get("average_bytes", 0),
                        v.get("table_bytes", 0),
                        *(
                            v[k] / n / 1000 if k in v else "na"
                            for k in MODELS + PLANNER
                        ),
                    )
                )
        fits = n * len(d.ARMS) * len(d.c.TASKS)
        unique = n * max(BUDGETS) * sum(d.c.TASKS.values())
        reads = fits * len(d.READS)
        forecasts = fits * len(BUDGETS) * len(FIXED)
        pushes = fits * len(FIXED) * sum(len(dates(t)) for t in BUDGETS)
        plans = n * len(d.c.TASKS) * len(BUDGETS) * len(d.c.COUNTS)
        labels = n * sum(len(v) for v in info.get("labels", {}).values())
        totals.append(
            (
                name,
                n,
                info["jobs"],
                fits,
                unique,
                unique * len(d.ARMS),
                reads,
                pushes,
                forecasts,
                reads + forecasts,
                plans,
                labels,
                *(info[k] for k in CLOCKS),
                info.get("scoring_s", 0),
                info.get("scoring_cpu_s", 0),
                info.get("latency_wall_s", 0),
                info.get("latency_worker_cpu_s", 0),
                (folder / f"{name}.jsonl.xz").stat().st_size,
            )
        )
    return {
        "panels.tsv": table(
            "panel seeds jobs fits samples training_rows reads pushes average_calls total_calls plans labels "
            + " ".join(CLOCKS)
            + " scoring_s scoring_cpu_s latency_wall_s latency_worker_cpu_s bytes",
            totals,
        ),
        "timing.tsv": table(
            "panel task arm updates fits weights_bytes count_bytes average_bytes table_bytes "
            + " ".join(k.removesuffix("_ns") + "_us" for k in MODELS + PLANNER),
            timing,
        ),
        "latency.tsv": table(
            "task method warmup blocks calls_per_block min_ns median_ns max_ns",
            measurements,
        ),
    }
