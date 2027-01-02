"""Print the timing table for one or more run directories named by architecture.

Each directory must contain audit.csv and time.csv.
Run `python3 summary.py aarch64 x86_64 > timings.csv` to compare two machines.
"""

import csv
import math
import sys
from pathlib import Path
from statistics import median

TASKS = ("pendulum", "cartpole", "lake", "cliff")
AUDIT = (1, 2, 3, 4, 8, 12, 13, 14, 16, 17, 32, 64, 128, 256)
TIMED = (4, 12, 13, 14, 32, 64, 128, 256)
METHODS = ("full", "once", "external", "cache")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    with path.open(encoding="ascii", newline="") as file:
        for row in csv.DictReader(file, strict=True):
            require(None not in row and all(row.values()), f"{path} malformed row")
            yield {
                key: value if key in {"task", "model_reward_sd"} else int(value)
                for key, value in row.items()
            }


def check_work(row):
    where = f"{row['task']} budget {row['budget']}"
    require(row["full_visits"] == row["budget"] * row["roots"], where)
    require(0 <= row["checksum"] < 2**64, f"{where} checksum")
    for short, long in (("cache", "external"), ("external", "full")):
        visits = row[long + "_visits"] - row[short + "_visits"]
        fresh = row[long + "_requests"] - row[short + "_requests"]
        require(visits >= fresh >= 0, where)
    require(row["cache_visits"] >= row["cache_requests"] >= row["roots"] > 0, where)


def verify_audit(path):
    cells = ((t, b) for t in TASKS for b in AUDIT)
    previous_budget, previous_roots = 0, 0
    for row, (task, budget) in zip(load(path), cells, strict=True):
        require((row["task"], row["budget"]) == (task, budget), f"{path} case order")
        n = 25600 if task == "pendulum" and 12 <= budget <= 14 else 2048
        require(row["roots"] == n, f"{path} audit size")
        if budget == AUDIT[0]:
            previous_budget, previous_roots = 0, 0
        require(row["prev_budget"] == previous_budget, "previous budget")
        require(row["prev_matched"] == min(previous_roots, n), "matched roots")
        previous_budget, previous_roots = budget, n
        require(0 <= row["changed_action"] <= row["prev_matched"] <= n, "changes")
        require(
            0 <= row["exact_ties"] <= row["visit_ties"] <= n - row["lead_one"] <= n,
            "ties",
        )
        require(0 <= row["external_early"] <= row["cache_early"] <= n, "early")
        require(
            0 <= row["replay_only"] <= row["extra_early"] <= row["cache_early"], "extra"
        )
        require(
            row["extra_early"] >= row["cache_early"] - row["external_early"],
            "added stops",
        )
        sd = float(row["model_reward_sd"])
        require(math.isfinite(sd) and sd >= 0, "reward deviation")
        check_work(row)


def summarize(arch, task, budget, rows):
    n = rows[0]["roots"]
    for i, row in enumerate(rows):
        key = (row["task"], row["budget"], row["round"], row["order"], row["roots"])
        require(key == (task, budget, i, (i + 2) % 4, n), f"{arch} timing design")
        require(0 <= row["offset"] < 25600 and 0 < n <= 25600, "timing window")
        require(all(row[m + "_ns"] > 0 for m in METHODS), "elapsed time")
        check_work(row)
    data = {"arch": arch, "task": task, "budget": budget, "roots_per_block": n}
    for unit in ("visits", "requests"):
        for method in ("full", "external", "cache"):
            key = method + "_" + unit
            data[key] = sum(r[key] for r in rows)
    for numerator, denominator in (
        ("once", "full"),
        ("external", "once"),
        ("cache", "once"),
        ("cache", "external"),
        ("cache", "full"),
    ):
        ratios = sorted(r[numerator + "_ns"] / r[denominator + "_ns"] for r in rows)
        key = numerator + "_over_" + denominator
        data[key] = median(ratios)
        if numerator == "cache" and denominator != "full":
            data[key + "_4th"], data[key + "_13th"] = ratios[3], ratios[12]
    for method in METHODS:
        ns = [r[method + "_ns"] for r in rows]
        data[method + "_median_us"] = median(ns) / (1000 * n)
        data[method + "_p95_us"] = max(ns) / (1000 * n)
        data[method + "_roots_s"] = n * len(rows) * 1e9 / sum(ns)
    return {k: f"{v:.4f}" if isinstance(v, float) else v for k, v in data.items()}


def table(arch, timings):
    rows = list(load(timings))
    cells = [(t, b) for t in TASKS for b in TIMED]
    require(len(rows) == 16 * len(cells), f"{arch} block count")
    for i, (task, budget) in enumerate(cells):
        yield summarize(arch, task, budget, rows[16 * i : 16 * (i + 1)])


def main(directories):
    reference = None
    result = []
    require(directories, "expected at least one run directory")
    require(
        len({p.name for p in directories}) == len(directories), "duplicate run name"
    )
    for directory in directories:
        audit = directory / "audit.csv"
        verify_audit(audit)
        raw = audit.read_bytes()
        if reference is None:
            reference = raw
        require(reference == raw, f"{audit} differs from first audit")
        result.extend(table(directory.name, directory / "time.csv"))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)


if __name__ == "__main__":
    try:
        main([Path(arg) for arg in sys.argv[1:]])
    except (ValueError, KeyError, OSError, csv.Error) as error:
        raise SystemExit(str(error)) from error
