"""Validate the fixed and observed bounds, then summarize every task and deadline."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

TASKS = (
    "dry-standard",
    "slippery-standard",
    "slippery-large",
    "dry-cliff",
    "slippery-cliff",
)
HORIZONS = (1, 2, 3, 4, 5, 6, 8, 16, 64)
LENGTHS = (1, 2, 3, 5, 2, 4)
FIELDS = (
    "old",
    "static",
    "actual",
    "steps",
    "queries",
    "admitted",
    "physical",
    "metadata",
    "pair",
)


def correct(row):
    h = row["h"]
    steps = 4 + sum(min(h, n) for n in LENGTHS)
    queries = sum(min(h, n + 1) for n in LENGTHS)
    return (
        row["old"] == 14 + 12 * h
        and row["static"] == 10 + steps + queries
        and row["admitted"] == row["old"] - row["static"]
        and row["actual"] == 10 + row["steps"] + row["queries"]
        and 10 <= row["steps"] <= steps
        and 6 <= row["queries"] <= queries
        and 1 <= row["dynamics_batches"] <= min(h, max(LENGTHS))
        and 1 <= row["controller_batches"] <= min(h, max(LENGTHS) + 1)
        and 0 <= row["physical"] <= row["metadata"] <= 6
        and row["pair"] in (0, 1)
        and (h > 1 or row["metadata"] == row["pair"] == 0)
    )


def summarize(path, first):
    groups = defaultdict(list)
    missing = {
        (t, s, h) for t in TASKS for s in range(first, first + 32) for h in HORIZONS
    }
    with path.open() as f:
        for source in csv.DictReader(f):
            task = source.pop("task")
            row = {k: int(v) for k, v in source.items()}
            key = task, row["seed"], row["h"]
            if key not in missing or not correct(row):
                raise ValueError(key)
            missing.remove(key)
            groups[task, row["h"]].append(row)
    if missing:
        raise ValueError("incomplete panel")
    for t in TASKS:
        for h in HORIZONS:
            rows = groups[t, h]
            exact = sum(r["static"] == r["actual"] for r in rows)
            yield [
                path.stem,
                t,
                h,
                len(rows),
                exact,
                *(sum(r[k] for r in rows) for k in FIELDS),
            ]


if __name__ == "__main__":
    report = csv.writer(sys.stdout, lineterminator="\n")
    report.writerow(["panel", "task", "h", "cases", "exact", *FIELDS])
    for name, start in [("first", 71_301_000), ("second", 71_302_000)]:
        report.writerows(summarize(Path(sys.argv[1]) / (name + ".csv"), start))
