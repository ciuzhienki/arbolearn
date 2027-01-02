"""Verify the fresh partial-pass trial and reduce the original 64-seed panels."""

import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

TASKS = {"binary": 1, "cart": 500, "pendulum": 200}
SCENARIOS = ("Sequential", "BySlot", "Shared")
STARTS = (28503000, 28504000)
COUNTS = ("visits", "paid", "full_steps", "steps", "after_skip")


def check(condition, row):
    if not condition:
        raise ValueError(f"invalid certificate row {row!r}")


def read(path):
    rows = defaultdict(dict)
    with path.open(newline="") as file:
        for item in csv.DictReader(file):
            task = item.pop("task")
            mode = item.pop("scenario")
            row = {key: int(value) for key, value in item.items()}
            seed = row["seed"]
            first = next(start for start in STARTS if start <= seed < start + 64)
            key = (task, mode, first, row["rounds"], row["extra"])
            check(seed not in rows[key], key)
            full, paid, elapsed, actual, later = (row[k] for k in COUNTS)
            width = row["width"]
            winner, leader = row["winner"], row["leader"]
            check(width == 8 and full == width * row["rounds"] + row["extra"], row)
            check(0 <= winner < width and 0 <= leader < row["extra"], row)
            check(winner >= row["extra"] or leader == winner, row)
            check(
                row["changed"] in (0, 1) and row["changed"] <= (winner != leader), row
            )
            if task != "binary":
                check(row["changed"] == (winner != leader), row)
            check(width <= paid <= full and 0 <= later <= paid - width, row)
            check(not later or paid < full, row)
            lo, hi = (1, 500) if task == "cart" else (TASKS[task], TASKS[task])
            check(lo * paid <= actual <= hi * paid, row)
            check(lo * (full - paid) <= elapsed - actual <= hi * (full - paid), row)
            rows[key][seed] = row
    return rows


def summary(rows):
    keys = itertools.product(TASKS, SCENARIOS, STARTS, (4, 16), (1, 4, 7))
    for key in keys:
        group = rows.pop(key)
        first = key[2]
        check(set(group) == set(range(first, first + 64)), key)

        def mask(test, first=first, group=group):
            bits = sum(int(test(row)) << (seed - first) for seed, row in group.items())
            return f"{bits:016x}"

        costs = [sum(row[k] for row in group.values()) for k in COUNTS]
        yield (
            *key,
            *costs,
            mask(lambda r: r["winner"] >= r["extra"]),
            mask(lambda r: r["changed"]),
            mask(lambda r: r["paid"] < r["visits"]),
        )
    check(not rows, list(rows))


if __name__ == "__main__":
    output = list(summary(read(Path(sys.argv[1]))))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "task",
            "scenario",
            "first",
            "rounds",
            "extra",
            *COUNTS,
            "short_winner",
            "changed_action",
            "saved_work",
        )
    )
    writer.writerows(output)
