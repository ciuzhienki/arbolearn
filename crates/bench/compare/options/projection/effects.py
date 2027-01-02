"""Report within-task changes across paired fits of the review study."""

import csv
import sys
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev


def load(root):
    tasks = defaultdict(dict)
    for start in (2001, 2005, 2009, 2013, 2101, 2105, 2109, 2113):
        path = root / "review" / f"{start}-{start + 3}.csv"
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                task, block, arm = row["task"], int(row["block"]), row["arm"]
                fit = tasks[task].setdefault(block, {})
                if block not in range(start, start + 4) or arm in fit:
                    raise ValueError(f"misplaced or duplicate row in {path}")
                fit[arm] = row
    if len(tasks) != 14:
        raise ValueError("expected 14 tasks")
    for blocks in tasks.values():
        for fit in blocks.values():
            if set(fit) != set("plsrf"):
                raise ValueError("incomplete review")
            gains = {arm: float(row["validation_gain"]) for arm, row in fit.items()}
            winner = max("plsr", key=gains.get)
            if any(row["selected"] != winner for row in fit.values()):
                raise ValueError("choice disagrees with validation")
            fit["a"] = fit["l" if gains["l"] > 0 else "p"]
            fit["v"] = fit[winner]
    return tasks


def contrast(fits, arm, base):
    changes = []
    wins = losses = 0
    for fit in fits:
        a, b = fit[arm], fit[base]
        changes.append(float(a["delta"]) - float(b["delta"]))
        x, y = float(a["j"]), float(b["j"])
        tolerance = 1e-10 * (1 + abs(y))
        wins += x - y > tolerance
        losses += y - x > tolerance
    n = len(changes)
    return (
        f"{fmean(changes):.9f}",
        f"{stdev(changes) / sqrt(n):.9f}",
        wins,
        n - wins - losses,
        losses,
    )


def report(root, output):
    tasks = load(root)
    table = csv.writer(output, lineterminator="\n")
    pairs = ("lp", "sp", "rp", "rl", "ap", "vp", "va")
    fields = ("mean", "se", "higher", "tied", "lower")
    table.writerow(
        ["panel", "task", "fits"]
        + [f"{pair}_{field}" for pair in pairs for field in fields]
    )
    for panel, blocks in [
        ("replay", range(2001, 2017)),
        ("first", range(2101, 2109)),
        ("second", range(2109, 2117)),
        ("both", range(2101, 2117)),
    ]:
        for task, rows in sorted(tasks.items()):
            fits = [rows[block] for block in blocks]
            row = [panel, task, len(fits)]
            for arm, base in pairs:
                row.extend(contrast(fits, arm, base))
            table.writerow(row)


if __name__ == "__main__":
    report(Path(sys.argv[1]), sys.stdout)
