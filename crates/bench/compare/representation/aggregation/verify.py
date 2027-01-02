"""Check the matched panels and estimate uncertainty across independent fits."""

import csv
import sys
from itertools import product
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean, stdev

ARCHIVE = Path(__file__).with_name("blocks.csv")
TASKS = {"cart": 2, "pendulum": 3}
VIEWS = ("Position", "History", "Full")
COUNTS = (8, 32)
BLOCKS = range(8)
POLICIES = ("direct", "search", "solved")
SCORES = (*POLICIES, "distance", "direct_gap", "search_gap", "random", "worst_delta")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read():
    rows = {}
    with ARCHIVE.open(newline="") as stream:
        for fields in csv.DictReader(stream):
            task, view = fields.pop("task"), fields.pop("view")
            b, k = int(fields.pop("block")), int(fields.pop("k"))
            key = task, view, k, b
            require(key not in rows, key)
            r = {
                name: float(v) if name in SCORES else int(v)
                for name, v in fields.items()
            }
            rows[key] = r
            require(all(map(isfinite, r.values())), key)
            pairs = r["pairs"]
            require(pairs == k * TASKS[task], "action coverage")
            require(1 <= r["minimum"] <= 4096 // pairs, "minimum support")
            require(pairs <= r["outcomes"] <= min(4096, (k + 1) * pairs), "outcomes")
            require(1 <= r["sweeps"] <= 1024 and pairs <= r["requests"] <= 1024, "work")
            require(min(r["distance"], r["direct_gap"], r["search_gap"]) >= 0, "loss")
            for policy in POLICIES:
                n = r[policy + "_limit"]
                if task == "cart":
                    steps = 32 * r[policy]
                    require(
                        steps.is_integer()
                        and 0 <= n <= 32
                        and n * 500 + 32 - n <= steps <= 16000,
                        key,
                    )
                else:
                    require(n == 32 and r[policy] <= 0, key)
            wins, losses, worst = r["wins"], r["losses"], r["worst_delta"]
            require(min(wins, losses) >= 0 and wins + losses <= 32, "pairs")
            require(
                (worst < 0) == (losses > 0) and (worst > 0) == (wins == 32), "minimum"
            )
            require(
                0 <= r["worst_index"] < 32
                and worst <= r["search"] - r["direct"] + 1e-9,
                "difference",
            )
            if task == "cart":
                total = 32 * (r["search"] - r["direct"])
                require(wins + losses * worst <= total <= wins * 499 - losses, key)
    require(
        rows.keys() == set(product(TASKS, VIEWS, COUNTS, BLOCKS)), "incomplete panel"
    )
    for task, b in product(TASKS, BLOCKS):
        require(
            len({rows[task, v, k, b]["random"] for v, k in product(VIEWS, COUNTS)})
            == 1,
            "uniform return",
        )
    return rows


def report(rows):
    print("task view k distance direct search solved direct_gap search_gap")
    for task, v, k in product(TASKS, VIEWS, COUNTS):
        group = [rows[task, v, k, b] for b in BLOCKS]
        gains = [r["search"] - r["direct"] for r in group]
        fields = ("distance", *POLICIES, "direct_gap", "search_gap")
        means = [fmean(r[f] for r in group) for f in fields]
        print(
            task,
            v,
            k,
            *[f"{x:.4f}" for x in means],
            "gain",
            f"{fmean(gains):.3f}",
            "SE",
            f"{stdev(gains) / sqrt(len(gains)):.3f}",
            "wins/losses",
            *[sum(r[f] for r in group) for f in ("wins", "losses")],
        )
    for task in TASKS:
        comparisons = [
            (rows[task, v, 8, b], rows[task, v, 32, b])
            for v, b in product(VIEWS, BLOCKS)
        ]
        smaller = [(x, y) for x, y in comparisons if y["distance"] < x["distance"]]
        print(
            task,
            "uniform",
            fmean(x["random"] for x, _ in comparisons),
            "lower distance",
            len(smaller),
            "lower return",
            {p: sum(y[p] < x[p] for x, y in smaller) for p in POLICIES},
        )
    better = [r for r in rows.values() if r["search_gap"] < r["direct_gap"]]
    print(
        "lower gap",
        len(better),
        "lower return",
        sum(r["search"] < r["direct"] for r in better),
    )
    print(
        "roots",
        sum(k for _, _, k, _ in rows),
        "direct and search requests",
        *(sum(r[f] for r in rows.values()) for f in ("pairs", "requests")),
    )


if __name__ == "__main__":
    report(read())
    if len(sys.argv) == 2:
        require(
            Path(sys.argv[1]).read_bytes() == ARCHIVE.read_bytes(), "replay differs"
        )
