"""Reproduce the paired comparisons and check model and representation work."""

import csv
import sys
from itertools import product
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean, stdev

from verify import BLOCKS, TASKS, VIEWS, require

ARCHIVE = Path(__file__).with_name("prediction.csv")
MAPS = ("raw", "prediction")
POLICIES = ("direct", "search")
LOSSES = ("train_mean", "train_linear", "test_mean", "test_linear")
FLOATS = {*LOSSES, *POLICIES, *(p + k for p in POLICIES for k in ("_worst", "_model"))}


def read():
    rows = {}
    with ARCHIVE.open(newline="") as stream:
        for fields in csv.DictReader(stream):
            key = (
                fields.pop("task"),
                fields.pop("view"),
                int(fields.pop("block")),
                fields.pop("map"),
            )
            require(key not in rows, key)
            rows[key] = {
                k: float(v) if k in FLOATS else int(v) for k, v in fields.items() if v
            }
    require(rows.keys() == set(product(TASKS, VIEWS, BLOCKS, MAPS)), "missing fit")
    terminals = {}
    for (task, v, block, method), r in rows.items():
        base = rows[task, v, block, "raw"]
        require(all(map(isfinite, r.values())), "finite scores")
        pairs, maximum = r["pairs"], TASKS[task] * 32
        require(32 <= pairs == r["direct_calls"] <= maximum, "coverage")
        require((r["minimum"] == 0) == (pairs < maximum), "missing pairs")
        require(0 <= r["minimum"] <= 4096 // maximum, "minimum")
        require(pairs <= r["search_calls"] <= 8192, "search")
        for k in LOSSES:
            require((k in r) == (method == "prediction"), k)
            require(r.get(k, 0) >= 0, "squared error")
        live = 0
        for p in POLICIES:
            w, loss, worst = r[p + "_wins"], r[p + "_losses"], r[p + "_worst"]
            require(min(w, loss) >= 0 and w + loss <= 32, "starts")
            require(
                0 <= r[p + "_index"] < 32 and worst <= r[p] - base[p] + 1e-9,
                "minimum return",
            )
            require((worst < 0) == (loss > 0) and (worst > 0) == (w == 32), "sign")
            if method == "raw":
                require(w == loss == worst == 0, "raw reference")
            if task == "cart":
                require(1 <= r[p + "_model"] <= 500 + 1e-9, "model survival")
                steps = 32 * r[p]
                require(32 <= steps <= 16000 and steps.is_integer(), "survival")
                live += int(steps)
            else:
                require(max(r[p], r[p + "_model"]) <= 0, "pendulum cost")
                live += 32 * 200
        # Transform current rows twice and all successors except true terminals.
        n = 3 * 4096 + live - r["encodes"]
        require(0 <= n <= 4096 and (task == "cart" or n == 0), "map calls")
        require(terminals.setdefault((task, block), n) == n, "training stream")
        r["live"] = live
    return rows


def estimate(values):
    xs = list(values)
    return f"{fmean(xs):.7g} ({stdev(xs) / sqrt(len(xs)):.5g})"


def report(rows):
    for task, view in product(TASKS, VIEWS):
        group = [[rows[task, view, b, name] for b in BLOCKS] for name in MAPS]
        raw, pred = group
        print(task, view)
        gains = []
        for split in ("train", "test"):
            mean, fit = ([r[split + k] for r in pred] for k in ("_mean", "_linear"))
            gains.append([a - b for a, b in zip(mean, fit)])
            print(
                split,
                "mean",
                fmean(mean),
                "linear",
                fmean(fit),
                "gain",
                estimate(gains[-1]),
                "losses",
                sum(x < 0 for x in gains[-1]),
            )
        print("optimism", estimate(a - b for a, b in zip(*gains)))
        for method, data in zip(MAPS, group):
            print(
                method,
                "minimum",
                min(r["minimum"] for r in data),
                "search minus direct",
                estimate(r["search"] - r["direct"] for r in data),
            )
        for p in POLICIES:
            diff = [b[p] - a[p] for a, b in zip(raw, pred)]
            model = [b[p + "_model"] - a[p + "_model"] for a, b in zip(raw, pred)]
            print(
                p,
                "raw, prediction",
                *(fmean(r[p] for r in g) for g in group),
                "gain",
                estimate(diff),
                "losses",
                sum(d < 0 for d in diff),
                "model gain",
                estimate(model),
                "model optimism",
                *(estimate(r[p + "_model"] - r[p] for r in g) for g in group),
                "optimism change",
                estimate(m - d for m, d in zip(model, diff)),
            )
    for task, method in product(TASKS, MAPS):
        group = [r for (t, _, _, m), r in rows.items() if (t, m) == (task, method)]
        totals = {
            k: sum(r[k] for r in group)
            for k in ("pairs", "direct_calls", "search_calls", "encodes", "live")
        }
        width = TASKS[task] if method == "prediction" else 0
        totals.update(fits=width * len(group), evaluations=width * totals["encodes"])
        print(task, method, totals)


if __name__ == "__main__":
    report(read())
    if len(sys.argv) == 2:
        require(
            Path(sys.argv[1]).read_bytes() == ARCHIVE.read_bytes(), "replay differs"
        )
