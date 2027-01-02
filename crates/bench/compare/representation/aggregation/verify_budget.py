"""Recompute the paired budget and readout contrasts without pooling tasks or views."""

import csv
import sys
from itertools import product
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean, stdev

from verify import BLOCKS, TASKS, VIEWS, require

ARCHIVE = Path(__file__).with_name("budgets.csv")
REF = {
    "direct": "direct",
    "solved": "direct",
    "search32": "direct",
    "search256": "search32",
    "max32": "search32",
    "max256": "search256",
}
INTS = ("requests", "steps", "changed", "wins", "losses", "worst_index")
MEASURES = ("discounted", "model", "real", "fixed_gap", "live_gap")
EPS = 1e-6


def read():
    rows = {}
    with ARCHIVE.open(newline="") as stream:
        for fields in csv.DictReader(stream):
            key = (
                fields.pop("task"),
                fields.pop("view"),
                int(fields.pop("block")),
                fields.pop("method"),
            )
            require(key not in rows, key)
            rows[key] = {
                k: int(v) if k in INTS else float(v) for k, v in fields.items() if v
            }
    require(rows.keys() == set(product(TASKS, VIEWS, BLOCKS, REF)), "missing rows")
    for (task, v, b, m), r in rows.items():
        base = rows[task, v, b, REF[m]]
        opt = rows[task, v, b, "solved"]
        require(all(map(isfinite, r.values())), "finite scores")
        require(
            0 <= r["tv"] <= 1 and min(r["fixed_gap"], r["live_gap"]) >= -EPS,
            "occupancy",
        )
        require(
            opt["fixed_gap"] == opt["live_gap"] == 0
            and opt["discounted"] + EPS >= r["discounted"],
            "model optimum",
        )
        require(0 <= r["changed"] <= 32 and 0 <= r["worst_index"] < 32, "indices")
        wins, losses, worst = r["wins"], r["losses"], r["worst_delta"]
        require(min(wins, losses) >= 0 and wins + losses <= 32, "paired counts")
        require(
            (worst < 0) == (losses > 0) and (worst > 0) == (wins == 32), "paired sign"
        )
        require(worst <= r["real"] - base["real"] + EPS, "paired loss")
        if not r["changed"]:
            same = all(r[k] == base[k] for k in (*MEASURES, "tv"))
            require(wins + losses == 0 and same, "same policy")
        if task == "cart":
            require(
                r["steps"] == 32 * r["real"] and 1 <= r["model"] <= 500 + EPS,
                "survival",
            )
        else:
            require(r["steps"] == 6400 and max(r["real"], r["model"]) <= 0, "pendulum")
        if m.startswith("search"):
            require(0 <= r["optimal_share"] <= 1 and r["visit_gap"] >= -EPS, "visits")
            require(
                rows[task, v, b, "direct"]["requests"]
                <= r["requests"]
                <= 32 * int(m[6:]),
                "calls",
            )
        elif m == "direct":
            require(32 <= r["requests"] <= 32 * TASKS[task], "direct")
        else:
            require(r["requests"] == 0, "shared tree")
    return rows


def effects(rows, task, view, method):
    for b in BLOCKS:
        r = rows[task, view, b, method]
        ref = rows[task, view, b, REF[method]]
        a, b_model, c, g, h = (r[k] - ref[k] for k in MEASURES)
        yield a, b_model - a, c - b_model, c, g, h


def estimate(values):
    return f"{fmean(values):.4f} ({stdev(values) / sqrt(len(values)):.4f})"


def report(rows):
    print(
        "method vs reference | discounted | horizon | transfer | real | fixed gap | live gap | losses, lower A, higher B, lower fixed gap"
    )
    for task, v in product(TASKS, VIEWS):
        print(task, v)
        for m, ref in REF.items():
            group = [rows[task, v, b, m] for b in BLOCKS]
            real = estimate([r["real"] for r in group])
            fields = (
                ("tv", "optimal_share", "visit_gap")
                if m.startswith("search")
                else ("tv",)
            )
            print(m, "real", real, {k: fmean(r[k] for r in group) for k in fields})
            if m == ref:
                continue
            results = list(effects(rows, task, v, m))
            losses = [d for d in results if d[3] < -EPS]
            counts = (
                len(losses),
                sum(d[0] < -EPS for d in losses),
                sum(d[0] + d[1] > EPS for d in losses),
                sum(d[4] < -EPS for d in losses),
            )
            print(m, "vs", ref, *map(estimate, zip(*results)), *counts)


if __name__ == "__main__":
    report(read())
    if len(sys.argv) == 2:
        require(
            Path(sys.argv[1]).read_bytes() == ARCHIVE.read_bytes(), "replay differs"
        )
