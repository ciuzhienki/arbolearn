"""Check intervention accounting and split the return change along the frozen path."""

import csv
import sys
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

from verify import require
from verify_return import BLOCKS, DURATIONS, check_pairs

BASE = (8, 8, 0)
TURN = (8, 8, 1)
CELLS = [(h, d, 0) for h, d in product(DURATIONS, repeat=2) if h >= d] + [TURN]


def read(name, replay):
    path = Path(__file__).with_name(name + ".csv")
    if replay:
        require(
            Path(replay).read_bytes() == path.read_bytes(), f"{name} replay differs"
        )
    with path.open(newline="") as src:
        for fields in csv.DictReader(src):
            yield {k: int(v) for k, v in fields.items()}


def check_panel(replay):
    rows = {}
    for r in read("replan", replay):
        cell = r["horizon"], r["duration"], r["turn"]
        key = r["block"], cell
        require(key not in rows, key)
        rows[key] = r
    require(rows.keys() == set(product(BLOCKS, CELLS)), "incomplete grid")
    for (b, (h, d, event)), r in rows.items():
        base = rows[b, BASE]
        fixed = rows[b, (8, d, 0)]
        for prefix, ref in (("base", base), ("fixed", fixed)):
            check_pairs(r, ref, prefix, 31000600 + 1000 * b, "return")
        steps, goals = -r["return"], r["goals"]
        reviews, decisions = r["reviews"], r["decisions"]
        require(
            0 <= goals <= 64 and (64 - goals) * 200 + goals <= steps <= 12800, "steps"
        )
        require(0 <= r["switches"] <= reviews <= event * steps, "interrupt")
        require(0 <= d * (decisions - reviews) - steps <= goals * (d - 1), "schedule")
        require(decisions <= steps and r["predictions"] == 3 * h * decisions, "cost")
        require(0 <= r["rescued"] <= 64 - base["goals"], "rescues")
        require(0 <= r["lost"] <= base["goals"], "new timeouts")
        require(goals - base["goals"] == r["rescued"] - r["lost"], "goal changes")

    for cell in CELLS:
        group = [rows[b, cell] for b in BLOCKS]
        means = ("return", "decisions", "predictions")
        counts = ("goals", "reviews", "switches", "rescued", "lost")
        print(
            cell,
            {k: fmean(r[k] for r in group) / 64 for k in means},
            {k: sum(r[k] for r in group) for k in counts},
        )
    short, midway = (2, 2, 0), (8, 2, 0)
    for cell, ref in [(midway, BASE), (short, midway), (short, BASE), (TURN, BASE)]:
        gains = [
            (rows[b, cell]["return"] - rows[b, ref]["return"]) / 64 for b in BLOCKS
        ]
        prefix = "base_" if ref == BASE else "fixed_"
        counts = {
            k: sum(rows[b, cell][prefix + k] for b in BLOCKS)
            for k in ("wins", "losses")
        }
        print(
            cell,
            "vs",
            ref,
            gains,
            "mean",
            fmean(gains),
            "SE",
            stdev(gains) / sqrt(len(BLOCKS)),
            counts,
        )


def check_probes(replay):
    seeds = [31003334, 31003345, 31005357]
    for r, seed in zip(read("timeouts", replay), seeds, strict=True):
        require(r["seed"] == seed, "diagnostic starts")
        require(r["probes"] == 199 - 199 // 8 and r["rescues"] == 1, "single reviews")
        require(1 <= r["switches"] <= r["probes"], "switch count")
        require(
            (r["best_t"], r["first_switch"], r["first_turn"]) == (31, 32, 35), "timing"
        )
        require(r["turn_reviews"] == 3 and r["turn_switches"] == 1, "turn rule")
        require(
            r["h8_d8"] == r["h8_d4"] == r["h8_d2"] == r["turn_return"] == -200,
            "timeouts",
        )
        require(-200 < r["best_return"] < r["h8_d1"] < r["h2_d2"] == -101, "recoveries")


if __name__ == "__main__":
    if len(sys.argv) not in (1, 3):
        raise SystemExit("usage: verify_replan.py [replan.csv timeouts.csv]")
    check_panel(sys.argv[1] if len(sys.argv) > 1 else None)
    check_probes(sys.argv[2] if len(sys.argv) > 1 else None)
