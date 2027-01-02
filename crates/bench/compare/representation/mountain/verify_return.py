"""Recompute duration selection, paired contrasts, and work from real rollouts."""

import csv
import sys
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

from verify import require

ARCHIVE = Path(__file__).with_name("returns.csv")
METHODS = (
    "mean",
    "single",
    "no_action",
    "lag_impulse",
    "full",
    "still",
    "right",
    "sign",
)
DURATIONS = (1, 2, 4, 8)
BLOCKS = range(8)
REFERENCES = {"lag": "lag_impulse", "sign": "sign"}


def read():
    rows = {}
    with ARCHIVE.open(newline="") as stream:
        for fields in csv.DictReader(stream):
            name = fields.pop("method")
            r = {k: int(v) for k, v in fields.items()}
            d = r["duration"]
            key = name, r["block"], d
            require(key not in rows, key)
            rows[key] = r
            for stage, n in (("validation", 16), ("test", 64)):
                steps = r[stage + "_steps"]
                goals = r[stage + "_goals"]
                billed = d * r[stage + "_decisions"]
                calls = r[stage + "_predictions"]
                require(0 <= goals <= n <= steps <= n * 200, key)
                require(steps >= (n - goals) * 200 + goals, key)
                require(steps == -r[stage + "_return"], key)
                require(0 <= billed - steps <= (d - 1) * goals, key)
                require(calls == (0 if name == "sign" else 3 * billed), key)
                require(billed <= n * 200, key)
    require(rows.keys() == set(product(METHODS, BLOCKS, DURATIONS)), "incomplete panel")
    return rows


def check_pairs(r, base, prefix, first, metric):
    wins, losses = r[prefix + "_wins"], r[prefix + "_losses"]
    seed, worst = r[prefix + "_worst_seed"], r[prefix + "_worst_delta"]
    total = r[metric] - base[metric]
    require(0 <= seed - first < 64, "test seed")
    require(min(wins, losses) >= 0 and wins + losses <= 64, "paired counts")
    require((worst < 0) == (losses > 0) and (worst > 0) == (wins == 64), "worst")
    require(
        max(64 * worst, wins + worst * losses) <= total <= 199 * wins - losses,
        "gain",
    )
    if r is base:
        require(wins == losses == worst == 0, "self comparison")


def check(rows):
    selected = {}
    for name, block in product(METHODS, BLOCKS):
        group = [rows[name, block, d] for d in DURATIONS]
        winner = max(group, key=lambda r: r["validation_return"])
        selected[name, block] = winner
        require(all(r["selected"] == (r is winner) for r in group), "validation choice")
    for (_, b, _), r in rows.items():
        for prefix, name in REFERENCES.items():
            base = selected[name, b]
            check_pairs(r, base, prefix, 31000300 + 1000 * b, "test_return")

    chosen = [selected["full", b] for b in BLOCKS]
    for prefix, name in REFERENCES.items():
        gains = [
            (r["test_return"] - selected[name, b]["test_return"]) / 64
            for b, r in enumerate(chosen)
        ]
        wins = sum(r[prefix + "_wins"] for r in chosen)
        losses = sum(r[prefix + "_losses"] for r in chosen)
        worst = min(
            (r[prefix + "_worst_delta"], r[prefix + "_worst_seed"]) for r in chosen
        )
        print(
            name,
            "block gains",
            gains,
            "mean",
            fmean(gains),
            "SE",
            stdev(gains) / sqrt(8),
            "wins",
            wins,
            "losses",
            losses,
            "worst",
            worst,
        )

    for d in DURATIONS:
        group = [rows["full", b, d] for b in BLOCKS]
        totals = [
            sum(r["test_" + field] for r in group)
            for field in ("goals", "return", "decisions", "predictions")
        ]
        print(
            "full", d, "selected", sum(r["selected"] for r in group), "totals", totals
        )
    for name in METHODS:
        group = [selected[name, b] for b in BLOCKS]
        print(
            name,
            "goals",
            sum(r["test_goals"] for r in group),
            "return",
            fmean(r["test_return"] for r in group) / 64,
        )


if __name__ == "__main__":
    check(read())
    if len(sys.argv) == 2:
        require(
            Path(sys.argv[1]).read_bytes() == ARCHIVE.read_bytes(), "replay differs"
        )
