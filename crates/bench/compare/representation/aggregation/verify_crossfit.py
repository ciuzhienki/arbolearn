"""Recheck support, policy decisions, and transition losses by episode split."""

import csv
import sys
from collections import Counter
from itertools import product
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean, stdev

from verify import BLOCKS, TASKS, VIEWS, require

ARCHIVE = Path(__file__).with_name("crossfit.csv")
DIRECTIONS = range(2)
FLOATS = (
    "source_gain",
    "other_gain",
    "direct",
    "search",
    "worst_delta",
    "train_brier",
    "train_gain",
    "test_brier",
    "test_gain",
    "drift",
)
EPS = 1e-9


def read():
    rows = {}
    with ARCHIVE.open(newline="") as stream:
        for fields in csv.DictReader(stream):
            key = (
                fields.pop("task"),
                fields.pop("view"),
                int(fields.pop("block")),
                int(fields.pop("source")),
            )
            require(key not in rows, key)
            rows[key] = {
                k: float(v) if k in FLOATS else int(v) for k, v in fields.items() if v
            }
    require(
        rows.keys() == set(product(TASKS, VIEWS, BLOCKS, DIRECTIONS)), "missing splits"
    )
    for (task, view, b, d), r in rows.items():
        other = rows[task, view, b, 1 - d]
        require(all(map(isfinite, r.values())), "finite scores")
        require(
            0 < r["episodes"] <= r["rows"] and r["rows"] + other["rows"] == 4096,
            "episodes",
        )
        for key in ("rows", "episodes"):
            require(r[key] == rows[task, "Position", b, d][key], "split differs")
        require(
            0 <= r["empty"] < 32 and other["empty"] <= r["missing"] <= 64, "coverage"
        )
        require(("source_gain" in r) == (not r["empty"]), "source estimate")
        require(
            ("other_gain" in r) == (not r["empty"] and not r["missing"]),
            "validation estimate",
        )
        require(32 <= r["direct_calls"] <= 32 * TASKS[task], "direct")
        if r["empty"]:
            require(
                r["search_calls"] == r["wins"] == r["losses"] == 0
                and r["search"] == r["direct"],
                "fallback",
            )
        else:
            require(r["direct_calls"] <= r["search_calls"] <= 8192, "search")
        proposed = r.get("source_gain", 0) > 0
        require(r["accepted"] == (proposed and r.get("other_gain", 0) > 0), "decision")
        wins, losses, worst = r["wins"], r["losses"], r["worst_delta"]
        require(
            min(wins, losses) >= 0
            and wins + losses <= 32
            and 0 <= r["worst_index"] < 32,
            "pairs",
        )
        require(
            (worst < 0) == (losses > 0) and (worst > 0) == (wins == 32), "paired sign"
        )
        raw = r["search"] - r["direct"]
        require(worst <= raw + EPS, "paired mean")
        single, guarded = raw * proposed, raw * r["accepted"]
        r.update(raw=raw, single=single, guarded=guarded, extra=guarded - single)
        n = r["supported"]
        require(
            0 <= r["fallback"] <= n <= other["rows"] and n > 0, "diagnostic support"
        )
        require(
            -EPS <= r["train_gain"] <= r["train_brier"] + EPS <= 1 + EPS,
            "training score",
        )
        require(
            -EPS <= r["drift"] <= r["test_brier"] + EPS <= 2 + EPS,
            "distribution distance",
        )
        require(-EPS <= r["test_brier"] - r["test_gain"] <= 2 + EPS, "motion score")
        # Test loss minus squared distribution distance gives the fold's own loss.
        rest = other["rows"] * other["train_brier"] - n * (r["test_brier"] - r["drift"])
        require(-EPS <= rest <= other["rows"] - n + EPS, "omitted rows")
    return rows


def paired(group, field):
    return [fmean(r[field] for r in pair) for pair in group]


def reason(row):
    if row["empty"]:
        return "no proposal"
    if row["missing"]:
        return "no validation"
    if row["source_gain"] <= 0:
        return "source veto"
    return "accepted" if row["accepted"] else "validation veto"


def report(rows):
    for field in ("direct_calls", "search_calls"):
        print(field, sum(r[field] for r in rows.values()))
    for t, v in product(TASKS, VIEWS):
        group = [[rows[t, v, b, d] for d in DIRECTIONS] for b in BLOCKS]
        all_rows = [r for pair in group for r in pair]
        print(t, v, Counter(map(reason, all_rows)))
        print(
            "unsupported",
            4096 * len(BLOCKS) - sum(r["supported"] for r in all_rows),
            "fallback",
            sum(r["fallback"] for r in all_rows),
        )
        for field in (
            "direct",
            "raw",
            "single",
            "guarded",
            "extra",
            "train_gain",
            "test_gain",
            "drift",
        ):
            vals = paired(group, field)
            print(field, "mean", fmean(vals), "SE", stdev(vals) / sqrt(len(vals)))
        for d in DIRECTIONS:
            vals = [pair[d]["guarded"] for pair in group]
            print(
                "source",
                d,
                "accepted",
                sum(pair[d]["accepted"] for pair in group),
                "harmful",
                sum(x < 0 for x in vals),
                "guarded mean",
                fmean(vals),
            )


if __name__ == "__main__":
    report(read())
    if len(sys.argv) == 2:
        require(
            Path(sys.argv[1]).read_bytes() == ARCHIVE.read_bytes(), "replay differs"
        )
