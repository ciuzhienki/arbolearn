"""Post hoc return distributions on the archived histories. No new selection."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from decimal import localcontext
from math import fsum
from pathlib import Path
from statistics import fmean

import review_fitted as f

METHODS = ("FQI", "Triangle", "Best", "Quadratic")
PERCENT = (1, 5, 10, 25, 50, 75, 90, 95, 99)


def lower(values, order):
    """Average values on the bottom tenth of order with proportional boundary ties."""
    n = len(order)
    boundary = sorted(order)[(n - 1) // 10]
    below = [x for x, y in zip(values, order, strict=True) if y < boundary]
    at = [x for x, y in zip(values, order, strict=True) if y == boundary]
    return (10 * fsum(below) + (n - 10 * len(below)) * fmean(at)) / n


def quantile(sorted_values, p):
    i, remainder = divmod(p * (len(sorted_values) - 1), 100)
    if not remainder:
        return sorted_values[i]
    lo, hi = sorted_values[i : i + 2]
    return lo + (hi - lo) * remainder / 100


def changes(records):
    return [f.delta(row["FQI"], row["Triangle"]) for row in records]


def tally(deltas):
    return (
        len(deltas),
        sum(v > 0 for v in deltas),
        deltas.count(0.0),
        sum(v < 0 for v in deltas),
        sum(v >= f.LIMIT for v in deltas),
        sum(v <= -f.LIMIT for v in deltas),
    )


def calculate(records):
    f.verify_manifest(f.OLD / "records.sha256", records)
    cells = defaultdict(list)
    choices = f.ranks()
    with gzip.open(records / "screen.jsonl.gz", "rb") as lines, localcontext() as ctx:
        ctx.prec = 44
        for (task, i, job), line in zip(f.jobs(), lines, strict=True):
            saved, raw = json.loads(line)
            f.require(job == saved, "job order")
            extra = (1, 7)[job["seeds"][2] % 2]
            for key, policies in f.compare(task, job, raw, choices, None):
                row = {name: stats[0] for name, stats in policies.items()}
                cells[key].append((extra, i, row))
    return cells


def describe(cells):
    with (f.HERE / "pairs.tsv").open() as src:
        primary = {
            (r["task"], r["stop"]): r
            for r in csv.DictReader(src, delimiter="\t")
            if r["control"] == "Triangle"
        }
    counts = ("n", "wins", "ties", "declines", "large_gains", "severe")
    tails = [
        (
            "task",
            "stop",
            *counts,
            *(name + "_low10" for name in METHODS),
            "diff_low10",
            "FQI_on_diff_low10",
            "Triangle_on_diff_low10",
            *(f"p{p:02}" for p in PERCENT),
        )
    ]
    layouts = [
        (
            "task",
            "stop",
            "extra_x",
            *counts,
            "mean_diff",
            "diff_low10",
            "worst",
            "severe_both_stops",
        )
    ]
    for (task, stop), data in cells.items():
        rows = [row for _, _, row in data]
        deltas = changes(rows)
        reference = primary[task, stop]
        f.require(
            tally(deltas)
            == tuple(int(reference[k]) for k in (*counts[:4], "reverse", "severe")),
            "original paired counts",
        )
        f.require(
            abs(fmean(deltas) - float(reference["mean"])) <= 1e-10,
            "original paired mean",
        )
        columns = [[row[m] for row in rows] for m in METHODS]
        observed = [lower(v, v) for v in columns]
        matched = [lower(v, deltas) for v in columns[:2]]
        paired = lower(deltas, deltas)
        f.require(abs(matched[0] - matched[1] - paired) <= 1e-10, "matched tail")
        ordered = sorted(deltas)
        quantiles = [quantile(ordered, p) for p in PERCENT]
        tails.append(
            (task, stop, *tally(deltas), *observed, paired, *matched, *quantiles)
        )
        for j in (1, 7):
            part = changes([row for x, _, row in data if x == j])
            f.require(len(part) == f.N // 2, "unbalanced layout")
            early, late = [
                {
                    i
                    for x, i, row in cells[task, s]
                    if x == j and f.delta(row["FQI"], row["Triangle"]) <= -f.LIMIT
                }
                for s in f.STOPS
            ]
            layouts.append(
                (
                    task,
                    stop,
                    j / 8,
                    *tally(part),
                    fmean(part),
                    lower(part, part),
                    min(part),
                    len(early & late),
                )
            )
    return {"tails": f.d.text(tails), "layouts": f.d.text(layouts)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    for name, text in describe(calculate(args.records)).items():
        path = (args.write or f.HERE) / (name + ".tsv")
        if args.write:
            with path.open("x") as out:
                out.write(text)
        else:
            f.require(path.read_text() == text, "changed " + name)
