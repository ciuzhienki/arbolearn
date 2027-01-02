"""Recompute the 42 endpoints from positional columns using exact binary rationals."""
# usage: python3 -BS replay.py PANELS COMPARISONS

import argparse
import csv
import gzip
import hashlib
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

EXPECTED = {
    ("dev", "fit"): "142c21eb0b15b38be56441b7a135b3042737c770c88b9ac9dd837dd3b3a92a92",
    ("dev", "risk"): "b65c12c7dd15067b0bef8eee3bcc2a688fb031e50df91527f5d1f3237a13dfe3",
    (
        "validation",
        "fit",
    ): "1c9ba01f10a267f5f31e973dd7188c2af17af18379113dcf9136ab319a432643",
    (
        "validation",
        "risk",
    ): "3da23426d871f3c3d4401aae5a130792146a8d591b7fc0a98b2cdff58acab4cd",
    ("a", "fit"): "4ede6816ad1dfb0b46b700dcdfd53a45d58c8f1b837c2efa4c7ae266449e922f",
    ("a", "risk"): "25dd6c55d94462064516b55ce5de0f5559400328742ca69d1539a023414078c7",
    ("b", "fit"): "a81c24d7612af9a448e691e5c477d36712b26365c5126c3fed0469e32ebbc0e9",
    ("b", "risk"): "804125671e440995f4672eacfff0028b3c0800431f1618972a53a464d0a38d0d",
}


def check(test, message):
    if not test:
        raise ValueError(message)


def read(folder, kind):
    digest = hashlib.sha256()
    with gzip.open(folder / (kind + ".tsv.gz"), "rb") as stream:
        header = next(stream).split()
        size = len(header)
        if kind == "fit":
            check(header[17] == b"ns", "time column")
        for raw in stream:
            row = raw.rstrip(b"\n").split(b"\t")
            check(len(row) == size, "field count")
            if kind == "fit":
                del row[17]
            digest.update(b"\t".join(row) + b"\n")
            if folder.name in ("a", "b"):
                if kind == "fit" and row[5] == b"512":
                    yield row, Fraction(float(row[11]))
                if kind == "risk" and row[4] == b"0.9":
                    yield row, Fraction(float(row[7]))
    check(digest.hexdigest() == EXPECTED[folder.name, kind], f"{folder.name} {kind}")


def calculate(data, task, kind, reference):
    rows = list(data[task, kind].values())
    check(len(rows) == 48, "need 48 independent worlds")
    baseline = [r[reference] for r in rows]
    proposed = [r["pairs"] for r in rows]
    diff = [a - b for a, b in zip(proposed, baseline, strict=True)]
    floor = Fraction(1, 10**8)
    margins = sorted(
        -d - (b / 2 if kind == "risk" else max(floor, b / 20))
        for d, b in zip(diff, baseline, strict=True)
    )
    return {
        "baseline": mean(baseline),
        "proposed": mean(proposed),
        "lower": margins[12],
        "median": median(margins),
        "upper": margins[35],
        "severe": sum(
            d > max(floor, b / 10) for d, b in zip(diff, baseline, strict=True)
        ),
        "worst_increase": max(diff),
        "pass": int(margins[12] > 0),
    }


def verify(root, table):
    with (root / "validation/selected.tsv").open() as stream:
        controls = {
            row["task"]: row["method"]
            for row in csv.DictReader(stream, delimiter="\t")
            if int(row["control"])
        }
    check(len(controls) == 7, "task count")
    comparisons = {}
    for panel in ("dev", "validation", "a", "b"):
        data = defaultdict(lambda: defaultdict(dict))
        for kind in ("fit", "risk"):
            for row, value in read(root / panel, kind):
                world, task, method = [cell.decode("ascii") for cell in row[1:4]]
                record = data[task, kind][world]
                check(method not in record, "duplicate response")
                record[method] = value
        if not data:
            continue
        for task, control in controls.items():
            for key in ("risk", "train", "selected"):
                reference = control if key == "selected" else "budget"
                kind = "risk" if key == "risk" else "fit"
                comparisons[panel, task, key, reference] = calculate(
                    data, task, kind, reference
                )
    check(len(comparisons) == 42, "comparisons")
    with table.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            index = tuple(row[k] for k in ("panel", "task", "endpoint", "control"))
            for k, expected in comparisons.pop(index).items():
                check(
                    math.isclose(float(row[k]), float(expected), rel_tol=5e-13),
                    f"{index} {k}",
                )
    check(not comparisons, "missing comparisons")
    print("Verified eight non-clock digests and all 42 comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", type=Path)
    parser.add_argument("comparisons", type=Path)
    args = parser.parse_args()
    verify(args.panels, args.comparisons)
