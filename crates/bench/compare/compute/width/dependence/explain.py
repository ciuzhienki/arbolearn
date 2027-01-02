# usage: explain.py --records DIR
"""Attribute severe menu losses against fixed schedules after the registered analysis."""

import argparse
import csv
import gzip
import math
from collections import Counter
from pathlib import Path

import reference as r
import review
from analysis import render

PAIRS = (("count", "w2"), ("count", "w4"), ("gain", "w2"))


def labels(data, drift):
    # Payment and forecast bits use a separate stream. Check their keys and skip generating the bits.
    n = (2, 3, 8)[r.index(data, 3)]
    shared = (0, n // 2, n)[r.index(data, 3)]
    stable = [9 * data.uniform() for _ in range(32)]
    data.next()
    meta = ("R", str(n), str(shared), str(data.next()))
    future = [value if drift.next() % 32 else 9 * drift.uniform() for value in stable]
    return meta, stable, future


def credit(moves, other, labels):
    out = Counter(pools=1)
    gains = []
    for a, b, q in zip(moves, other, labels, strict=True):
        zero, _, x, v = a
        baseline, _, y, _ = b
        r.require(zero == baseline, "different initial choices")
        d = q[x] - q[y]
        gains.append(d)
        if d >= -0.5:
            continue
        if x == zero:
            out["kept" if v else "skipped"] += 1
        elif y == zero:
            out["switched"] += 1
        else:
            out["both"] += 1
    out["severe"] = int(min(gains) < -0.5)
    out["reverse"] = int(max(gains) > 0.5)
    out["mixed"] = int(min(gains) < -0.5 and max(gains) > 0.5)
    out["net_loss"] = int(math.fsum(gains) < 0.0)
    out["net_severe"] = int(math.fsum(gains) < -4.0)
    return out


def account(records):
    review.validate_sources()
    review.check_selection()
    salts = r.check_seeds(r.HERE / "seeds.json")
    names = review.filenames(records, r.COUNTS)
    r.require(
        review.inventory(records, names) == (r.HERE / "records.sha256").read_text(),
        "record fingerprint",
    )
    totals = {
        (*cell, label, *pair): Counter()
        for cell in r.CELLS
        for label in r.LABELS
        for pair in PAIRS
    }
    for panel in r.BLIND:
        with gzip.open(records / (panel + ".tsv.gz"), "rt", encoding="ascii") as stream:
            next(stream)
            for job in r.jobs(salts, panel):
                _, i, seed = job
                r.require(
                    next(stream).split()[:-1] == ["P", *map(str, job)], "job keys"
                )
                rng = r.Stream(seed)
                change = r.Stream(r.first_word(f"drift:{seed}"))
                menus = [labels(rng, change) for _ in range(8)]
                for meta, _, _ in menus:
                    r.require(tuple(next(stream).split()[:4]) == meta, "menu keys")
                for cell, order in r.order(i):
                    arms = {}
                    for name in order:
                        row = next(stream).split()
                        r.require(
                            row[:4] == ["D", *map(str, cell), name], "decision keys"
                        )
                        if name in ("count", "gain", "w2", "w4"):
                            arms[name] = [
                                tuple(map(int, c.split(",")[:4])) for c in row[11:]
                            ]
                    for j, label in enumerate(r.LABELS, 1):
                        q = [m[j] for m in menus]
                        for name, peer in PAIRS:
                            totals[*cell, label, name, peer].update(
                                credit(arms[name], arms[peer], q)
                            )
            r.require(next(stream, None) is None, "extra observations")
    rows = []
    keys = [
        "pools",
        "skipped",
        "kept",
        "switched",
        "both",
        "severe",
        "reverse",
        "mixed",
        "net_loss",
        "net_severe",
    ]
    with (r.HERE / "paired.tsv").open() as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if (row["method"], row["peer"]) not in PAIRS:
                continue
            cell = (
                row["condition"],
                int(row["B"]),
                row["label"],
                row["method"],
                row["peer"],
            )
            t = totals.pop(cell)
            r.require(
                t["pools"] == int(row["pools"])
                and t["severe"] == int(row["severe_pools"])
                and t["reverse"] == int(row["better_pools"])
                and sum(t[k] for k in keys[1:5]) == int(row["severe_losses"]),
                "loss decomposition",
            )
            rows.append([*cell, *(t[k] for k in keys)])
    r.require(not totals, "missing scenario")
    headers = [
        "pools",
        *(k + "_menus" for k in keys[1:5]),
        *(k + "_pools" for k in keys[5:]),
    ]
    return render("condition B label method peer " + " ".join(headers), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    actual = account(parser.parse_args().records)
    r.require(
        (r.HERE / "attribution.tsv").read_bytes() == actual.encode("ascii"),
        "post hoc attribution",
    )
    print(actual, end="")
