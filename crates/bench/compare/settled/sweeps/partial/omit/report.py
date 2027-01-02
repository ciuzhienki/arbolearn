"""Compare leave-one-round-out votes to the same underlying search at fixed cost."""

import csv
from collections import Counter
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import fmean, mean, stdev
from sys import argv

TASKS = ("binary", "cart", "pendulum")
MODES = ("Sequential", "Shared")
KS = (4, 16)
EXTRA = (0, 1, 4, 7, 8)
PANELS = (28_501_000, 28_502_000, 28_503_000, 28_504_000)
REPORT = ("M", "D", "V", "L", "U", "G", "steps", "change_l", "tied_vote")
PAIRS = ("L-M", "L-D", "L-V", "U-M", "L-G", "M-C", "L-base")


def rows(path):
    table = {}
    with path.open() as f:
        for source in csv.DictReader(f, strict=True):
            assert len(source) == 36 and None not in source
            seed, k, r, m, l, c, n, tied, change = (
                int(source[key])
                for key in (
                    "seed",
                    "k",
                    "r",
                    "m",
                    "l",
                    "c",
                    "plurality",
                    "tied",
                    "change_l",
                )
            )
            key = source["mode"], k, r, seed
            assert key not in table
            assert path.name.startswith(source["task"] + "-")
            a = {
                u: float(source[u])
                for u in ("M", "V", "C", "L", "U", "G", "steps", "change_l")
            }
            assert all(map(isfinite, a.values()))
            ballots = int(source["ballots"], 16)
            total = k + (r > 0)
            assert ballots < 1 << (3 * total)
            votes = [(ballots >> (3 * j)) & 7 for j in range(total)]
            counts = Counter(votes)
            assert counts[l] == max(counts.values()) == n
            assert tied == sum(v == n for v in counts.values())
            assert l == m or counts[m] < n
            if r > 0:
                assert votes[-1] == c
            assert change in (0, 1)
            if not change:
                assert a["L"] == a["M"]
            if source["task"] == "binary":
                assert (a["L"] != a["M"]) == bool(change)
                assert a["L"] in (5, 6) and 5 <= a["U"] <= 6
            assert n < total or a["L"] == a["U"]
            assert a["steps"] >= 8 * k + r
            if r == 0:
                assert a["M"] == a["C"] == a["V"]
            if r == 8:
                assert a["M"] == a["V"]
            a["D"] = a["C"] if r < 8 else a["M"]
            a["tied_vote"] = float(tied > 1)
            table[key] = a
    assert len(table) == 1280
    for (mode, k, r, seed), a in table.items():
        old = table[mode, k, 0, seed]
        assert old["C"] == a["C"]
        a["base"] = old["L"]
    return table


def masks(delta):
    return f"{sum(1 << i for i, d in enumerate(delta) if d < 0):016x}"


def report(group, records):
    assert len(records) == 64
    out = group | {u: fmean(a[u] for a in records) for u in REPORT}
    cases = group.copy()
    for p in PAIRS:
        x, y = p.split("-")
        delta = [a[x] - a[y] for a in records]
        out[p] = mean(delta)
        out[p + "_se"] = stdev(delta) / 8
        out[p + "_loss"] = sum(d < 0 for d in delta)
        out[p + "_gain"] = sum(d > 0 for d in delta)
        if p in ("L-M", "L-D", "L-V", "L-base"):
            cases[p + "_loss"] = masks(delta)
            cases[p + "_gain"] = masks([-d for d in delta])
            if p == "L-M":
                cases["worst"] = min(delta)
                cases["seed"] = group["first"] + delta.index(min(delta))
    return out, cases


def save(path, records):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        w.writeheader()
        for row in records:
            w.writerow(
                {k: f"{v:.8f}" if isinstance(v, float) else v for k, v in row.items()}
            )


def main(source, dest):
    dest.mkdir(exist_ok=True)
    cases, panels = [], []
    for first, task in product(PANELS, TASKS):
        table = rows(source / f"{task}-{first}.csv")
        seeds = range(first, first + 64)
        group = {"first": first, "task": task}
        for mode, k, r in product(MODES, KS, EXTRA):
            records = [table[mode, k, r, i] for i in seeds]
            summary, bad = report(group | {"mode": mode, "k": k, "r": r}, records)
            cases.append(
                bad
                | {
                    col: summary[col]
                    for col in ("M", "L-M", "L-M_se", "L-D", "L-V", "M-C", "L-base")
                }
            )
        for label, modes, extras in [
            ("all", MODES, EXTRA),
            ("Sequential", ("Sequential",), EXTRA),
            ("Shared", ("Shared",), EXTRA),
            ("complete", MODES, (0, 8)),
            ("partial", MODES, (1, 4, 7)),
        ]:
            records = []
            for seed in seeds:
                panel = [
                    table[mode, k, r, seed] for mode, k, r in product(modes, KS, extras)
                ]
                records.append({u: fmean(a[u] for a in panel) for u in panel[0]})
            detail, _ = report(group | {"subset": label}, records)
            panels.append(detail)
    for name, data in [("cases", cases), ("panels", panels)]:
        save(dest / (name + ".csv"), data)


if __name__ == "__main__":
    main(*map(Path, argv[1:]))
