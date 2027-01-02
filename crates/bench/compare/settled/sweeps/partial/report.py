"""Verify complete and partial sweeps, compute unconditional paired contrasts, and encode cases."""

import csv
import sys
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

FIRST = (28_501_000, 28_502_000)
TASKS = ("cart", "pendulum", "binary")
MODES = ("Sequential", "Shared")
EXTRA = (0, 1, 4, 7, 8)
ABSOLUTE = ("C", "P", "M", "V", "G", "M0", "V0", "MM", "VM")
CONTRASTS = {
    "visit": ("V", "C"),
    "restriction": ("V", "M"),
    "score": ("M", "C"),
    "frozen": ("P", "C"),
    "within": ("V", "P"),
    "greedy": ("G", "Gbase"),
    "center": ("M0", "C"),
    "center_v": ("V0", "P"),
    "realized_m": ("M", "MM"),
    "realized_v": ("V", "VM"),
    "noise_m": ("MM", "M0"),
    "noise_v": ("VM", "V0"),
}


def read(path, task, first):
    table = {}
    with path.open() as f:
        for record in csv.DictReader(f, strict=True):
            assert record.pop("task") == task
            mode = record.pop("mode")
            k, r, seed = (int(record.pop(key)) for key in ("k", "r", "seed"))
            key = mode, k, r, seed
            assert key not in table and first <= seed < first + 64
            row = {
                key: (float(v) if key in (*ABSOLUTE, "MS", "VS") else int(v))
                for key, v in record.items()
            }
            assert all(map(isfinite, row.values()))
            assert all(0 <= row[key] < 8 for key in ("c", "p", "m", "v", "m0", "v0"))
            prefix = r or 8
            assert row["v"] < prefix and row["v0"] < prefix and row["p"] < prefix
            assert (row["v"] != row["m"]) == (row["m"] >= prefix)
            assert (row["c"] != row["p"]) == (row["c"] >= prefix)
            assert 0 <= row["MF"] <= 32 and 0 <= row["VF"] <= 32
            assert row["MS"] >= 0 and row["VS"] >= 0 and 1 <= row["ties"] <= 8
            assert row["steps"] >= 8 * k + r
            if task == "pendulum":
                assert row["steps"] == 200 * (8 * k + r)
            if task == "binary":
                assert row["steps"] == 8 * k + r
                assert all(
                    row[x] in (5.0, 6.0) for x in ("C", "P", "M", "V", "M0", "V0")
                )
            for x, y, flag in (
                ("C", "M", "change_m"),
                ("C", "V", "change_v"),
                ("M", "V", "change_vm"),
            ):
                assert row[flag] in (0, 1)
                if not row[flag]:
                    assert row[x] == row[y]
                else:
                    assert row[x.lower()] != row[y.lower()]
            if r in (0, 8):
                assert all(
                    row[x] == row[y]
                    for x, y in (
                        ("c", "p"),
                        ("m", "v"),
                        ("m0", "v0"),
                        ("M", "V"),
                        ("MM", "VM"),
                        ("MS", "VS"),
                        ("MF", "VF"),
                    )
                )
            if r == 1:
                assert row["v"] == row["p"] == row["v0"] == 0
                assert (
                    row["P"] == row["V"] == row["V0"] == row["VM"]
                    and row["VS"] == row["VF"] == 0
                )
            if r == 0:
                assert row["p"] == row["v"] == row["v0"] and row["MF"] == row["MS"] == 0
            table[key] = row
    assert len(table) == 1280
    for (mode, k, r, seed), row in table.items():
        anchor = table[mode, k, 0, seed]
        for key in ("c", "C"):
            assert row[key] == anchor[key]
        row["Gbase"] = anchor["G"]
        if r == 1:
            assert row["V"] == table["Sequential", 4, 1, seed]["V"]
        if r > 0:
            assert (
                row["steps"] > table[mode, k, EXTRA[EXTRA.index(r) - 1], seed]["steps"]
            )
    return table


def mask(values):
    return f"{sum(1 << i for i, x in enumerate(values) if x):016x}"


def summarize(rows, start):
    averages = {
        key: mean(r[key] for r in rows) for key in (*ABSOLUTE, "Gbase", "steps")
    }
    for key in (*ABSOLUTE, "Gbase"):
        averages[key + "_se"] = stdev(r[key] for r in rows) / sqrt(len(rows))
    averages["excluded"] = sum(r["m"] != r["v"] for r in rows)
    for key in ("change_v", "change_m", "change_vm"):
        averages[key] = sum(r[key] for r in rows)
    for score in ("M", "V"):
        averages[score + "_sd"] = sqrt(mean(r[score + "S"] ** 2 for r in rows))
        averages[score + "_flip"] = mean(r[score + "F"] for r in rows) / 32
    cases = {}
    for name, (x, y) in CONTRASTS.items():
        delta = [r[x] - r[y] for r in rows]
        averages[name] = mean(delta)
        averages[name + "_se"] = stdev(delta) / sqrt(len(rows))
        if name in ("visit", "restriction", "score", "greedy"):
            cases[name + "_loss"] = mask(d < 0 for d in delta)
            cases[name + "_gain"] = mask(d > 0 for d in delta)
            averages[name + "_loss"] = sum(d < 0 for d in delta)
            averages[name + "_tie"] = sum(d == 0 for d in delta)
            averages[name + "_gain"] = sum(d > 0 for d in delta)
            cases[name + "_worst"] = min(delta)
            cases[name + "_seed"] = start + delta.index(min(delta))
    assert isclose(
        averages["visit"], averages["restriction"] + averages["score"], abs_tol=1e-10
    )
    assert isclose(
        averages["visit"], averages["frozen"] + averages["within"], abs_tol=1e-10
    )
    for method, target, center in (
        ("m", "score", "center"),
        ("v", "within", "center_v"),
    ):
        assert isclose(
            averages[target],
            averages[center]
            + averages["noise_" + method]
            + averages["realized_" + method],
            abs_tol=1e-10,
        )
    return averages, cases


def write(path, records):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        out.writeheader()
        for r in records:
            out.writerow(
                {k: f"{v:.8f}" if isinstance(v, float) else v for k, v in r.items()}
            )


def main(source, dest):
    summaries = []
    cases = []
    for first in FIRST:
        for task in TASKS:
            table = read(source / f"{task}-{first}.csv", task, first)
            for mode in MODES:
                for k in (4, 16):
                    for r in EXTRA:
                        rows = [
                            table[mode, k, r, seed] for seed in range(first, first + 64)
                        ]
                        info = {
                            "first": first,
                            "task": task,
                            "mode": mode,
                            "k": k,
                            "extra": r,
                        }
                        avg, bad = summarize(rows, first)
                        summaries.append(info | avg)
                        cases.append(info | bad)
    dest.mkdir(exist_ok=True)
    write(dest / "summary.csv", summaries)
    write(dest / "cases.csv", cases)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
