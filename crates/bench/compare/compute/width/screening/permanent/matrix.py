"""Render the registered tables from the independent audit output."""
# usage: python3 -BS matrix.py AUDIT_DIRECTORY

import argparse
import csv
from pathlib import Path
from statistics import median

from audit import BLIND, CASES, HOSTS, require

INTRO = """# Time and Work per Complete Solve

The [decision](README.md) compares the automatic path B with its own dense loop A and E, the previous production solver D, and explicit one-step screening C. The first three ratios below favor B when below one. Full uses twice B divided by the sum of A and E. Brackets give simultaneous intervals within each registered family. E/A checks order and noise. Times for B, D, and C are medians of per-group costs in microseconds. Dividing these costs will generally give a different result from taking the median of paired ratios. Slow counts groups with B/D at least 1.10. The last column is the worst such ratio over all groups in the cell.

## Logical Work on the Main Panel

Each case has 100 input groups. Both machines reported identical work and all return bits. Scores and outcomes give the median percentage omitted relative to complete scans, with inspection reads charged to outcomes. Inspection counts groups that read every law to build a proof. A rejected proof can give negative savings. The last column counts distinct combinations of size and result fields, so identical stress cases cannot be counted as independent new models.

| Case | Scores Saved | Outcome Reads Saved | Inspected | Distinct Signatures |
|---|---:|---:|---:|---:|"""


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def work(folder, groups):
    lines = iter((folder / "details.txt").read_text().splitlines())
    marker = (
        "Distinct result signatures and min, median, max fractions of scores omitted"
    )
    require(marker in lines, "no model counts")
    for name in sorted(CASES):
        case, count, *_ = next(lines).split()
        require(case == name, "unexpected model order")
        times = [r for r in groups if r["case"] == name and r["host"] == "HW1"]
        require(len(times) == 100, name)
        scores = median(1 - int(r["scores"]) / int(r["dense_scores"]) for r in times)
        outcomes = median(
            1 - (int(r["terms"]) + int(r["reads"])) / int(r["dense_terms"])
            for r in times
        )
        inspected = sum(int(r["inspect"]) > 0 for r in times)
        print(
            f"| {name} | {scores:.2%} | {outcomes:.2%} | {inspected} | {int(count)} |"
        )


def interval(row):
    return "{:.4f} [{:.4f}, {:.4f}]".format(
        *(float(row[key]) for key in ("median", "low", "high"))
    )


def timing(cells, groups, panel, host):
    label = "Independent Challenge" if panel == "blind" else "Panel " + panel.upper()
    print(f"\n## {label} on {host}\n")
    print(
        "| Case | B Time | D Time | C Time | B/Full | B/D | B/C | E/A | Slow | Worst |"
    )
    print("|---|" + "---:|" * 9)
    cases = BLIND if panel == "blind" else CASES
    contrasts = ("B/full", "B/D", "B/C", "E/A")
    for name in sorted(cases):

        def matches(row, name=name):
            return (row["panel"], row["host"], row["case"]) == (panel, host, name)

        values = {r["contrast"]: r for r in cells if matches(r)}
        times = [r for r in groups if matches(r)]
        require(values.keys() == set(contrasts), name)
        require(len(times) == (40 if panel == "blind" else 50), name)
        row = [name]
        for arm in "BDC":
            cost = median(float(t[arm + "_ns"]) / 1000 for t in times)
            row.append(f"{cost:.2f}")
        row.extend(interval(values[k]) for k in contrasts)
        row.append(values["B/D"]["group_count"])
        row.append(format(float(values["B/D"]["group_max"]), ".4f"))
        print("| " + " | ".join(row) + " |")


def render(folder):
    cells = rows(folder / "cells.tsv")
    groups = rows(folder / "groups.tsv")
    require(len(cells) == 448 and len(groups) == 5440, "unexpected audit size")
    print(INTRO)
    work(folder, groups)
    for panel in ("a", "b", "blind"):
        for host in HOSTS:
            timing(cells, groups, panel, host)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    render(cli.parse_args().folder)
