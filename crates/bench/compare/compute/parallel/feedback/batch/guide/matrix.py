"""Check all warm blocks and report cold, steady and adverse per-call costs."""
# usage: python3 -BS matrix.py FORMAL_DIRECTORY

import argparse
from pathlib import Path
from statistics import median

from report import DESIGN, SIZES, read, require


def samples(file, name):
    audit, warm, _, count = read(file, name)
    first = {}
    for line in file.read_text().splitlines():
        i, key, _, _, _, _, _, b, arm, *costs = line.split()
        if b == "0":
            first[int(i), key, arm] = tuple(map(int, costs))
    cells = {}
    for key, (_, _, calls) in DESIGN.items():
        for i in range(SIZES[name]):
            r = {}
            for arm in ("base", "both"):
                r[arm] = [warm[i, key, arm, k] for k in range(1, count + 1)]
            result = {}
            for j, stage in enumerate(("setup", "plan", "score", "finish", "whole")):
                base = [row[j] for row in r["base"]]
                new = [row[j] for row in r["both"]]
                scale = 1000 if j == 0 else 1000 * calls
                result[stage] = median(new) / scale
                result["base_" + stage] = median(base) / scale
                # The score timer can tie on a coarse clock.
                if j not in (0, 2):
                    result[stage + "_ratio"] = median(
                        a / b for a, b in zip(new, base, strict=True)
                    )
                    result[stage + "_delta"] = (
                        median(a - b for a, b in zip(new, base, strict=True)) / scale
                    )
            for arm in ("base", "both"):
                setup, *_, whole = first[i, key, arm]
                result["first_" + arm] = whole / (1000 * calls)
                result["first_setup_" + arm] = setup / 1000
            cells[key, i] = result
    return audit, cells


def matrix(directory):
    first = True
    for name, n in SIZES.items():
        if name == "development":
            continue
        original = None
        for cpu, file in (("HW4", "local"), ("HW1", "arm/records/blocks")):
            audit, cells = samples(directory / name / file, name)
            if original is not None:
                require(original == audit, "changed outputs")
            original = audit
            for key in DESIGN:
                rows = [cells[key, i] for i in range(n)]
                if first:
                    print("panel cpu case", *rows[0], "p95 max over110 max_delta_us")
                    first = False
                totals = [median(row[field] for row in rows) for field in rows[0]]
                ratios = sorted(row["whole_ratio"] for row in rows)
                print(
                    name,
                    cpu,
                    key,
                    *(round(x, 6) for x in totals),
                    round(ratios[(95 * n - 1) // 100], 6),
                    round(ratios[-1], 6),
                    sum(r > 1.10 for r in ratios),
                    round(max(row["whole_delta"] for row in rows), 6),
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("formal", type=Path)
    matrix(cli.parse_args().formal)
