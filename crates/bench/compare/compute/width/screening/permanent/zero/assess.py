"""Verify the public replay, compare paired clocks and report the numerical shortcut gate."""

import argparse
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "default/blind/revision"))
from review import LIMIT, WIN, check_lines, expected, extremes, render


def assess(arm, x86):
    if arm.samefile(x86):
        raise ValueError("expected separate CPUs")
    records = list(expected())
    passed = True
    for path in (arm, x86):
        raw = path.read_text(encoding="ascii").splitlines()
        for name, rows in check_lines(raw, records, path.name, False).items():
            for i, contrast in enumerate(("B/AE", "B/D", "B/C", "E/A")):
                samples = [row[0][i] for row in rows]
                ordered = sorted(samples)
                lo, hi = ordered[9], ordered[30]
                if contrast == "B/D":
                    passed &= hi <= LIMIT and (name != "edge" or hi < WIN)
                blocks = [median(samples[j : j + 10]) for j in range(0, 40, 10)]
                print(
                    path.name,
                    name,
                    contrast,
                    render([median(samples), lo, hi]),
                    render(blocks),
                    *extremes(samples),
                    *extremes([x[i] for row in rows for x in row[1]]),
                    *extremes([x[i] for row in rows for x in row[2]]),
                )
    print("shortcut gate", passed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", type=Path)
    cli.add_argument("x86", type=Path)
    args = cli.parse_args()
    assess(args.arm, args.x86)
