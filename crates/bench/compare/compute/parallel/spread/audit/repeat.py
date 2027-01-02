# usage: python3 -BS repeat.py RECORDS TABLE
"""Independently check the sixteen timing contrasts in the second experiment."""

import argparse
import math
import re
import sys
from fractions import Fraction
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recompute as stats

sys.path.pop(0)

HEADER = "case\ttask\tindex\tarm\ttree\tread\twords\tchecksum\tns"
COLUMNS = [
    "panel",
    "task",
    "group",
    "limit",
    "wins",
    "p",
    "holm",
    "low",
    "median",
    "high",
    "upper",
    "duplicate",
    "twin",
    "fixed",
]
SHORT = ("Short", "Solo", "Boundary", "Double", "Visit", "Slots", "Large")
ALL = (*stats.CASES, *SHORT[1:])
ARMS = (64, 63, 0, 1, 4, 32)


def schedules(task, arm):
    if arm == 63:
        arm = 64
    if task == "play":
        return (0 if arm == 1 else arm), None
    return {1: (64, 0), 32: (0, 64)}.get(arm, (arm, arm))


def measure(lines, pending, block):
    rows = [s.rstrip("\n").split("\t") for s in islice(lines, 12)]
    if len(rows) != 12 or any(len(row) != 9 for row in rows):
        raise ValueError(f"incomplete timings in block {block}")
    label, task = rows[0][:2]
    case = label.partition("-")[2]
    if (case, task) not in pending or label != f"{block:02d}-{case}":
        raise ValueError(f"unexpected pair {label} {task}")
    pending.remove((case, task))
    order = [int(row[3]) for row in rows]
    if set(order[:6]) != set(ARMS) or order[6:] != order[:6][::-1]:
        raise ValueError(f"unpaired schedules for {label} {task}")
    count = (32 if task == "play" else 8) if case in SHORT else 1
    words, checksum = rows[0][6:8]
    if int(words) <= 0 or not re.fullmatch("[0-9a-f]{16}", checksum):
        raise ValueError(f"invalid receipt for {label} {task}")
    totals = dict.fromkeys(ARMS, 0)
    shapes = {}
    for i, (arm, row) in enumerate(zip(order, rows, strict=True)):
        if row[:3] != [label, task, str(i)] or row[6:8] != [words, checksum]:
            raise ValueError(f"inconsistent output for {label} {task} {i}")
        for phase, token in enumerate(schedules(task, arm)):
            dims = tuple(map(int, row[4 + phase].split(",")))
            key = phase, token
            if len(dims) != 5 or min(dims) < 0 or shapes.setdefault(key, dims) != dims:
                raise ValueError(f"launch changed for {label} {task} {arm}")
            if task == "play" and phase == 1 and any(dims):
                raise ValueError(f"unexpected read launch for {label}")
        samples = list(map(int, row[8].split(",")))
        if len(samples) != count or min(samples) <= 0 or max(samples) >= 2**128:
            raise ValueError(f"invalid durations for {label} {task} {i}")
        totals[arm] += sum(samples)
    return (block, case, task), totals


def read(lines):
    if next(lines, "").rstrip("\n") != HEADER:
        raise ValueError("wrong observation header")
    data = {}
    for b in range(stats.ROUNDS):
        pending = {(c, t) for c in ALL for t in ("play", "fresh")}
        while pending:
            key, times = measure(lines, pending, b)
            data[key] = times
    if next(lines, None) is not None:
        raise ValueError("unexpected observation after the last block")
    return data


def upper(data, source, cases, left, right):
    return max(
        sorted(stats.products(data, source, [c], left, right))[16] for c in cases
    )


def per_task(panel, task, data):
    # Arm 1 changes only the projection of fresh labels. Its play run duplicates arm 0.
    source, left = ("fresh", 1) if task == "read" else (task, 0)
    stress = [c for c in stats.GUARDS if task != "read" or c != "Short"]
    groups = {"main": stats.PRIMARY, "guard": stress}
    fixed = 1
    if task != "read":
        groups["short"] = SHORT
        fixed = stats.middle(
            stats.products(data, task, stats.CASES, 0, 4), len(stats.CASES)
        )
    for group, cases in groups.items():
        limit = stats.LIMITS["main"] if group == "main" else stats.LIMITS["guard"]
        if task == "read" and group == "main":
            limit = Fraction(1)
        n = len(cases)
        block = stats.products(data, source, cases, left)
        wins, _, low, median, high, _ = stats.summary(block, n, limit)
        bound = upper(data, source, cases, left, 64)
        duplicate = stats.middle(stats.products(data, source, cases, 63), n)
        twin = (
            stats.middle(stats.products(data, task, cases, 1, 0), n)
            if task == "play"
            else 1
        )
        yield [
            panel,
            task,
            group,
            f"{float(limit):.2f}",
            str(wins),
            stats.tail(wins),
            None,
            low,
            median,
            high,
            bound,
            duplicate,
            twin,
            fixed,
        ]


def audit(records: Path, table: str):
    """Verify the whole table and return the two short play duplicate bounds per panel."""
    lines = table.splitlines()
    if len(lines) != 17 or lines[0].split("\t") != COLUMNS:
        raise ValueError("wrong repeat table header or length")
    rows = []
    checks = {}
    for panel in ("c", "d"):
        with (records / panel / "observations.tsv").open(encoding="ascii") as f:
            data = read(f)
        for task in ("play", "fresh", "read"):
            rows.extend(per_task(panel, task, data))
        checks[panel] = (
            upper(data, "play", SHORT, 63, 64),
            upper(data, "play", SHORT, 1, 0),
        )
    adjusted = stats.adjust([row[5] for row in rows])
    for line, row, holm in zip(lines[1:], rows, adjusted, strict=True):
        row[6] = holm
        for name, text, value in zip(COLUMNS, line.split("\t"), row, strict=True):
            ok = (
                text == value
                if isinstance(value, str)
                else math.isclose(float(text), float(value), rel_tol=1e-8)
            )
            if not ok:
                raise ValueError(f"wrong {name} for {' '.join(row[:3])}")
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(usage="python3 -BS repeat.py RECORDS TABLE")
    parser.add_argument("records", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    checks = audit(args.records, args.table.read_text(encoding="ascii"))
    print("Verified all 16 repeat contrasts.")
    for panel, (duplicate, twin) in checks.items():
        print(
            f"{panel} short play upper ratios 63/64={float(duplicate):.10g} 1/0={float(twin):.10g}"
        )
