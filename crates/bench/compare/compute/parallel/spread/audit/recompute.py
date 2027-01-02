# usage: python3 -BS recompute.py RECORDS TABLE
"""Check the twenty timing contrasts directly from the three observation files."""

import argparse
import math
import re
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import groupby, islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slate import ARMS, CALLS, CASES, GUARDS, HEADER, PATHS, PRIMARY, ROUNDS

sys.path.pop(0)

COLUMNS = [
    "panel",
    "task",
    "group",
    "limit",
    "wins",
    "p",
    "holm",
    "min",
    "low",
    "median",
    "high",
    "max",
    "duplicate",
    "guard",
    "fixed",
    "overall",
]
FIXED = (64, 32, 8, 4)
LIMITS = {"main": Fraction(9, 10), "guard": Fraction(27, 25)}


def supports(case, task):
    return case != "Short" or task in ("play", "fresh")


def fields(lines):
    for i, line in enumerate(lines, 2):
        row = line.rstrip("\n").split("\t")
        if len(row) != len(HEADER):
            raise ValueError(f"wrong field count on line {i}")
        yield row


def case_times(label, name, rows):
    n, _, budget, _, _ = CASES[name]
    order = None
    forest = None
    for task in PATHS:
        if not supports(name, task):
            continue
        batch = list(islice(rows, 2 * len(ARMS)))
        arms = [int(row[3]) for row in batch]
        if sorted(arms[:6]) != sorted(ARMS) or arms[6:] != arms[:6][::-1]:
            raise ValueError(f"unpaired arms for {label} {task}")
        if order is not None and order != arms:
            raise ValueError(f"arm order changed for {label}")
        order = arms
        totals = dict.fromkeys(ARMS, 0)
        for i, row in enumerate(batch):
            if row[:3] != [label, task, str(i)] or row[10:] != batch[0][10:]:
                raise ValueError(f"inconsistent observation for {label} {task} {i}")
            arm, ns, calls, count, sm, grid, threads, words = map(int, row[3:11])
            width = 64 if arm in (63, 64) else 32
            expected_calls = 1 if name == "Short" else CALLS[task]
            if (calls, count, threads) != (expected_calls, n, width):
                raise ValueError(f"wrong work for {label} {task}")
            if arm and grid != 1 + (n - 1) // (64 if width == 64 else arm):
                raise ValueError(f"wrong fixed grid for {label} {task}")
            if not (1 <= grid <= n and 0 < ns < 2**128 and words > 0):
                raise ValueError(f"invalid dimensions or time for {label} {task}")
            storage, visits, expanded = map(int, row[12:])
            if not (n <= expanded <= visits <= n * budget and storage >= 0):
                raise ValueError(f"invalid tree counts for {label}")
            if not re.fullmatch("[0-9a-f]{16}", row[11]):
                raise ValueError(f"invalid checksum for {label} {task}")
            current = sm, storage, visits, expanded
            if forest is not None and forest != current:
                raise ValueError(f"work changed for {label}")
            forest = current
            totals[arm] += ns
        yield task, totals
    if next(rows, None) is not None:
        raise ValueError(f"extra observation for {label}")


def read(lines, blocks):
    if next(lines, "").rstrip("\n").split("\t") != HEADER:
        raise ValueError("wrong observation header")
    chunks = groupby(fields(lines), key=lambda f: f[0])
    data = {}
    for block in range(blocks):
        pending = set(CASES)
        for _ in CASES:
            label, rows = next(chunks, ("", None))
            name = label.partition("-")[2]
            if label != f"{block:02d}-{name}" or name not in pending:
                raise ValueError(f"unexpected or missing case in block {block}")
            pending.remove(name)
            for task, totals in case_times(label, name, rows):
                data[block, name, task] = totals
    if next(chunks, None) is not None:
        raise ValueError("extra observation block")
    return data


def choose(data, task):
    # The geometric root and all denominators are common across these arms.
    rows = [v for (_, _, t), v in data.items() if task == t]
    return min(FIXED, key=lambda a: math.prod(v[a] for v in rows))


def products(data, task, cases, left=0, right=64):
    return [
        math.prod(
            Fraction(data[b, c, task][left], data[b, c, task][right]) for c in cases
        )
        for b in range(ROUNDS)
    ]


def root(value, degree):
    # Even the product of valid clock ratios can overflow a float.
    with localcontext() as ctx:
        ctx.prec = 32
        ratio = Decimal(value.numerator) / value.denominator
        return float(ratio ** (Decimal(1) / degree))


def summary(values, degree, limit):
    bound = limit**degree
    wins = sum(v < bound for v in values)
    v = sorted(values)
    low, q7, a, b, q18, high = (root(v[i], degree) for i in (0, 6, 11, 12, 17, 23))
    return wins, low, q7, (a + b) / 2, q18, high


def tail(wins):
    return Fraction(
        sum(math.comb(ROUNDS, j) for j in range(ROUNDS - wins + 1)), 2**ROUNDS
    )


def adjust(probabilities):
    count = len(probabilities)
    running = Fraction(0)
    corrected = [None] * count
    for rank, i in enumerate(sorted(range(count), key=probabilities.__getitem__)):
        running = max(running, probabilities[i] * (count - rank))
        corrected[i] = min(1, running)
    return corrected


def middle(values, degree):
    lo, hi = sorted(values)[11:13]
    return (root(lo, degree) + root(hi, degree)) / 2


def per_task(panel, task, data, fixed):
    stress = [c for c in GUARDS if supports(c, task)]
    cases = [*PRIMARY, *stress]
    worst = max(sorted(products(data, task, [c]))[16] for c in stress)
    overall = middle(products(data, task, cases, right=fixed), len(cases))
    for group, subset in (("main", PRIMARY), ("guard", stress)):
        limit = LIMITS[group]
        values = products(data, task, subset)
        wins, *quantiles = summary(values, len(subset), limit)
        duplicate = middle(products(data, task, subset, left=63), len(subset))
        yield [
            panel,
            task,
            group,
            f"{float(limit):.2f}",
            str(wins),
            tail(wins),
            None,
            *quantiles,
            duplicate,
            worst,
            str(fixed),
            overall,
        ]


def verify(table, expected):
    lines = table.splitlines()
    if len(lines) != 21 or lines[0].split("\t") != COLUMNS:
        raise ValueError("wrong table header or length")
    for entry, row in zip(lines[1:], expected, strict=True):
        for column, raw, value in zip(COLUMNS, entry.split("\t"), row, strict=True):
            ok = (
                raw == value
                if isinstance(value, str)
                else math.isclose(float(raw), float(value), rel_tol=1e-8)
            )
            if not ok:
                raise ValueError(f"wrong {column} for {' '.join(row[:3])}")


def audit(records: Path, table: str):
    """Recompute all contrasts with one validation choice per task and one Holm family."""

    def load(panel, blocks):
        with (records / panel / "observations.tsv").open(encoding="ascii") as f:
            return read(f, blocks)

    validation = load("validation", 3)
    fixed = {t: choose(validation, t) for t in PATHS}
    rows = []
    for panel in ("a", "b"):
        data = load(panel, ROUNDS)
        for task in PATHS:
            rows.extend(per_task(panel, task, data, fixed[task]))
    for row, probability in zip(rows, adjust([r[5] for r in rows]), strict=True):
        row[6] = probability
    verify(table, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(usage="python3 -BS recompute.py RECORDS TABLE")
    parser.add_argument("records", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    audit(args.records, args.table.read_text(encoding="ascii"))
    print("Verified all 20 timing contrasts.")
