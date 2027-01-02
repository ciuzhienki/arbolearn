"""Recompute unvisited-action timings from individual calls with Python 3.10+."""

import csv
import gzip
import hashlib
import io
import itertools
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ORDERS = ["".join(order) for order in itertools.permutations("ACB")]
GROUPS = 2
BLOCKS = len(ORDERS)
REPEAT = 21


def schedule(cases):
    # The second set of fresh processes starts with the second case.
    for group in range(GROUPS):
        for i, case in enumerate(cases[group:] + cases[:group]):
            for block in range(BLOCKS):
                order = ORDERS[(i + block) % BLOCKS]
                for name in order:
                    yield case, group, block, order, name


def quantiles(raw, cases):
    cells = {}
    for line, expected in zip(raw.splitlines(), schedule(cases), strict=True):
        case, group, block, order, name = expected
        record = json.loads(line)
        key = (
            record["case"],
            record["group"],
            record["block"],
            record["order"],
            record["name"],
        )
        if key != (case["case"], group, block, order, name):
            raise ValueError(f"wrong run order at {key}")
        if record["digest"] != case["columns_sha256"]:
            raise ValueError(f"wrong six-column digest at {key}")
        values = record["ns"]
        if len(values) != REPEAT or any(type(x) is not int or x <= 0 for x in values):
            raise ValueError(f"invalid nanoseconds at {key}")
        # Nearest ranks 11 and 20 out of 21 calls, including slow calls.
        ordered = sorted(values)
        cells[case["case"], group, block, name] = ordered[10], ordered[19]
    return cells


def report(cells, cases):
    result = io.StringIO()
    writer = csv.writer(result, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "group",
            "metric",
            "blocks",
            "a_ns",
            "b_ns",
            "c_ns",
            "b_over_a",
            "b_over_c",
            "c_over_a",
            "b_slower_than_both",
            "b_faster_than_both",
        ]
    )
    for case in cases:
        for label, groups in (("all", range(GROUPS)), ("0", [0]), ("1", [1])):
            for index, metric in enumerate(("P50", "P95")):
                triples = [
                    tuple(cells[case["case"], g, i, name][index] for name in "ABC")
                    for g in groups
                    for i in range(BLOCKS)
                ]
                times = [median(column) for column in zip(*triples, strict=True)]
                ratios = [
                    median(row[x] / row[y] for row in triples)
                    for x, y in ((1, 0), (1, 2), (2, 0))
                ]
                writer.writerow(
                    [
                        case["case"],
                        label,
                        metric,
                        len(triples),
                        *times,
                        *(f"{value:.6f}" for value in ratios),
                        sum(b > max(a, c) for a, b, c in triples),
                        sum(b < min(a, c) for a, b, c in triples),
                    ]
                )
    return result.getvalue()


def main():
    with (HERE / "manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    cases = manifest["cases"]
    if len(cases) != 11 or len({row["case"] for row in cases}) != len(cases):
        raise ValueError("expected 11 distinct cases")
    raw = gzip.decompress((HERE / "paired.jsonl.gz").read_bytes())
    patch = (HERE / "unseen-leader.patch").read_bytes()
    for name, data in (("paired.jsonl", raw), ("unseen-leader.patch", patch)):
        if hashlib.sha256(data).hexdigest() != manifest["archive_sha256"][name]:
            raise ValueError(f"SHA-256 mismatch for {name}")
    cells = quantiles(raw, cases)
    regenerated = report(cells, cases)
    if sys.argv[1:] == ["--csv"]:
        sys.stdout.write(regenerated)
    elif sys.argv[1:]:
        raise SystemExit("usage: replay.py [--csv]")
    elif regenerated != (HERE / "results.csv").read_text(encoding="utf-8"):
        raise ValueError("results.csv differs from the recorded calls")
    else:
        print(
            f"Verified {len(cases)} cases, {len(cells) * REPEAT:,} calls and all paired results."
        )


if __name__ == "__main__":
    main()
