# usage: repeat.py --fresh FILE
"""Check new timings against the registered study's non-clock summaries."""

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import review

CLOCKS = {
    "costs.tsv": {"mean_us", "median_us", "shared_fit_us"},
    "paired.tsv": {"delta_us", "lo_us", "hi_us", "faster"},
    "tests.tsv": set(),
}


def stable(name, table):
    """Project by label, keeping even fixed work counts interleaved with clocks."""
    rows = csv.reader(table.splitlines(), delimiter="\t")
    header = next(rows)
    clocks = CLOCKS[name]
    review.require(
        len(header) == len(set(header)) and clocks <= set(header), "invalid header"
    )
    return [
        header,
        *[
            [value for key, value in zip(header, row, strict=True) if key not in clocks]
            for row in rows
        ],
    ]


def check(results):
    review.require(results.keys() == CLOCKS.keys(), "missing or unexpected table")
    for name, text in results.items():
        expected = (review.HERE / name).read_text()
        review.require(
            stable(name, text) == stable(name, expected), f"changed results in {name}"
        )


def passed(text):
    """Read the joint rule from matching test summaries without changing their statistics."""
    rows = {r["panel"]: r for r in csv.DictReader(text.splitlines(), delimiter="\t")}
    return all(rows[p]["direction"] == "1" for p in (*review.PANELS, "both")) and all(
        float(rows["both"][k]) < 0.05 for k in ("adj_p", "upper", "adj_drop_p")
    )


def diagnostics(path):
    """Count cross-CPU rounding differences and large gains against the same anchor."""
    weights = review.parse((review.PRIOR / "coefficients.tsv").read_text())[
        "contracts", 32
    ]
    counts = Counter()
    with gzip.open(path, "rt") as stream:
        lines = csv.reader(stream, delimiter="\t")
        for header in lines:
            truth = [row[2] for row in review.roots("contracts", int(header[3]))]
            for values in truth:
                _, _, q, r, scores = next(lines)
                root = SimpleNamespace(
                    n=len(values),
                    q=list(map(float, q.split(","))),
                    r=list(map(float, r.split(","))),
                )
                x = (1.0, *review.features(root))
                for i, recorded in enumerate(map(int, scores.split(","))):
                    raw = review.sequential(
                        a * b
                        for a, b in zip(x, weights[i * 7 : i * 7 + 7], strict=True)
                    )
                    counts["gains"] += 1
                    counts["rounding"] += recorded != review.quantize(raw)
            choices = {}
            for _ in truth:
                _, method, _, *items = next(lines)
                choices[method] = [
                    row[int(item.split(",")[0])]
                    for row, item in zip(truth, items, strict=True)
                ]
            for name in ("floor", "original"):
                counts[name] += any(
                    score - anchor > 0.5
                    for score, anchor in zip(
                        choices[name], choices["anchor"], strict=True
                    )
                )
    return counts


def main(path):
    seeds = json.loads((review.HERE / "seeds.json").read_text())
    review.require(
        review.registration(seeds)
        == json.loads((review.HERE / "registration.json").read_text()),
        "changed registration",
    )
    results = review.analyze(path, review.jobs(seeds))
    check(results)
    print(
        "Verified all non-clock summaries. Registered joint rule passed",
        passed(results["tests.tsv"]),
    )
    counts = diagnostics(path)
    print(
        f"Rounding differences within tolerance {counts['rounding']} of {counts['gains']}"
    )
    print(
        f"Pools with a gain above 0.5 against the anchor, protected {counts['floor']}, original {counts['original']}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", type=Path, required=True)
    main(parser.parse_args().fresh)
