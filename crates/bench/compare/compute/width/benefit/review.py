# usage: review.py --records DIR [--summaries DIR | --repeat PANEL FILE]
"""Verify the forecast study, including every recorded action and cost."""

import argparse
import gzip
import hashlib
import json
import math
import sys
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dispatch
import fit
from evidence import Evidence
from measure import render
from plan import BUDGETS, DRAWS, POOL, digest, require
from readings import controls, domain, read
from run import HERE, PANELS, read_seeds


def lock():
    names = [
        "registration.json",
        "fit.sha256",
        "anchors.py",
        "readings.py",
        "fit.py",
        "dispatch.py",
        "evidence.py",
        "review.py",
        "../oracle.py",
        "../audit.py",
        "../measure.py",
        "../inference.py",
    ]
    return {name: digest((HERE / name).read_bytes()) for name in names}


def checksums(records):
    sums = []
    for arch, panels in (("aarch64", PANELS), ("x86_64", PANELS[:2])):
        for panel in panels:
            name = f"{arch}-{panel}.tsv.gz"
            with (records / name).open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            sums.append(f"{checksum}  {name}\n")
    return "".join(sums)


def content(line):
    require(line is not None and line.endswith(b"\n"), "missing or truncated line")
    row = line.split(b"\t")
    span = {b"P": (4, 5), b"R": (1, 1), b"Z": (1, 2), b"L": (2, 7), b"D": (3, 4)}
    begin, end = span[row[0]]
    require(all(int(x) > 0 for x in row[begin:end]), "invalid clock")
    return row[:begin] + row[end:]


def repeat(records, panel, path):
    require(panel in PANELS, "unknown panel")
    seen = 0
    with (
        gzip.open(records / f"aarch64-{panel}.tsv.gz") as reference,
        gzip.open(path) as duplicate,
    ):
        for seen, (a, b) in enumerate(zip_longest(reference, duplicate), 1):
            require(content(a) == content(b), f"{panel} mismatch on row {seen}")
    require(seen > 0, "empty panel")


class Totals:
    def __init__(self):
        self.collection = defaultdict(lambda: [0] * 9)
        self.forecasts = defaultdict(lambda: [0] * 6)

    def add(self, panel, pool):
        lines = self.collection[panel, pool.task]
        lines[0] += 1
        lines[1] += DRAWS[pool.task]
        lines[2] += pool.ties
        lines[6] += pool.fit
        for key, times in pool.elapsed.items():
            lines[3] += POOL
            lines[4] += sum(d.visits for d in pool.arms[key])
            lines[5] += POOL + sum(d.recurrent for d in pool.arms[key])
            lines[7] += sum(times)
        lines[8] += sum(int(t) for values in pool.plans.values() for t in values[:5])

    def assess(self, panel, pool, budget, predictions):
        task = domain(pool.task)
        anchor, _ = controls()[task, budget]
        stage = "validation" if panel == "validation" else "blind"
        for i, predicted in enumerate(predictions):
            observed = fit.responses(pool, budget, i, anchor)
            for level, guess, y in zip(
                fit.LEVELS[1:], predicted[1:], observed, strict=True
            ):
                yhat = guess / dispatch.SCALE
                cell = self.forecasts[stage, pool.task, budget, level]
                for j, value in enumerate(
                    (1, y, yhat, abs(yhat - y), (yhat - y) ** 2, y * y)
                ):
                    cell[j] += value

    def costs(self):
        return render(
            "panel task pools observations prior_ties decisions visits rows fit_s search_s assign_s",
            [
                [*key, *values[:6], *(ns / 1e9 for ns in values[6:])]
                for key, values in sorted(self.collection.items())
            ],
        )

    def calibration(self):
        rows = []
        for key, cell in sorted(self.forecasts.items()):
            n, observed, predicted, absolute, squared, baseline = cell
            rows.append(
                [
                    *key,
                    n,
                    observed / n,
                    predicted / n,
                    absolute / n,
                    math.sqrt(squared / n),
                    math.sqrt(baseline / n),
                ]
            )
        return render(
            "stage task B level roots observed predicted mae rmse zero_rmse", rows
        )


def analyze(records, seeds, coefficients):
    totals = Totals()

    def development():
        for pool in read(records / "aarch64-dev.tsv.gz", seeds, "dev"):
            totals.add("dev", pool)
            yield pool

    require(
        fit.fit(development()) == coefficients, "could not reproduce controller fit"
    )
    models = fit.parse(coefficients)
    outcomes = Evidence()
    for panel in PANELS[1:]:
        for pool in read(records / f"aarch64-{panel}.tsv.gz", seeds, panel):
            totals.add(panel, pool)
            for budget in BUDGETS:
                weights = models[domain(pool.task), budget]
                policies, predictions = dispatch.assignments(pool, budget, weights)
                totals.assess(panel, pool, budget, predictions)
                outcomes.add(panel, pool, budget, policies)
    return {
        "costs.tsv": totals.costs(),
        "calibration.tsv": totals.calibration(),
        "matrix.tsv": outcomes.matrix(),
        "paired.tsv": outcomes.paired(),
    }


def review(records, summaries):
    require(
        json.loads((HERE / "frozen.json").read_text()) == lock(), "changed analysis"
    )
    seeds = read_seeds(HERE / "seeds.json")
    coefficients = (HERE / "coefficients.tsv").read_text()
    require(
        digest(coefficients.encode()) == (HERE / "fit.sha256").read_text().strip(),
        "changed fit",
    )
    sums = checksums(records)
    if not summaries:
        require(
            sums == (HERE / "records.sha256").read_text(), "archive digest mismatch"
        )
    for panel in PANELS[:2]:
        repeat(records, panel, records / f"x86_64-{panel}.tsv.gz")
    tables = analyze(records, seeds, coefficients)
    tables["records.sha256"] = sums
    for name, text in tables.items():
        if summaries:
            summaries.mkdir(exist_ok=True, parents=True)
            with (summaries / name).open("xb") as handle:
                handle.write(text.encode())
        else:
            require((HERE / name).read_bytes() == text.encode(), f"changed {name}")
    print(
        "Rebuilt benefit tables"
        if summaries
        else "Verified benefit fit, schedules, costs, and paired outcomes"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--summaries", type=Path)
    modes.add_argument("--repeat", nargs=2, metavar=("PANEL", "FILE"))
    args = parser.parse_args()
    if args.repeat:
        repeat(args.records, *args.repeat)
        print("Matched the repeated panel apart from clocks")
    else:
        review(args.records, args.summaries)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError) as error:
        sys.exit(f"Benefit audit failed. {error}")
