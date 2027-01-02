# usage: python3 -BS review.py --records DIRECTORY [--retrained] [--write DIRECTORY]
"""Verify the complete support study without recompiling or retraining."""

import argparse
import json
import sys
from pathlib import Path

import calibrate
import contrasts
import measures
import policies
import run
from cohort import CALIBRATION, HERE, PANELS, require, seeds, verify
from records import manifest


def reports(folder, retrained):
    actual = run.inventory(folder, PANELS)
    if not retrained:
        require(
            actual == (HERE / "records.sha256").read_text(),
            "different observation archive",
        )
        require(
            manifest(folder, run.files(CALIBRATION))
            == (HERE / "calibration.sha256").read_text(),
            "different calibration archive",
        )
    verify(HERE / "analysis.sha256", HERE)
    bases = seeds(HERE / "seeds.tsv")
    worker = json.loads((folder / "development.json").read_bytes())["worker"]
    panels = run.metadata(folder, PANELS, worker)
    chosen, selection = calibrate.reproduce(folder, bases, panels)
    require(
        selection == (HERE / "selection.tsv").read_text(), "held-out choices changed"
    )
    print("Development and validation matched", file=sys.stderr, flush=True)
    groups = policies.samples(folder, bases, chosen)
    tables = (
        contrasts.report(groups)
        | policies.diagnostics(groups)
        | measures.reports(folder, panels)
    )
    require(actual == run.inventory(folder, PANELS), "observation files changed")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--retrained", action="store_true")
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    if args.retrained and not args.write:
        parser.error("provide --write for independent training timings")
    if args.write and args.write.exists():
        parser.error("provide an unused output directory")
    tables = reports(args.records, args.retrained)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for key, value in tables.items():
            (args.write / key).write_text(value)
    else:
        for key, value in tables.items():
            require((HERE / key).read_text() == value, f"changed {key}")
    print(tables["summary.tsv"], end="")


if __name__ == "__main__":
    main()
