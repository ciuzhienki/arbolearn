# usage: python3 -BS review.py --records DIRECTORY [--python] [--retrained] [--write DIRECTORY]
"""Verify every paired menu and all published summaries without retraining."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import analysis
import capture
import design as d
import outcomes
import recipes
import work
from records import manifest, require, verify


def reports(folder, retrained, pure):
    actual = d.inventory(folder, d.PANELS)
    if not retrained:
        require(
            actual == (d.HERE / "records.sha256").read_text(),
            "different paired archive",
        )
        require(
            manifest(folder, d.files(d.CAL))
            == (d.HERE / "calibration.sha256").read_text(),
            "changed calibration",
        )
    verify(d.HERE / "analysis.sha256", d.HERE)
    bases = d.seeds(d.HERE / "seeds.tsv")
    worker = json.loads((folder / "development.json").read_bytes())["worker"]
    panels = capture.metadata(folder, d.PANELS, worker)
    require(
        all(panels[k]["retrained"] is retrained for k in d.BLIND),
        "wrong collection mode",
    )
    selected, trace = recipes.reproduce(folder, bases, panels)
    require(
        trace == (d.HERE / "selection.tsv").read_text(), "different validation choices"
    )
    print("Both calibration checks passed", file=sys.stderr, flush=True)
    groups, coverage = outcomes.collect(folder, bases, selected)
    tables = (
        work.report(folder, panels)
        | outcomes.reports(groups, coverage)
        | analysis.report(groups, pure)
    )
    require(d.inventory(folder, d.PANELS) == actual, "modified observations")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--python",
        action="store_true",
        help="sum ordered draws without a Rust compiler",
    )
    parser.add_argument("--write", type=Path)
    parser.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    if args.write and args.write.exists():
        parser.error("supply an unused output path")
    if args.retrained and not args.write:
        parser.error("provide --write to record timings for fresh training")
    pure = args.python or shutil.which("rustc") is None
    print(
        "Bootstrap arithmetic",
        "Python" if pure else "Rust",
        file=sys.stderr,
        flush=True,
    )
    tables = reports(args.records, args.retrained, pure)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for name, text in tables.items():
            (args.write / name).write_text(text)
    else:
        for name, text in tables.items():
            require((d.HERE / name).read_text() == text, f"different summary {name}")
    print(tables["summary.tsv"], end="")


if __name__ == "__main__":
    main()
