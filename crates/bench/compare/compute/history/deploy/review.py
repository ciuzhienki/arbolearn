"""Rebuild the transfer comparison from the two independent CPU panels."""

import argparse
from pathlib import Path

import calibration
import case
import comparisons
import paired
from calibration import HERE, SUPPORT
from records import require, verify


def reports(folder, support=None, retrained=False):
    verify(HERE / "analysis.sha256", HERE)
    verify(SUPPORT / "source.sha256", SUPPORT)
    if support is not None:
        require(
            calibration.rerank(support) == (HERE / "single.tsv").read_text(),
            "different tuned single",
        )
    groups, work = paired.measure(folder, retrained)
    tables = comparisons.report(groups) | work
    tables["case.tsv"] = case.diagnostic(folder, tables["summary.tsv"])
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--support",
        type=Path,
        help="recompute the shortlist from the old support records",
    )
    parser.add_argument("--retrained", action="store_true")
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    if args.retrained and not args.write:
        parser.error("provide --write for new measurements")
    if args.write and args.write.exists():
        parser.error("choose an unused destination")
    tables = reports(args.records, args.support, args.retrained)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for name, contents in tables.items():
            (args.write / name).write_text(contents)
    else:
        for name, contents in tables.items():
            require((HERE / name).read_text() == contents, f"changed {name}")
    print(tables["gates.tsv"], end="")


if __name__ == "__main__":
    main()
