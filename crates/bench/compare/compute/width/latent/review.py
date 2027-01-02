# usage: review.py (--jobs PANEL | --records DIR [--select] | --fresh DIR)
"""Audit placement with unknown dependence, with an optional fresh clock."""

import argparse
import hashlib
import sys
from pathlib import Path

import report as analysis
from observe import (
    BLIND,
    CELLS,
    COUNTS,
    HERE,
    ROOT,
    check_seeds,
    digest,
    jobs,
    read,
    require,
)

TRAIN = ("dev", "validation")


def inventory(root, files):
    return "".join(f"{digest((root / f).read_bytes())}  {f}\n" for f in sorted(files))


def mandatory():
    width = HERE.parent.relative_to(ROOT)
    linked = (
        "src/tasks.rs",
        "switch/main.rs",
        "switch/policy.py",
        "precision/main.rs",
        "dependence/main.rs",
        "dependence/analysis.py",
        "dependence/reference.py",
        "plan.py",
        "measure.py",
        "inference.py",
        "oracle.py",
    )
    local = (
        "main.rs",
        "build.py",
        "protocol.md",
        "commitments.json",
        "test_latent.py",
        "observe.py",
        "review.py",
        "report.py",
    )
    return {
        "Cargo.toml",
        "Cargo.lock",
        "crates/bench/Cargo.toml",
        "crates/envs/Cargo.toml",
        "crates/validation/Cargo.toml",
        "src/lib.rs",
        *((width / f).as_posix() for f in linked),
        *((width / "latent" / f).as_posix() for f in local),
    }


def validate_sources():
    text = (HERE / "source.sha256").read_text()
    names = [line.split("  ", 1)[1] for line in text.splitlines()]
    require(
        mandatory().issubset(names)
        and len(set(names)) == len(names)
        and all(not Path(x).is_absolute() and ".." not in Path(x).parts for x in names),
        "source paths",
    )
    require(inventory(ROOT, names) == text, "source fingerprint")


def check_selection():
    require(
        inventory(HERE, ["selected.tsv"]) == (HERE / "selection.sha256").read_text(),
        "selection fingerprint",
    )


def filenames(records, panels):
    names = {p + ".tsv.gz" for p in panels}
    require(
        records.is_dir() and {p.name for p in records.iterdir()} == names,
        "missing or extra recordings",
    )
    return names


def review(records, salts, select=False, fresh=False, emit=None):
    panels = TRAIN if select else tuple(COUNTS)
    names = filenames(records, panels)
    if not select:
        check_selection()
    if not select and not fresh and not emit:
        require(
            inventory(records, names) == (HERE / "records.sha256").read_text(),
            "record fingerprint",
        )
    groups = {}
    signatures = []
    for panel in panels:
        cells = {cell: [] for cell in (CELLS if panel in BLIND else CELLS[:2])}
        signature = hashlib.sha256()
        for cell, pool in read(
            records / (panel + ".tsv.gz"), jobs(salts, panel), signature
        ):
            cells[cell].append(pool)
        groups[panel] = cells
        signatures.append(f"{panel}\t{signature.hexdigest()}\n")
    fixed, selection = analysis.select(groups)
    if select:
        return selection
    require((HERE / "selected.tsv").read_text() == selection, "selection")
    decisions = "panel\tsha256\n" + "".join(signatures)
    if not emit:
        require(
            decisions == (HERE / "decisions.tsv").read_text(),
            "changed deterministic outputs",
        )
    reports = analysis.summaries(groups, fixed)
    if emit:
        emit.mkdir()
        for name, data in {
            **reports,
            "decisions.tsv": decisions,
            "records.sha256": inventory(records, names),
        }.items():
            with (emit / name).open("x", encoding="ascii") as f:
                f.write(data)
    elif not fresh:
        for name, data in reports.items():
            require(
                (HERE / name).read_bytes() == data.encode("ascii"),
                f"summary mismatch in {name}",
            )
    return reports["summary.tsv"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--jobs", choices=COUNTS)
    mode.add_argument("--records", type=Path)
    mode.add_argument("--fresh", type=Path)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--emit", type=Path)
    args = parser.parse_args()
    if (args.select or args.emit) and not args.records or (args.select and args.emit):
        parser.error("selection or initial export requires --records alone")
    validate_sources()
    salts = check_seeds(args.seeds)
    if args.jobs:
        if args.jobs in BLIND:
            check_selection()
        for job in jobs(salts, args.jobs):
            print(*job, sep="\t")
    else:
        sys.stdout.write(
            review(
                args.records or args.fresh,
                salts,
                args.select,
                bool(args.fresh),
                args.emit,
            )
        )


if __name__ == "__main__":
    main()
