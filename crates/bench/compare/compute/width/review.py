# usage: review.py --records DIR [--select | --summaries DIR | --repeat PANEL FILE]
"""Recompute all saved measurements without Rust, training, or network access."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

from audit import batches, pairs
from measure import Results, render, select
from plan import DRAWS, HERE, PANELS, digest, fixed, read_salts, require

ARCHITECTURES = ("aarch64", "x86_64")


def frozen():
    names = [
        "registration.json",
        "selected.tsv",
        "audit.py",
        "oracle.py",
        "measure.py",
        "inference.py",
        "review.py",
    ]
    return {name: digest((HERE / name).read_bytes()) for name in names}


def checksums(directory):
    names = [
        "seeds.json",
        *(f"{arch}-{phase}.tsv.gz" for arch in ARCHITECTURES for phase in PANELS),
    ]
    result = []
    for name in sorted(names):
        with (directory / name).open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        result.append(f"{checksum}  {name}\n")
    return "".join(result)


def identical(name, text):
    require(text.encode() == (HERE / name).read_bytes(), f"changed {name}")


def costs(phases):
    rows = []
    for stage, results in phases:
        for task in sorted({key[1] for key in results.fit}):
            times = [
                pair
                for (_, name), values in results.fit.items()
                if name == task
                for pair in values
            ]
            entries = [
                cell
                for (current, _), cells in results.matrix.items()
                if current == task
                for arm, cell in cells.items()
                if arm != "matched"
            ]
            n = len(times)
            arm_fit, x86_fit = map(sum, zip(*times))
            rows.append(
                [
                    stage,
                    task,
                    n,
                    n * DRAWS[task],
                    len(fixed(task)),
                    sum(x.n for x in entries),
                    sum(x.visits for x in entries),
                    sum(x.n + x.rows for x in entries),
                    arm_fit / 1e9,
                    x86_fit / 1e9,
                    sum(x.arm for x in entries) / 1e9,
                    sum(x.x86 for x in entries) / 1e9,
                ]
            )
    return render(
        "stage task pools observations grid decisions visits model_rows arm_fit_s x86_fit_s arm_plan_s x86_plan_s",
        rows,
    )


def review(records, select_only, summaries):
    salts = read_salts(records / "seeds.json")
    if not select_only:
        require(
            json.loads((HERE / "frozen.json").read_text()) == frozen(),
            "changed analysis or selection",
        )
        sums = checksums(records)
        if not summaries:
            identical("records.sha256", sums)
    phases = []
    for panel in ("dev", "validation"):
        phase = Results()
        for batch in batches(records, salts, panel):
            phase.add(panel, batch)
        phases.append((panel, phase))
    choices, selected = select(*(obj.matrix for _, obj in phases))
    if select_only:
        sys.stdout.write(selected)
        return
    identical("selected.tsv", selected)
    blind = Results()
    for panel in ("blind-a", "blind-b"):
        for batch in batches(records, salts, panel):
            blind.add(panel, batch, choices)
    tables = {
        "records.sha256": sums,
        "matrix.tsv": blind.table(),
        "paired.tsv": blind.contrasts(),
        "costs.tsv": costs([*phases, ("blind", blind)]),
    }
    if summaries:
        summaries.mkdir(parents=True, exist_ok=True)
        for name, text in tables.items():
            with (summaries / name).open("xb") as stream:
                stream.write(text.encode())
        print("Rebuilt", ", ".join(tables))
    else:
        for name, text in tables.items():
            identical(name, text)
        print(
            "Verified width records, fixed choices, costs, and paired outcomes on both architectures"
        )


def repeat(records, panel, path):
    require(panel in PANELS, "unknown panel")
    with (
        gzip.open(
            records / f"aarch64-{panel}.tsv.gz", "rt", encoding="ascii"
        ) as reference,
        gzip.open(path, "rt", encoding="ascii") as rerun,
    ):
        count = sum(1 for _ in pairs(reference, rerun))
    require(count > 0, "empty panel")
    print(f"Matched {count} non-timing records for {panel}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--select", action="store_true")
    modes.add_argument("--summaries", type=Path)
    modes.add_argument("--repeat", nargs=2, metavar=("PANEL", "FILE"))
    args = parser.parse_args()
    if args.repeat:
        repeat(args.records, *args.repeat)
    else:
        review(args.records, args.select, args.summaries)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError) as exc:
        sys.exit(f"Width audit failed. {exc}")
