"""Compare late and early calls within each fresh process in control.py reports."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import control_table
from _regression.paired import apply_holm, sign_probability


def windows(blocks):
    """Keep the two window medians for every process, including ties."""
    size = len(blocks[0]) // 4
    if not size:
        raise ValueError("at least four calls per process required")
    pairs = [(median(b[-size:]), median(b[:size])) for b in blocks]
    ratios = [late / early for late, early in pairs]
    slower = sum(late > early for late, early in pairs)
    return {
        "ratio": median(ratios),
        "slower": slower,
        "p": sign_probability(slower, len(pairs)),
        "late_early_ns": " ".join(f"{a}/{b}" for a, b in pairs),
    }


def observations(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    control_table.check_report(report)
    if report["pair_unit"] != "process" or report["isolated_workers"] is not True:
        raise ValueError("requires isolated fresh process pairs")
    control_table.check_measurements(report)
    device = control_table.device(report)
    for trial in report["results"].values():
        for op in ("train", "infer"):
            data = control_table.observation(report, trial, op, "", "", device)
            context = {
                field: data[field]
                for field in (
                    "device",
                    "task",
                    "method",
                    "seed",
                    "batch",
                    "hidden",
                    "steps",
                    "op",
                    "repeat",
                    "blocks",
                    "program",
                    "comparison",
                    "replay",
                )
            }
            yield (
                context,
                {
                    label: windows(trial[op][side]["blocks_ns"])
                    for label, side in (("a", "rust"), ("b", report["peer"]))
                },
            )


def series(label, paths):
    if not paths:
        raise ValueError("a series requires at least one control report")
    rows = {}
    for path in paths:
        for context, sides in observations(Path(path)):
            key = tuple(context.values())
            if key in rows:
                raise ValueError(f"duplicate comparison in {label}")
            rows[key] = context, sides
    for side in ("a", "b"):
        family = {
            i: {"paired": {"median": sides[side]}}
            for i, (_, sides) in enumerate(rows.values())
        }
        apply_holm(family)
    for key in sorted(rows):
        context, sides = rows[key]
        row = {"series": label, **context}
        for name, evidence in sides.items():
            for field in ("ratio", "slower", "holm_p", "late_early_ns"):
                row[f"{name}_{field}"] = control_table.cell(evidence[field])
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--series",
        action="append",
        nargs="+",
        required=True,
        help="a unique label followed by one or more control JSON reports",
    )
    args = parser.parse_args()
    if len({entry[0] for entry in args.series}) != len(args.series):
        parser.error("series labels must be distinct")
    table = [row for label, *paths in args.series for row in series(label, paths)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)


if __name__ == "__main__":
    main()
