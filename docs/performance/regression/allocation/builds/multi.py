"""Audit the single 255 by 64 gate or export a fresh report to stdout."""

import argparse
import csv
import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEXED = tuple(
    f"{prefix}{rule}-multi"
    for prefix in ("", "root-")
    for rule in ("tracking", "uct", "puct")
)
NAMES = tuple(name for base in INDEXED for name in (base, f"{base}-packed"))


def checker():
    # This private copy checks one family of 12 cases instead of two of 18.
    spec = spec_from_file_location("affine_check", HERE.parents[1] / "affine-check.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ALLOCATION = (NAMES,)
    return module


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, strict=True))


def matched_counts(audit, rows):
    """Recompute one-sided signs on the same 24 tests for every session."""
    tests = {}
    for name in NAMES:
        paired = {}
        for metric in audit.METRICS:
            x, y = (
                list(map(int, rows[name][f"{engine}_{metric}_blocks_ns"].split()))
                for engine in audit.ENGINES
            )
            audit.check(audit.valid_block(x, 16) and audit.valid_block(y, 16), name)
            slower = sum(a > b for a, b in zip(x, y, strict=True))
            paired[metric] = {"p": audit.sign_probability(slower, 16)}
        tests[name] = {"paired": paired}
    audit.apply_holm(tests)
    return [
        sum(t["paired"][metric]["regression"] for t in tests.values())
        for metric in audit.METRICS
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--report", type=Path, help="export the raw JSON as CSV")
    source.add_argument(
        "--csv",
        type=Path,
        default=HERE / "amd-fma-multi.csv",
        help="replay a saved gate",
    )
    args = parser.parse_args()
    audit = checker()
    if args.report:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        builds = {
            (r["rust"]["extension_sha256"], r["jax"]["jax"], r["jax"]["numpy"])
            for r in report["results"].values()
        }
        audit.check(len(builds) == 1, "builds")
        records = audit.export(report, NAMES)
    else:
        records = read(args.csv)
    audit.check(tuple(r["case"] for r in records) == NAMES, "case order")
    rows = {r["case"]: r for r in records}
    for base in INDEXED:
        audit.check_workloads(base, rows[base], rows[f"{base}-packed"])
    if args.report:
        writer = csv.DictWriter(sys.stdout, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        return

    audit.check(all(row["cpu"] == "x86_64" for row in records), "AMD architecture")
    audit.replay(rows, NAMES)
    print("Matched Holm failures (P50, P95)")
    for path in ("amd.csv", "amd-compact.csv", "amd-native.csv"):
        subset = [r for r in read(HERE.parent / path) if r["case"] in NAMES]
        old = {r["case"]: r for r in subset}
        audit.check(len(subset) == len(NAMES) and set(old) == set(NAMES), path)
        for name in NAMES:
            audit.check_workloads(name, rows[name], old[name])
        print(path, *matched_counts(audit, old))
    print(args.csv.name, *matched_counts(audit, rows))


if __name__ == "__main__":
    main()
