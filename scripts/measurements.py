"""Trace and replay the studies offline. scripts/data packs, fetches, verifies, and publishes their records."""

import argparse
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

from measurement.catalog import (
    INPUTS,
    MANIFEST,
    check_references,
    datasets,
    locate,
    regular,
    render,
    select,
)
from measurement.checkout import export_sources, run
from measurement.policy import audit, check
from measurement.repeat import RECIPES, repeat
from measurement.samples import verify_receipt
from measurement.space import space
from measurement.transient import review_package


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("index", help="print the Markdown dataset index")
    usage = commands.add_parser(
        "space", help="report local storage use and free space as JSON"
    )
    usage.add_argument(
        "--min-free-gib",
        type=float,
        default=0,
        metavar="N",
        help="fail below N GiB of free space",
    )
    usage.add_argument(
        "--btrfs",
        action="store_true",
        help="also measure shared extents with btrfs filesystem du",
    )
    review = commands.add_parser(
        "review-package",
        help="verify and run a trusted local studies package in a temporary directory",
        allow_abbrev=False,
    )
    review.add_argument("path", type=Path, metavar="PATH")
    review.add_argument(
        "--verify-only",
        action="store_true",
        help="verify the package and records without running its reviewer",
    )
    commands.add_parser(
        "audit", help="compare experimental files in Git, the worktree and the catalog"
    )
    lookup = commands.add_parser(
        "locate", help="show provenance by original record path"
    )
    lookup.add_argument("path", help="original repository-relative file name")
    guard = commands.add_parser(
        "check", help="check Git data policy and source references offline"
    )
    guard.add_argument(
        "--staged", action="store_true", default=os.environ.get("LS_FILES") == "staged"
    )
    sources = commands.add_parser(
        "sources",
        help="export measured sources with test inputs, or use --current for code only",
    )
    sources.add_argument("--output", type=Path, required=True)
    revision = sources.add_mutually_exclusive_group()
    revision.add_argument(
        "--pre-split",
        action="store_true",
        help="restore the standalone library used after the benchmark move and before the crate split",
    )
    revision.add_argument(
        "--legacy",
        action="store_true",
        help="restore the pre-move checkout and test inputs without reverting library revisions",
    )
    revision.add_argument(
        "--study", help="restore the collector for one compute dataset ID"
    )
    revision.add_argument(
        "--current",
        action="store_true",
        help="start a new study from current files and create SOURCES.sha256",
    )
    commands.add_parser(
        "receipt", help="compare the cached Othello files with their public receipt"
    )
    panels = commands.add_parser(
        "panels", help="check a family of stored records and rerun its offline readers"
    )
    panels.add_argument("family", choices=("burn", "learning"))
    fresh = commands.add_parser(
        "repeat", help="run a registered collector in a disposable historical checkout"
    )
    fresh.add_argument("study", choices=sorted([*RECIPES, "opening"]))
    fresh.add_argument(
        "--show",
        action="store_true",
        help="print the single-host script without running it",
    )
    fresh.add_argument(
        "--part", choices=("x86", "arm", "switch", "review"), help="opening only"
    )
    fresh.add_argument(
        "--records", type=Path, help="directory with one subdirectory per opening part"
    )
    review = commands.add_parser(
        "run", help="run an offline reviewer with verified data at the historical paths"
    )
    review.add_argument(
        "--group",
        action="append",
        default=[],
        help="dataset ID, repeatable (default all)",
    )
    review.add_argument("command", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main():
    args = options()
    root = Path(__file__).resolve().parent.parent
    if args.action == "space":
        report = space(root, min_free_gib=args.min_free_gib, btrfs=args.btrfs)
        print(json.dumps(report, indent=2))
        return 0 if report["complete"] and report["enough_free"] else 1
    if args.action == "review-package":
        review_package(root, args.path, verify_only=args.verify_only)
        return 0
    if hasattr(args, "output"):
        args.output = args.output.parent.resolve() / args.output.name
    if args.action == "audit":
        print(json.dumps(audit(root), indent=2))
        return 0
    if args.action == "check":
        check(root, args.staged)
        return 0
    if args.action == "receipt":
        verify_receipt(lambda path: (root / path).read_bytes())
        return 0

    catalog = datasets(regular(root / MANIFEST).read_bytes())
    if args.action == "repeat":
        repeat(root, catalog, args)
        return 0

    def read(path):
        return regular(root / path).read_bytes()

    if args.action == "locate":
        info = locate(catalog.values(), args.path)
        check_references([catalog[key] for key in info["review_datasets"]], read)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0
    if args.action == "sources":
        export_sources(
            root,
            list(catalog.values()),
            args.output,
            current=args.current,
            legacy=args.legacy,
            pre_split=args.pre_split,
            study=args.study,
        )
        print(f"Prepared measurement sources in {args.output}")
        return 0
    if args.action == "index":
        print(render(catalog.values()), end="")
        return 0
    if args.action == "panels":
        prefixes = {
            "burn": ("burn-",),
            "learning": ("cubecl-", "supervised-", "q-"),
        }
        args.group = [key for key in catalog if key.startswith(prefixes[args.family])]
        if not args.group:
            raise ValueError(f"no records for {args.family}")
        args.command = [
            sys.executable,
            "-BS",
            "scripts/measurement/panels.py",
            args.family,
        ]
    groups = select(catalog, args.group, review=True)
    check_references([g for g in groups if g["id"] != INPUTS], read)
    return run(root, groups, args.command)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        ValueError,
        OSError,
        TypeError,
        KeyError,
        EOFError,
        tarfile.TarError,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(f"measurements: {exc}")
