# usage: python3 -BS review.py --records DIRECTORY
"""Audit the original synthetic CPU screen without executing Burn."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

from analysis import load, report
from reproduce import timing_source

HERE = Path(__file__).resolve().parent


# Undo only the display edits to check the original locked bytes.
DISPLAY = {
    "fixed.rs": [("proper two-row\n    // table", "proper two-row table")],
    "protocol.md": [
        ("(../../../bench/compare/compute/system/README.md)", "(../README.md)"),
        ("gemm", "`gemm`"),
        ("strided weight", "weight with a different stride"),
        ("autograd", "automatic differentiation"),
        ("Adam or targets", "Adam, or targets"),
        ("crossed masks and", "crossed masks, and"),
        ("elementwise work", "work per element"),
        ("map and extra", "map, and extra"),
        ("rl and learning", "`rl` and `learning`"),
        (
            "arbolearn-burn with cpu and cpu-fast",
            "`arbolearn-burn` with `cpu` and `cpu-fast`",
        ),
        ("arguments and compiler", "arguments, and compiler"),
    ],
    "timing.md": [
        ("MLPs", "MLP models"),
        ("release and no autograd", "release, and no automatic differentiation"),
        ("models unsynchronized Double DQN", "models Double DQN between target copies"),
        ("Precheck", "Check"),
    ],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(base, entries):
    for expected, name in entries:
        require(sha256((base / name).read_bytes()).hexdigest() == expected, name)


def manifest(base, path):
    verify(base, [line.split("  ", 1) for line in path.read_text().splitlines()])


def sources(root):
    with (HERE / "lock.tsv").open(newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    verify(HERE, [(r["sha256"], r["object"]) for r in rows if r["stage"] == "portable"])
    original = {r["object"]: r["sha256"] for r in rows if r["stage"] == "measured"}
    verify(HERE, [(original["timing.rs"], "timing.rs")])
    for name, edits in DISPLAY.items():
        text = (HERE / name).read_text()
        for old, new in reversed(edits):
            text = text.replace(new, old)
        require(sha256(text.encode()).hexdigest() == original[name], name)
    body = timing_source(
        (HERE / "fixed.rs").read_text(), (HERE / "timing.rs").read_text()
    )
    require(sha256(body.encode()).hexdigest() == original["cost.rs"], "timed source")
    manifest(root, HERE / "rust.sha256")


def main():
    if not __debug__:
        raise SystemExit("Run Python without optimization.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, help="Repository root, if source is staged elsewhere"
    )
    parser.add_argument("--records", required=True, type=Path)
    args = parser.parse_args()
    sources(args.root or HERE.parents[5])
    manifest(args.records, HERE / "records.sha256")
    report(load(args.records / "timing.tsv"))


if __name__ == "__main__":
    main()
