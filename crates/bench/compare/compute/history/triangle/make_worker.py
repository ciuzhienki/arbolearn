# usage: python3 -BS make_worker.py DIRECTORY [--discover]
"""Reuse the frozen CPU and replay code in a private test build."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "lag"))
import build
from build import change

BASE_PREPARE = build.prepare
BASE_INPUTS = build.originals() | {p.name: p for p in HERE.glob("*.rs")}
INVENTORY = build.inventory


def prepare(folder):
    BASE_PREPARE(folder)
    root = folder / build.MODULE
    replay = root / "replay.rs"
    change(replay, "BUDGETS, ErrorResult", "ErrorResult")
    change(replay, "BUDGETS[1]", "request.ends[1]")
    change(replay, "BUDGETS.contains(&t)", "request.ends.contains(&t)")
    change(replay, "sync_every: 28", "sync_every: 14")
    view = root / "readout.rs"
    change(view, "pub struct Window {", "#[derive(Clone)]\npub struct Window {")
    change(view, "fn forecast(", "pub fn forecast(")
    text = view.read_text()
    before, _, rest = text.partition("pub fn date(")
    _, mark, end = rest.partition("impl Window {")
    if not mark:
        raise ValueError("missing readout hook")
    view.write_text(
        before
        + """fn date(end: usize, t: usize) -> Option<usize> {
    super::dates(end).iter().position(|&date| date == t)
}

"""
        + mark
        + end
    )


def inventory(rows, folder):
    paths = {
        build.ROOT / row.split("  ", 1)[1]
        for row in INVENTORY(rows, folder).splitlines()
    }
    return build.manifest(paths | {HERE / "make_worker.py"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--discover", action="store_true")
    args = parser.parse_args()
    build.verify()
    build.originals = lambda: BASE_INPUTS
    build.prepare = prepare
    build.inventory = inventory
    build.build(args.directory.resolve(), True)
    if (
        not args.discover
        and (args.directory / "inputs.sha256").read_bytes()
        != (HERE / "rust.sha256").read_bytes()
    ):
        raise ValueError("changed compiler inputs")


if __name__ == "__main__":
    main()
