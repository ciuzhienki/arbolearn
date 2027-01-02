# usage: python3 -BS checks/cases.py --records DIR
"""Inspect two screening failures after running the full audit."""

import argparse
import gzip
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import design
from law import START, value


def recover(folder):
    expected = (design.HERE / "records.sha256").read_text()
    require = design.require
    require(
        design.signed(folder, (p.name for p in folder.iterdir())) == expected,
        "archive checksum",
    )
    key = design.reveal("screen", design.HERE)
    policies = {}
    # Task, offset, stop, arm index, rate index, and readout from the frozen selection.
    keys = {
        (0, 19, 12288, 2, 4, "U"): "A",
        (0, 19, 12288, 0, 2, "L"): "H1",
        (1, 63, 3072, 2, 3, "L"): "A",
        (1, 63, 3072, 1, 3, "U"): "H100",
    }
    with gzip.open(folder / "screen.gz") as data:
        while header := data.read(12):
            task, i, a, k, _ = struct.unpack("<4BQ", header)
            for t in design.STOPS:
                status, _, size, _ = struct.unpack("<BBHi", data.read(8))
                data.read(40 + size)
                if status:
                    break
                for read in ("L", "U"):
                    width = (44, 55)[task]
                    raw = data.read(4 * width)
                    label = keys.get((task, i, t, a, k, read))
                    if label:
                        scores = iter(struct.unpack(f"<{width}f", raw))
                        menu = design.case(task, i, key, None).menu
                        policy = tuple(
                            max(row, key=lambda _: next(scores), default=-1)
                            for row in menu
                        )
                        require(next(scores, None) is None, "legal scores")
                        policies[task, label] = policy
    require(len(policies) == 4, "missing paired example")
    for (task, arm), policy in sorted(policies.items()):
        total = value(task, policy)[START[task]]
        print(design.TASKS[task], arm, policy, round(total, 6) + 0.0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        usage="python3 -BS checks/cases.py --records DIR", description=__doc__
    )
    p.add_argument("--records", required=True, type=Path)
    recover(p.parse_args().records)
