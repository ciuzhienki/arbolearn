"""Compare two runs bit for bit outside clock fields."""
# usage: python3 -BS compare.py SAVED FRESH

import argparse
from pathlib import Path

from audit import read, require


def equal_rows(first, second):
    return (
        first[:3] == second[:3]
        and first.slots == second.slots
        and first.vectors == second.vectors
    )


def compare(saved, fresh, kind):
    for name in ("jobs", "menus"):
        require((saved / name).read_bytes() == (fresh / name).read_bytes(), name)
    count = 0
    with (
        (saved / "jobs").open() as jobs,
        (saved / "records").open("rb") as original,
        (fresh / "records").open("rb") as replay,
    ):
        for count, job in enumerate(jobs, 1):
            first = read(original)
            second = read(replay)
            identity = tuple(map(int, job.split()[:3]))
            require(first[:3] == identity, f"unexpected job {kind} {count}")
            require(equal_rows(first, second), f"changed output {kind} {count}")
        require(count and not original.read(1) and not replay.read(1), kind)
    return count


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("saved", type=Path)
    cli.add_argument("fresh", type=Path)
    args = cli.parse_args()
    for panel in ("error", "clock"):
        rows = compare(args.saved / panel, args.fresh / panel, panel)
        print(panel, rows, "matching jobs, slots, and gradient vectors")
