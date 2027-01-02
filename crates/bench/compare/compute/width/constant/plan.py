"""Prepare reproducible pairs for the constant-return check."""

import argparse
import hashlib
import subprocess
from pathlib import Path

MASK = (1 << 64) - 1
BLOCKS = 16
GAMES = 6


def mix(value):
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9 & MASK
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB & MASK
    return value ^ (value >> 31)


def seeds(seed, case, games):
    start = seed + (min(case, 4) << 32)
    count = games if case < 4 else 32 * games
    return [mix((start + i) & MASK) for i in range(count)]


def jobs():
    used = set()
    for block in range(BLOCKS):
        key = f"arbolearn/constant/1/{block}".encode()
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
        for case in range(5):
            draws = seeds(seed, case, GAMES)
            if not used.isdisjoint(draws):
                raise ValueError("repeated seed")
            used.update(draws)
        modes = ("clock", "sham") if block % 2 else ("sham", "clock")
        for mode in modes:
            yield f"{block:02}-{mode}.tsv", mode, seed, GAMES


def collect(worker, records):
    records.mkdir()
    for name, mode, seed, games in jobs():
        with (records / name).open("xb") as output:
            subprocess.run(
                [worker, mode, str(seed), str(games)], stdout=output, check=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--records", type=Path)
    args = parser.parse_args()
    if args.worker and args.records:
        collect(args.worker.resolve(), args.records)
    elif args.worker or args.records:
        parser.error("use both --worker and --records for collection")
    else:
        for job in jobs():
            print(*job, sep="\t")
