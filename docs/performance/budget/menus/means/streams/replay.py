"""From means/, run python3 -B -m streams.replay to verify binary64 means."""

import csv
import math
import sys
from fractions import Fraction
from itertools import cycle, islice
from pathlib import Path

from oracle import MASK, STEP, bits, rotate, words


def replay(mode, read, case, streams, updates):
    rng = words(0x5354524D)

    def draw(i, lane):
        base = 0.1 + lane / 16
        if case == "fixed":
            return base
        if case == "signed":
            unit = ((next(rng) >> 11) + 0.5) / 2**53
            return 2 * min(unit, math.nextafter(1.0, 0.0)) - 1
        if case == "range":
            big = 2.0 ** (54 + 17 * lane)
            return (big, base, base / big, -big, -base, -base / big, base, -base)[i % 8]
        hi, lo = sys.float_info.max, math.ulp(0.0)
        return (hi, hi, -hi, -hi, lo, -lo, base, -base)[i % 8]

    def tape():
        for t in range(min(64, updates)):
            n = 1 + t % 7 if mode == "counted" else 1
            indices = range(4 * t, 4 * t + 4) if mode == "merge" else (t,)
            yield (
                n * len(indices),
                [
                    n * sum(Fraction(draw(i, lane)) for i in indices)
                    for lane in range(16)
                ],
            )

    digest = visits = 0
    sums = [Fraction(0)] * 16
    for t, (n, group) in enumerate(islice(cycle(tape()), updates)):
        visits += n
        sums = [a + b for a, b in zip(sums, group, strict=True)]
        if read == "each" or t + 1 == updates:
            batch = [bits(float(s / visits)) ^ visits for s in sums]
            for word in islice(cycle(batch), streams):
                digest = ((rotate(digest, 17) * STEP) & MASK) ^ word
    return f"{digest:016x}"


def main():
    checked = {}
    with Path(__file__).with_name("runs.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (
                row["mode"],
                row["read"],
                row["case"],
                int(row["streams"]),
                int(row["updates"]),
            )
            if key not in checked:
                checked[key] = replay(*key)
            if checked[key] != row["digest"]:
                raise ValueError(f"invalid return digest for {key}")
    if len(checked) != 96:
        raise ValueError("expected 96 distinct workloads")
    print(f"Verified {len(checked)} distinct workloads against rational means")


if __name__ == "__main__":
    main()
