"""Compare the shipping example with two independent rational projections."""

import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import linear
import signed


def integers(field):
    return tuple(map(int, field.split(",")))


def compare(binary):
    data = subprocess.run(
        [binary, "signed_orders", "--test-threads=1", "--nocapture"],
        env={**os.environ, "ARBOLEARN_GRADIENT_ORACLE": "1"},
        text=True,
        capture_output=True,
        check=False,
    )
    if data.returncode:
        raise RuntimeError(data.stdout + data.stderr)
    seen = set()
    errors = []
    for line in data.stdout.splitlines():
        if not line.startswith("SIGNED "):
            continue
        _, low, high, prior, indices, replies, output = line.split()
        order = integers(indices)
        paid = dict(zip(order, integers(replies), strict=True))
        key = integers(prior), int(low), int(high), 4, order
        case = (key, integers(replies))
        if case in seen:
            raise ValueError(f"duplicate prefix {key}")
        seen.add(case)
        mass, reference = signed.sequence(*key, paid, "integer")
        if mass <= 0 or linear.sequence(*key, paid, "integer") != (mass, reference):
            raise ValueError(f"rational disagreement for {key}")
        floats = map(float, output.split(","))
        for y, exact in zip(floats, reference, strict=True):
            if not math.isfinite(y):
                raise ValueError("invalid signed output")
            gap = abs(Fraction(y) - exact)
            if gap > Fraction(1, 10**11):
                raise ValueError(f"floating disagreement for {key}")
            errors.append(gap)
    if len(seen) != 533:
        raise ValueError(f"expected 533 discovery orders, found {len(seen)}")
    print(
        f"Checked {len(seen)} signed orders, {len(errors)} entries, maximum absolute error {float(max(errors)):.4g}"
    )


if __name__ == "__main__":
    compare(Path(sys.argv[1]).resolve())
