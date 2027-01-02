"""Certify binary32 midpoints with integer enclosures for the two Adam coefficients."""

import argparse
import subprocess
from pathlib import Path

from accuracy import require
from powers import bits, build

# A power is enclosed on a grid of multiples of 2^-128. One outward rounding in either direction per step. Positive f32 inputs on these ranges are exactly representable on this grid.
UNIT = 1 << 128
LIMIT = 32768


def fixed(word):
    exponent, tail = divmod(word, 1 << 23)
    require(23 <= exponent < 255, "unexpected magnitude")
    return (tail + (1 << 23)) << (exponent - 22)


def advance(bounds, beta):
    low, high = bounds
    return low * beta // UNIT, (high * beta + UNIT - 1) // UNIT


def midpoints(word):
    center = fixed(word)
    return (fixed(word - 1) + center) ** 2, (center + fixed(word + 1)) ** 2


def verify(first, second, words):
    # Compare positive squared quantities strictly between the two squared rounding midpoints. Equality would need a separate tie test.
    low, high = midpoints(words[0])
    lower = (UNIT - second[1]) * (4 * UNIT**3)
    upper = (UNIT - second[0]) * (4 * UNIT**3)
    scale = low * (UNIT - first[0]) ** 2 < lower
    scale &= upper < high * (UNIT - first[1]) ** 2
    low, high = midpoints(words[1])
    eps4 = 4 * fixed(bits(1e-5)) ** 2
    epsilon = low * UNIT < eps4 * (UNIT - second[1])
    epsilon &= eps4 * (UNIT - second[0]) < high * UNIT
    return scale, epsilon


def certify(records, limit=LIMIT):
    first = second = (UNIT, UNIT)
    b1, b2 = fixed(bits(0.9)), fixed(bits(0.999))
    counts = [0] * 4
    rows = range(1, limit + 1)
    for step, line in zip(rows, records, strict=True):
        n, *words = map(int, line.split())
        require(len(words) == 4 and step == n, "invalid step")
        first, second = advance(first, b1), advance(second, b2)
        a = verify(first, second, words[:2])
        b = verify(first, second, words[2:])
        require(all(b), f"uncertified wide result at {step}")
        for i, passed in enumerate(a + b):
            counts[i] += int(passed)
    # Both true powers decrease monotonically to zero. The reference rounds to (1, epsilon) throughout the half-line starting at limit.
    require(
        all(verify((0, first[1]), (0, second[1]), (bits(1.0), bits(1e-5)))),
        "unresolved tail",
    )
    print("steps", limit, "certified", *counts, "reference constant beyond", limit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("original", type=Path)
    cli.add_argument("wider", type=Path)
    args = cli.parse_args()
    worker = build(args.destination, args.original, args.wider)
    result = subprocess.run(
        [worker],
        input="".join(f"{i}\n" for i in range(1, LIMIT + 1)),
        text=True,
        capture_output=True,
        check=True,
    )
    (args.destination / "certified.txt").write_text(result.stdout)
    certify(result.stdout.splitlines())
