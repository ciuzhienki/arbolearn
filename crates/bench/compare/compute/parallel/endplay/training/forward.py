"""Check both output heads on the first two dev-a boards with Python 3.11 or later.

Run `python3 -BS forward.py INPUT SCORES.tsv [MORE.tsv ...]` with the archived inputs and two X rows per score file. The independent reference uses direct spatial products and binary64 sums. It compares all raw logits, including illegal moves and pass, and the mover's scalar value before any sign change.

The absolute threshold follows `prepared_filters_match_convolution_on_partial_tiles_and_multiple_batches` in the Burn residual tests. These include two rows of the same board size, width, and block count. This is an agreement check for two examples. It gives no universal bound on rounding error.
"""

import argparse
import math
import struct
import sys
from operator import mul
from pathlib import Path

if __package__:
    from . import source
else:
    import source

require = source.require
LIMIT = 2e-5
OUTPUT = struct.Struct("<66f")


def parameters(raw):
    """Read five kernels in output, input, row, column order, then two matrices."""
    require(len(raw) == 1_675_776, "unexpected checkpoint size")
    weights = struct.unpack("<418944f", raw)
    require(all(map(math.isfinite, weights)), "invalid coefficient")
    kernels = []
    start = 0
    for channels in (2, 64, 64, 64, 64):
        step = 9 * channels
        stop = start + 64 * step
        kernels.append([weights[i : i + step] for i in range(start, stop, step)])
        start = stop
    # Each feature has 65 consecutive policy weights. All value weights follow.
    stop = start + 4096 * 65
    policy = [weights[start + a : stop : 65] for a in range(65)]
    value = weights[stop:]
    require(len(value) == 4096, "unexpected head dimensions")
    return kernels, policy, value


def encode(own, opponent):
    require(
        0 <= own < 1 << 64 and 0 <= opponent < 1 << 64 and not own & opponent,
        "invalid occupancy",
    )
    return [float((bits >> i) & 1) for i in range(64) for bits in (own, opponent)]


def dot(x, w):
    require(len(x) == len(w), "dot product dimensions")
    return math.fsum(map(mul, x, w))


def correlate(grid, channels, kernels):
    """Apply 3 by 3 kernels in stored order with one square of zero padding."""
    out = []
    for row in range(8):
        for col in range(8):
            patch = [
                grid[(8 * y + x) * channels + c] if 0 <= x < 8 and 0 <= y < 8 else 0.0
                for c in range(channels)
                for y in range(row - 1, row + 2)
                for x in range(col - 1, col + 2)
            ]
            out.extend(dot(patch, kernel) for kernel in kernels)
    return out


def predict(model, own, opponent):
    kernels, policy, value = model
    stem = correlate(encode(own, opponent), 2, kernels[0])
    grid = [max(x, 0.0) for x in stem]
    for first, second in ((1, 2), (3, 4)):
        hidden = [max(x, 0.0) for x in correlate(grid, 64, kernels[first])]
        residual = correlate(hidden, 64, kernels[second])
        grid = [max(x + 0.5 * y, 0.0) for x, y in zip(grid, residual, strict=True)]
    logits = [dot(grid, column) for column in policy]
    return (*logits, math.tanh(dot(grid, value)))


def reference(inputs):
    def read(name):
        return source.checked((inputs / name).read_bytes(), source.FILES[name], name)

    model = parameters(read("final.f32"))
    rows = read("development.txt").splitlines()
    require(len(rows) == 256, "development count")
    return [predict(model, *map(int, row.split()[:2])) for row in rows[:2]]


def decode(raw):
    lines = raw.decode("ascii").splitlines()
    require(len(lines) == 2, "expected exactly two X rows")
    results = []
    for i, line in enumerate(lines):
        fields = line.split("\t")
        require(
            len(fields) == 69
            and fields[0] == "X"
            and fields[1]
            and fields[2] == str(i),
            "expected one ordered row per development root",
        )
        if i == 0:
            identity = fields[1]
        require(fields[1] == identity, "mixed query identifiers")
        # Restore the binary32 value represented by Rust's shortest decimal.
        row = OUTPUT.unpack(OUTPUT.pack(*map(float, fields[3:])))
        require(all(map(math.isfinite, row)) and abs(row[-1]) <= 1, "invalid output")
        results.append(row)
    return results


def errors(expected, observed):
    require(len(expected) == len(observed) == 2, "expected two predictions")
    logits = value = 0.0
    for left, right in zip(expected, observed, strict=True):
        diff = [abs(x - y) for x, y in zip(left, right, strict=True)]
        require(len(diff) == 66 and all(map(math.isfinite, diff)), "invalid comparison")
        logits = max(logits, *diff[:65])
        value = max(value, diff[65])
    return logits, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("scores", nargs="+", type=Path)
    args = parser.parse_args()
    expected = reference(args.input)
    for path in args.scores:
        logits, value = errors(expected, decode(path.read_bytes()))
        peak = max(logits, value)
        print(
            f"{path.name} roots=2 outputs=132 max_abs={peak:.12g} logits={logits:.12g} value={value:.12g}"
        )
        require(peak < LIMIT, f"{path.name} maximum error must be below {LIMIT}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, OverflowError, struct.error) as exc:
        sys.exit(f"Network check failed: {exc}")
