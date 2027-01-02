"""Generate fresh fit_softmax inputs and the Rust const-generic dispatch table."""

import argparse
import csv
import math
import random
import struct
import sys
from pathlib import Path

FAILURES = (7, 25, 62, 68)


def read(name):
    with Path(__file__).with_name(name).open(newline="") as f:
        return list(csv.DictReader(f))


def fold(values):
    total = 0.0
    for x in values:
        total += x
    return total


def car(rng, n, d):
    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    x, v = -0.6 + 0.2 * rng.random(), 0.0
    for _ in range(n):
        a, b = f32(x), f32(v)
        yield [1.0, a, b, a * a, a * b, b * b][:d], [-100 * b, 0.18, 100 * b]
        action = rng.randrange(3) if rng.random() < 0.18 else (2 if v >= 0 else 0)
        v = min(0.07, max(-0.07, v + (action - 1) * 0.001 - 0.0025 * math.cos(3 * x)))
        x = min(0.6, max(-1.2, x + v))
        if x == -1.2 and v < 0:
            v = 0.0
        if x >= 0.5 and v >= 0:
            x, v = -0.6 + 0.2 * rng.random(), 0.0


def stress(kind, rng, n, d, k):
    features = [[1.0] + [rng.gauss(0, 1) for _ in range(d - 1)] for _ in range(n)]
    for i, x in enumerate(features):
        if kind == "collinear":
            x[-1] = x[2] + x[3]
        elif kind == "zero":
            features[i] = [0.0] * d
        elif kind == "duplicated":
            features[i] = x[:4] * 2 + [1.0]
        elif kind == "sparse":
            features[i] = [1.0] + [v * (rng.random() < 0.2) for v in x[1:]]
        elif kind == "badscale":
            x[1] *= 1e3
    for x in features:
        logits = [rng.gauss(0, 1) for _ in range(k)]
        if kind in ("ties", "uniform"):
            logits = [0.0] * k
        elif kind == "absent":
            logits[-1] = -999.0
        yield x, logits


def scores(row):
    n, d, k = (int(row[key]) for key in ("rows", "N", "K"))
    seed, kind = int(row["seed"]), row["kind"]
    rng = random.Random(seed)
    if kind == "car":
        yield from car(rng, n, d)
        return
    if kind.startswith("stress-"):
        yield from stress(kind[7:], rng, n, d, k)
        return
    if kind == "compact":

        def z(i, j):
            return ((i + 1) * (j + 1) * (i + 2 * j + seed) % 61 - 30) / 16.0

        features = [
            [1.0] + [(z(i, j) + z(i, 0)) * (1 << j) / 4 for j in range(1, d)]
            for i in range(n)
        ]
        weights = [[z(n + c, j) for j in range(d)] for c in range(k)]
        add = fold
    else:
        if kind not in {"plain", "scale", "wide"}:
            raise ValueError(kind)
        features = []
        for _ in range(n):
            a = [rng.gauss(0, 1) for _ in range(d - 1)]
            if kind == "plain":
                x = a
            else:
                base = [v + 0.8 * a[0] for v in a]
                scales = [
                    3.0 ** (j - 1) if kind == "wide" else 2.0 ** (j % 4 - 1)
                    for j in range(d - 1)
                ]
                x = [v * s for v, s in zip(base, scales)]
            features.append([1.0] + x)
        weights = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(k)]
        add = math.fsum
    for x in features:
        yield x, [add(a * b for a, b in zip(x, w, strict=True)) for w in weights]


def samples(row):
    for x, s in scores(row):
        if row["label"] == "hard":
            t = [0.0] * len(s)
            t[s.index(max(s))] = 1.0
        else:
            peak = max(s)
            e = [math.exp(v - peak) for v in s]
            z = fold(e) if row["kind"] == "compact" else math.fsum(e)
            t = [v / z for v in e]
        yield x, t


def inputs(cases, out):
    for row in cases:
        print(*(row[key] for key in ("case", "rows", "N", "K", "penalty")), file=out)
        for x, t in samples(row):
            print(*x, *t, file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--four", action="store_true", help="only the PR+ failures")
    parser.add_argument("--dispatch", action="store_true", help="emit dispatch.rs")
    args = parser.parse_args()
    cases = [
        r for r in read("cases.csv") if not args.four or int(r["case"]) in FAILURES
    ]
    if args.dispatch:
        print("match (d, k) {")
        for d, k in sorted({(int(r["N"]), int(r["K"])) for r in cases}):
            print(f"    ({d}, {k}) => run::<{d}, {k}>(id, n, lam, &mut words, reps),")
        print('    _ => panic!("unknown shape"),\n}')
    else:
        inputs(cases, sys.stdout)


if __name__ == "__main__":
    main()
