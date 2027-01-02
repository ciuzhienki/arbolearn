"""Verify both orders and all seeds before comparing complete solve times."""
# usage: python3 -BS assess.py A B [X86 ARM]

import argparse
import csv
import hashlib
import math
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import (
    CASES,
    HEADER,
    LAYOUTS,
    MAIN,
    N,
    RANK,
    check,
    intervals,
    require,
    sequence,
)

HASHES = (
    "4661c147cea16445570cdc94fa9100bca3703fe7a6e736e3f9e35e12f97cbac3",
    "198fbee8e6121ced6604a39ddd843312c2ee1bccacff4d48bad515c418a3f3b1",
)
CONTRASTS = ("dense", "screened", "prior", "repeat")
LIMIT = Fraction(11, 10)
PAIRS = 9


def jobs(keys):
    seen = set()
    for panel, material, expected in zip("ab", keys, HASHES, strict=True):
        data = material.read_bytes()
        require(
            len(data) == 32 and hashlib.sha256(data).hexdigest() == expected, "opening"
        )
        for i in range(N):
            seed = int.from_bytes(
                hashlib.sha256(data + f"repair/{i}".encode()).digest()[:8], "little"
            )
            require(seed not in seen, "repeated seed")
            seen.add(seed)
            yield panel, i, seed


def measurements(start, raw, repeats):
    require(len(raw) == 10 * PAIRS and min(raw) > 0, "incomplete clocks")
    pairs = []
    one = []
    latency = []
    for k in range(PAIRS):
        layout = LAYOUTS[(start + k) % len(LAYOUTS)]
        ns = raw[10 * k : 10 * k + 10]
        ratios, (dense, auto) = intervals(layout, ns)
        latency.append((dense / (4 * repeats), auto / (2 * repeats)))
        pairs.append(ratios)
        for arm, values in ((layout, ns[:5]), (layout[::-1], ns[5:])):
            fields = dict(zip(arm, values, strict=True))
            a, b, c, d, e = (fields[v] for v in "abcde")
            one.append(
                (Fraction(2 * b, a + e), Fraction(b, c), Fraction(b, d), Fraction(e, a))
            )
    return pairs, one, *map(median, zip(*latency, strict=True))


def read(path, order):
    digest = hashlib.sha256()
    cells = defaultdict(list)
    with path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", strict=True)
        require(reader.fieldnames == HEADER, "header")
        for panel, i, seed in order:
            start = i + (panel == "b")
            layout = LAYOUTS[start % len(LAYOUTS)]
            for index, case in enumerate(sequence(seed)):
                row = next(reader, None)
                require(
                    row and None not in row and None not in row.values(),
                    "missing fields",
                )
                require(
                    tuple(row[k] for k in HEADER[:5])
                    == (panel, str(i), str(seed), str(index), case)
                    and row["layout"] == layout,
                    "wrong schedule",
                )
                raw = list(map(int, row.pop("times").split(",")))
                digest.update(("\t".join(row.values()) + "\n").encode())
                repeats, work = check(row)
                if case in (
                    "descending",
                    "alternating",
                    "fresh",
                    "even",
                    "ties",
                    "offset",
                ):
                    require(work[2] == 0, "deterministic table inspected")
                cells[panel, case].append((*measurements(start, raw, repeats), work))
        require(next(reader, None) is None, "surplus data")
    return digest.hexdigest(), cells


def stats(samples):
    return sum(r >= LIMIT for r in samples), float(max(samples))


def report(path, cells, out):
    passed = True
    bad = 0
    for (panel, case), rows in sorted(cells.items()):
        require(len(rows) == N, "groups")
        dense, auto = [median(row[i] for row in rows) / 1000 for i in (2, 3)]
        base, edges, inspection, storage = zip(*(row[-1] for row in rows), strict=True)
        for col, contrast in enumerate(CONTRASTS):
            paired = [[v[col] for v in row[0]] for row in rows]
            groups = list(map(median, paired))
            ordered = sorted(groups)
            slow, worst = stats(ordered)
            both = stats([v for pair in paired for v in pair])
            single = stats([v[col] for row in rows for v in row[1]])
            low, high = ordered[RANK - 1], ordered[-RANK]
            blocks = [median(groups[i : i + 10]) for i in range(0, N, 10)]
            if contrast == "prior":
                bad += slow
            if contrast in ("prior", "dense"):
                passed &= high <= LIMIT
                if case in MAIN:
                    passed &= high < Fraction(9, 10) and max(blocks) < 1
            out.writerow(
                [
                    path.name,
                    panel,
                    case,
                    contrast,
                    *(f"{float(v):.8f}" for v in (median(groups), low, high, worst)),
                    slow,
                    both[0],
                    f"{both[1]:.8f}",
                    single[0],
                    f"{single[1]:.8f}",
                    ",".join(f"{float(v):.6f}" for v in blocks),
                    f"{dense:.4f}",
                    f"{auto:.4f}",
                    sum(base),
                    sum(edges),
                    sum(inspection),
                    max(storage),
                ]
            )
    passed &= 20 * bad < 2 * len(CASES) * N
    print(path.name, "prior slow", bad, "gate", passed, file=sys.stderr)
    return passed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("seeds", type=Path, nargs=2)
    cli.add_argument("records", type=Path, nargs="*")
    args = cli.parse_args()
    order = list(jobs(args.seeds))
    if not args.records:
        for item in order:
            print(*item)
        return
    risk = (
        2
        * 4
        * len(CONTRASTS)
        * len(CASES)
        * sum(math.comb(N, j) for j in range(RANK))
        / 2**N
    )
    require(risk < 0.05, "coverage")
    print("family risk", risk, file=sys.stderr)
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    out.writerow(
        "file panel case contrast median low high worst slow pairs pair_worst singles single_worst blocks dense_us auto_us dense_edges edges extra bytes".split()
    )
    digest = None
    for filename in args.records:
        received, cells = read(filename, order)
        require(digest in (None, received), "different outcomes on the two targets")
        digest = received
        print(filename.name, received, file=sys.stderr)
        report(filename, cells, out)


if __name__ == "__main__":
    main()
