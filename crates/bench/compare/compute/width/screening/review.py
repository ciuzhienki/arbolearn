"""Generate the locked jobs or compare fresh clocks and all deterministic outputs."""
# usage: python3 -BS review.py SALT_A SALT_B [CLOCK.tsv ...]

import argparse
import csv
import hashlib
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median

CASES = (
    "lake",
    "stock",
    "dispatch",
    "loose",
    "cycle",
    "early",
    "ties",
    "outlier",
    "two",
    "storage",
    "shuffled",
    "thin",
    "cutoff",
    "late",
    "offset",
    "variable",
)
LAYOUTS = ("abecd", "bcade", "cdbea", "decab", "eadbc")
COMMITMENTS = (
    "dbd202d0ea6ab8c5de7f1d536d1871856ffaa5978e763cbcacf2b9e07908ef9d",
    "b21e2455c3b4f27b58fbb84a796bcbbf504d3a632502be2628326f17de7ed4e5",
)
HEADER = [
    "panel",
    "index",
    "seed",
    "order",
    "case",
    "repeats",
    "layout",
    "observations",
    "states",
    "legal",
    "terms",
    "sweeps",
    "residual",
    "scores",
    "edges",
    "inspect",
    "reads",
    "values",
    "actions",
    "times",
]
COUNT = 40
RANK = 9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jobs(salts):
    seen = set()
    for panel, salt, key in zip("ab", salts, COMMITMENTS, strict=True):
        require(
            hashlib.sha256(salt.encode("ascii")).hexdigest() == key, "wrong panel key"
        )
        for index in range(COUNT):
            text = f"screening:v1:{panel}:{salt}:{index}"
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
            require(seed not in seen, "seed collision")
            seen.add(seed)
            yield panel, index, seed


def checks(row):
    states, legal, terms, sweeps = (
        int(row[k]) for k in ("states", "legal", "terms", "sweeps")
    )
    scores, edges, inspections, reads = (
        int(row[k]) for k in ("scores", "edges", "inspect", "reads")
    )
    dense = terms * (sweeps + 1)
    require(
        0 < legal <= terms
        and 0 < scores <= legal * (sweeps + 1)
        and scores <= edges <= dense,
        "work",
    )
    require(
        (inspections, reads) in ((0, 0), (legal, terms)) and 10 * reads <= dense,
        "inspection",
    )
    case = row["case"]
    if case in ("dispatch", "two", "thin", "early", "loose"):
        require(
            not reads and edges == dense and scores == legal * (sweeps + 1), "bypass"
        )
    else:
        require(reads == terms, "missing inspection")
    if case in ("late", "ties", "offset"):
        require(edges == dense, "unexpected skip")
    vs = row["values"].split(",")
    actions = row["actions"].split(",")
    require(len(vs) == len(actions) == states > 0, "state count")
    require(
        all(len(x) == 16 and f"{int(x, 16):016x}" == x for x in (*vs, row["residual"])),
        "value encoding",
    )
    require(all(x == "-" or x.isdecimal() for x in actions), "action encoding")
    expected = {
        "dispatch": 8,
        "thin": 8,
        "two": 16,
        "loose": 16,
        "cutoff": 16,
        "late": 16,
    }
    repeats = int(row["repeats"])
    require(repeats == expected.get(case, 1), "repeats")
    return dense, edges, reads, 48 * states if inspections else 0


def intervals(layout, times):
    clock = Counter()
    for mark, ns in zip(layout + layout[::-1], times, strict=True):
        require(ns > 0, "nonpositive elapsed interval")
        clock[mark] += ns
    a, b, c, d, e = (clock[k] for k in "abcde")
    return (Fraction(2 * b, a + e), Fraction(b, c), Fraction(b, d), Fraction(e, a)), (
        a + e,
        b,
    )


def read(path, salts):
    rows = defaultdict(list)
    digest = hashlib.sha256()
    with path.open(newline="") as stream:
        source = csv.DictReader(stream, delimiter="\t", strict=True)
        require(source.fieldnames == HEADER, "unexpected header")
        for panel, index, seed in jobs(salts):
            remaining = set(CASES)
            layout = LAYOUTS[(index + (panel == "b")) % len(LAYOUTS)]
            for order in range(len(CASES)):
                row = next(source, None)
                require(
                    row is not None and None not in row and None not in row.values(),
                    "missing or malformed row",
                )
                case = row["case"]
                require(case in remaining, "case duplicated or absent")
                remaining.remove(case)
                require(
                    (
                        row["panel"],
                        int(row["index"]),
                        int(row["seed"]),
                        int(row["order"]),
                        row["layout"],
                    )
                    == (panel, index, seed, order, layout),
                    "wrong schedule",
                )
                ns = tuple(map(int, row.pop("times").split(",")))
                digest.update(("\t".join(row.values()) + "\n").encode())
                work = checks(row)
                ratios, (a, b) = intervals(layout, ns)
                repeats = int(row["repeats"])
                rows[panel, case].append(
                    (ratios, work, a / (4 * repeats), b / (2 * repeats))
                )
        require(next(source, None) is None, "surplus clocks")
    return digest.hexdigest(), rows


def bounds(data):
    require(len(data) == COUNT, "panel size")
    sorted_data = sorted(data)
    return median(sorted_data), sorted_data[RANK - 1], sorted_data[-RANK]


def family_error():
    return (
        2
        * 2
        * 2
        * len(CASES)
        * 4
        * sum(math.comb(COUNT, i) for i in range(RANK))
        / 2**COUNT
    )


def summary(name, rows):
    for (panel, case), data in sorted(rows.items()):
        dense, edges, reads, memory = zip(*(r[1] for r in data), strict=True)
        a, b = (median(r[i] for r in data) for i in (2, 3))
        for offset, contrast in enumerate(("dense", "forced", "global", "repeat")):
            sample = [r[0][offset] for r in data]
            m, lo, hi = map(float, bounds(sample))
            blocks = [
                float(median(sample[i : i + 10])) for i in range(0, len(sample), 10)
            ]
            yield (
                name,
                panel,
                case,
                contrast,
                f"{m:.6f}",
                f"{lo:.6f}",
                f"{hi:.6f}",
                sum(r >= Fraction(11, 10) for r in sample),
                f"{float(max(sample)):.6f}",
                ",".join(f"{x:.6f}" for x in blocks),
                f"{a / 1000:.3f}",
                f"{b / 1000:.3f}",
                sum(dense),
                sum(edges),
                sum(reads),
                max(memory),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("salts", nargs=2)
    parser.add_argument("records", type=Path, nargs="*")
    args = parser.parse_args()
    if not args.records:
        for triple in jobs(args.salts):
            print(*triple)
        return

    require(family_error() < 0.05, "incorrect simultaneous coverage")
    reference = None
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "file",
            "panel",
            "case",
            "contrast",
            "median",
            "lower",
            "upper",
            "slow",
            "worst",
            "blocks",
            "dense_us",
            "screened_us",
            "dense_reads",
            "scored_reads",
            "inspection_reads",
            "bytes",
        ]
    )
    for path in args.records:
        fingerprint, rows = read(path, args.salts)
        print(path.name, fingerprint, file=sys.stderr)
        require(reference in (None, fingerprint), "different non-clock fields")
        reference = fingerprint
        writer.writerows(summary(path.name, rows))


if __name__ == "__main__":
    main()
