"""Emit the committed schedule, or verify and summarize solver receipts."""
# usage: python3 -BS evaluate.py FIRST SECOND [CLOCK ...]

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
sys.path.insert(0, str(HERE.parents[2] / "parallel/feedback/batch/coupled"))
from interpret import Stream
from review import CASES as OLD
from review import HEADER, LAYOUTS, intervals, require

CASES = (
    *OLD,
    "queue",
    "overhaul",
    "fresh",
    "even",
    "alternating",
    "descending",
    "narrow",
    "sparse",
)
MAIN = ("queue", "overhaul", "stock", "cycle")
HASHES = (
    "ce9b7416700476bffdc8c12fa05d12426cc4037781363c35f263227afa295c77",
    "407ca145fd8791dd3a10c17e6f7c618f6c2dd9135f29d8bbb898d259b7b093f7",
)
N, RANK = 50, 12


def jobs(salts):
    seen = set()
    for part, digest, salt in zip("ab", HASHES, salts, strict=True):
        content = salt.read_bytes()
        require(hashlib.sha256(content).hexdigest() == digest, "seed commitment")
        for j in range(N):
            block = hashlib.sha256(content + f"default/{j}".encode()).digest()
            seed = int.from_bytes(block[:8], "little")
            require(seed not in seen, "collision")
            seen.add(seed)
            yield part, j, seed


def sequence(seed):
    stream = Stream(seed)
    cases = list(CASES)
    for i in reversed(range(1, len(cases))):
        j = stream.rank(i + 1)
        cases[i], cases[j] = cases[j], cases[i]
    return cases


def check(row):
    case = row["case"]
    n, m, k, s, actions, edges, inspected, extra = (
        int(row[z])
        for z in (
            "states",
            "legal",
            "terms",
            "sweeps",
            "scores",
            "edges",
            "inspect",
            "reads",
        )
    )
    total = k * (s + 1)
    require(
        0 < m <= k and 0 < actions <= m * (s + 1) and actions <= edges <= total,
        "outcome count",
    )
    require(
        (inspected, extra) in ((0, 0), (m, k)) and 10 * extra <= k * s,
        "inspection budget",
    )
    if case in ("loose", "early", "late", "dispatch", "two", "cutoff", "thin"):
        require(extra == 0, "unnecessary inspection")
    if case in MAIN:
        require(extra == k, "missing main inspection")
    if not extra or case in ("descending", "ties", "offset"):
        require(actions == m * (s + 1) and edges == total, "unexpected saving")
    values = row["values"].split(",")
    moves = row["actions"].split(",")
    require(len(values) == len(moves) == n > 0, "shape")
    for value in [*values, row["residual"]]:
        bits = int(value, 16)
        require(
            value == f"{bits:016x}"
            and 0 <= bits < 2**64
            and (bits >> 52) & 2047 != 2047,
            "score",
        )
    require(all(k == "-" or k.isdecimal() for k in moves), "choices")
    repeats = (
        8
        if case in ("dispatch", "thin", "fresh", "even")
        else 16
        if case in ("loose", "two", "late", "cutoff")
        else 1
    )
    require(int(row["repeats"]) == repeats, "repeats")
    return repeats, (total, edges, extra, 48 * n if extra else 0)


def read(path, schedule):
    digest = hashlib.sha256()
    observations = defaultdict(list)
    with path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", strict=True)
        require(reader.fieldnames == HEADER, "header")
        for panel, j, seed in schedule:
            layout = LAYOUTS[(j + (panel == "b")) % len(LAYOUTS)]
            for order, case in enumerate(sequence(seed)):
                row = next(reader, None)
                require(
                    row and None not in row and None not in row.values(),
                    "broken record",
                )
                require(
                    tuple(
                        row[k]
                        for k in ("panel", "index", "seed", "order", "case", "layout")
                    )
                    == (panel, str(j), str(seed), str(order), case, layout),
                    "assignment",
                )
                ns = tuple(map(int, row.pop("times").split(",")))
                digest.update(("\t".join(row.values()) + "\n").encode())
                repeats, work = check(row)
                rates, (dense, auto) = intervals(layout, ns)
                observations[panel, case].append(
                    (rates, work, dense / (4 * repeats), auto / (2 * repeats))
                )
        require(next(reader, None) is None, "extra records")
    return digest.hexdigest(), observations


def report(path, observations, writer):
    verdict = True
    slow = 0
    for (panel, case), group in sorted(observations.items()):
        require(len(group) == N, "groups")
        costs = [median(r[i] for r in group) / 1000 for i in (2, 3)]
        dense, edges, extra, memory = zip(*(r[1] for r in group), strict=True)
        for index, name in enumerate(("dense", "screened", "prior", "repeat")):
            samples = [row[0][index] for row in group]
            ordered = sorted(samples)
            low, high = ordered[RANK - 1], ordered[-RANK]
            blocks = [median(samples[i : i + 10]) for i in range(0, N, 10)]
            events = sum(v >= Fraction(11, 10) for v in ordered)
            if name == "prior":
                slow += events
            if name in ("dense", "prior"):
                verdict &= high <= Fraction(11, 10)
                if case in MAIN:
                    verdict &= high < Fraction(9, 10) and max(blocks) < 1
            writer.writerow(
                [
                    path.name,
                    panel,
                    case,
                    name,
                    *(
                        f"{float(v):.8f}"
                        for v in (median(ordered), low, high, max(ordered))
                    ),
                    events,
                    ",".join(f"{float(b):.6f}" for b in blocks),
                    *(f"{v:.4f}" for v in costs),
                    sum(dense),
                    sum(edges),
                    sum(extra),
                    max(memory),
                ]
            )
    verdict &= 20 * slow < N * len(CASES) * 2
    print(path.name, "prior slow", slow, "speed gate", verdict, file=sys.stderr)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("seeds", nargs=2, type=Path)
    cli.add_argument("records", nargs="*", type=Path)
    options = cli.parse_args()
    schedule = list(jobs(options.seeds))
    if not options.records:
        for job in schedule:
            print(*job)
        return
    risk = 2 * 4 * 4 * len(CASES) * sum(math.comb(N, j) for j in range(RANK)) / 2**N
    require(risk < 0.05, "coverage")
    print("family error", risk, file=sys.stderr)
    reference = None
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "file",
            "panel",
            "case",
            "contrast",
            "median",
            "low",
            "high",
            "worst",
            "slow",
            "blocks",
            "dense_us",
            "auto_us",
            "dense_edges",
            "edges",
            "extra",
            "bytes",
        ]
    )
    for path in options.records:
        digest, data = read(path, schedule)
        print(path.name, digest, file=sys.stderr)
        require(reference in (None, digest), "machines disagree")
        reference = digest
        report(path, data, writer)


if __name__ == "__main__":
    main()
