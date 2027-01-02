"""Prepare the exact interpreter stream and compare its binary replies."""
# usage: python3 -BS streams.py DIR [--check OUTPUT]

import argparse
import hashlib
import struct
import sys
from collections import Counter
from itertools import chain
from pathlib import Path

from interpret import MASK, Stream, plan, replies, resolve
from joint import check, extra

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import examples


def large():
    for n, k, lo, hi in (
        (16, 8192, 1, 2),
        (256, 8193, 1, 127),
        (2049, 511, 1, 4096),
        (65536, 512, 1, 128),
        (64, 4096, MASK - 3, MASK),
        (32, 8193, 1, MASK),
    ):
        c = [0 if i % 19 == 5 else 1 + (i * 293) % 31 for i in range(n)]
        if n == 2049:
            c[n // 2] = 131072
        width = hi - lo + 1
        m = [lo + ((i + 1) * 6151) % width for i in range(n)]
        x = [hi - (i * 19) % width for i in range(n)]
        if hi == MASK and lo == 1:
            m = [[1, MASK, 7, MASK - 2][i % 4] for i in range(n)]
            x = [[MASK, MASK - 1, 9, 1][i % 4] for i in range(n)]
        yield c, k, lo, hi, m, x
    # One more count would make the planner's integer upper bound overflow.
    yield (MASK, 1, 1), 4097, 1, MASK, (1, MASK, 2), (MASK, 1, MASK - 1)
    yield (MASK, MASK, 2), 2048, 1, 16, (1, 5, 16), (1, 6, 15)


def jobs():
    for case in chain(examples(), extra()):
        for seed in range(16):
            yield seed, case
    for case in large():
        for seed in range(4):
            yield seed + 1000, case


def reply(seed, case, counts):
    rng = Stream(seed)
    paid, terminal, limits = plan(case, rng)
    row = [len(paid), *paid, *rng.state]
    pairs = resolve(case, paid, terminal, limits, rng)
    row.extend(chain.from_iterable(pairs))
    row.extend(rng.state)
    updates = list(replies(case, paid, pairs, rng))
    row.append(len(updates))
    for words, error, true_error in updates:
        i, j, _ = words
        check(i != j and 0 <= min(i, j) <= max(i, j) < len(paid), "bad sign pair")
        check(error <= 6e-16, (seed, case[:4], "magnitude", error))
        counts["max relative error"] = max(counts["max relative error"], error)
        counts["max vs exact"] = max(counts["max vs exact"], true_error)
        row.extend(words)
    row.extend(rng.state)
    counts["requests"] += 1
    counts["slots"] += len(paid)
    counts["lists"] += len(pairs)
    counts["unequal winners"] += sum(i != j for i, j in pairs)
    counts["active edges"] += len(updates)
    counts["maximum D"] = max(counts["maximum D"], len(paid))
    return struct.pack(f"<{len(row)}Q", *row)


def prepare(path):
    path.mkdir(parents=True)
    counts = Counter()
    with (path / "jobs").open("w") as source, (path / "expected").open("wb") as output:
        for seed, case in jobs():
            c, k, lo, hi, m, x = case
            source.write(
                " ".join(map(str, (seed, k, lo, hi, len(c), *c, *m, *x))) + "\n"
            )
            output.write(reply(seed, case, counts))
    for key, v in counts.items():
        print(key, v)
    for name in ("jobs", "expected"):
        print(name, hashlib.sha256((path / name).read_bytes()).hexdigest())


def compare(root, path):
    with (root / "expected").open("rb") as ref, path.open("rb") as other:
        for pos, (seed, case) in enumerate(jobs()):
            d = int.from_bytes(ref.read(8), "little")
            ref.seek((d + 2 * case[1] + 8) * 8, 1)
            edges = int.from_bytes(ref.read(8), "little")
            stop = ref.tell() + (edges * 3 + 4) * 8
            start = other.tell()
            check(stop > start, "bad reference")
            ref.seek(start)
            expected = ref.read(stop - start)
            observed = other.read(stop - start)
            check(len(expected) == len(observed) == stop - start, ("length", pos, seed))
            if expected != observed:
                offset = next(
                    j // 8
                    for j, (a, b) in enumerate(zip(expected, observed, strict=True))
                    if a != b
                )
                raise ValueError(
                    ("mismatch", pos, seed, len(case[0]), case[1:], offset)
                )
        check(not ref.read(1) and not other.read(1), "extra reply")
    print("Matched", pos + 1, "requests", stop, "bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--check", type=Path)
    args = cli.parse_args()
    if args.check is not None:
        compare(args.directory, args.check)
    else:
        prepare(args.directory)
