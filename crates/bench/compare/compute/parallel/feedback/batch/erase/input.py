"""Source commitments, independent cases and high-precision reference answers."""
# usage: python3 -BS input.py pilot|audit DEST

import argparse
import hashlib
import math
import random
import re
import struct
from itertools import permutations
from pathlib import Path

from estimate import combine, update
from oracle import cases, require

HERE = Path(__file__).resolve().parent
MAX = (1 << 64) - 1


def key(base, stage):
    raw = (base / (stage + ".seed")).read_bytes()
    value = hashlib.sha256(raw).hexdigest()
    want = re.findall(
        rf"\| {stage} \| `([0-9a-f]{{64}})` \|", (HERE / "numeric.md").read_text()
    )
    require(len(raw) == 32 and [value] == want, stage)
    return raw


def seed(material, tag):
    return int.from_bytes(
        hashlib.sha256(material + tag.encode("ascii")).digest()[:8], "big"
    )


def grid():
    for c, k, lo, hi, m, x in cases():
        alive = [i for i, p in enumerate(c) if p]
        for n in range(1, len(alive) + 1):
            if lo == hi and n > k:
                continue
            for order in permutations(alive, n):
                yield k, sum(c), lo, hi, [(c[i], m[i], x[i]) for i in order]


def generate(index, n, k, material, attempt=0):
    rng = random.Random(seed(material, f"accuracy/{index}/{n}/{k}/{attempt}"))
    mode = (index // 40 + index // 8 + index % 8 + attempt) % 5
    if mode == 0:
        lo, hi = 1, 256
        c = [rng.randrange(1, 9)] * n
    elif mode == 1:
        lo, hi = 2**24, 7 * 2**24
        c = [
            rng.randrange(1, 2**32) if i % 3 else rng.randrange(1, 64) for i in range(n)
        ]
    elif mode == 2:
        lo, hi = MAX - 2, MAX
        c = [rng.randrange(1, 2**46) for _ in range(n)]
    elif mode == 3:
        lo, hi = 1, MAX
        c = [1] * n
        c[rng.randrange(n)] = MAX - n
    else:
        lo, hi = 127, 128
        c = [1 << rng.randrange(43) for _ in range(n)]
    total = sum(c)
    if mode != 3 and rng.randrange(2):
        total += rng.randrange(1, 2**32)

    def score():
        return rng.choice((lo, hi, rng.randint(lo, hi)))

    rows = [(v, score(), score()) for v in c]
    return k, total, lo, hi, rows


def records(stage, material):
    if stage == "audit":
        for job in grid():
            yield "grid", job
    seen = set()
    for index in range(128 if stage == "pilot" else 320):
        n = (1, 2, 3, 5, 8, 12, 16, 24)[index % 8]
        k = (2, 3, 4, 6, 8)[(index // 8) % 5]
        for attempt in range(32):
            job = generate(index, n, k, material, attempt)
            identity = (*job[:4], tuple(job[-1]))
            if identity not in seen:
                seen.add(identity)
                yield "rare", job
                break
        else:
            raise RuntimeError("duplicate cases")
    for n in (32, 64, 128, 256, 512):
        for k in (2, 3, 4, 6, 8):
            for i in range(5):
                yield "large", generate(40 * n + 8 * i, n, k, material)


def exact(job):
    k, total, lo, hi, rows = job
    c, m, x = map(dict, (enumerate(v) for v in zip(*rows, strict=True)))
    p, w = combine(total, c, k, lo, hi, list(c), m, x)
    require(p > 0 and sum(w.values()) == k * (k - 1), "reference mass")
    values = update(k, w, m, x)
    return [float(values[i]) for i in c]


def write(stage, folder):
    material = key(folder.parent, stage)
    folder.mkdir()
    n = 0
    counts = {}
    with (
        (folder / "jobs").open("x") as inputs,
        (folder / "answers").open("xb") as expected,
    ):
        for name, job in records(stage, material):
            k, total, lo, hi, rows = job
            require(total * hi < 2**128, "integer bounds")
            print(
                len(rows),
                k,
                total,
                lo,
                hi,
                *(z for row in rows for z in row),
                file=inputs,
            )
            if name == "large":
                values = [math.nan] * len(rows)
            else:
                values = exact(job)
            expected.write(struct.pack(f"<{len(rows)}d", *values))
            counts[name] = counts.get(name, 0) + 1
            n += len(rows)
            if sum(counts.values()) % 1000 == 0:
                print(name, counts[name], n, flush=True)
    print(counts, n)
    for name in ("jobs", "answers"):
        print(name, hashlib.sha256((folder / name).read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("pilot", "audit"))
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    write(args.stage, args.folder)
