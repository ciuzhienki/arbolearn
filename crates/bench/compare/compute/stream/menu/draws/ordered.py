"""Use identical random indices and ordered additions on both verification paths."""

import math
import operator
import random
import struct
import subprocess
import tempfile
from array import array
from functools import reduce
from pathlib import Path


def schedule(seed, n, draws):
    rng = random.Random(seed)
    for _ in range(draws):
        yield rng.choices(range(n), k=n)


def validate(vectors, draws, order):
    n = len(vectors[0]) if vectors else 0
    if not (
        2 <= n <= 1024
        and 1 <= len(vectors) <= 108
        and 2 <= draws <= 200000
        and 1 <= order <= draws // 2
    ):
        raise ValueError("invalid bootstrap dimensions")
    if any(len(row) != n or not all(map(math.isfinite, row)) for row in vectors):
        raise ValueError("invalid bootstrap inputs")
    return n


def python(vectors, seed, draws, order):
    n = validate(vectors, draws, order)
    values = [array("d") for _ in vectors]
    for row in schedule(seed, n, draws):
        select = operator.itemgetter(*row)
        for dest, sample in zip(values, vectors, strict=True):
            total = reduce(operator.add, select(sample), 0.0)
            if not math.isfinite(total):
                raise ValueError("unbounded draw")
            dest.append(total / n)
    return [(x[order - 1], x[-order]) for x in map(sorted, values)]


def rust(vectors, seed, draws, order):
    n, count = validate(vectors, draws, order), len(vectors)
    with tempfile.TemporaryDirectory() as root:
        binary = Path(root) / "ordered"
        source = Path(__file__).with_suffix(".rs")
        subprocess.run(
            ["rustc", "--edition=2024", "-O", source, "-o", binary], check=True
        )
        with subprocess.Popen(
            [binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as p:
            p.stdin.write(struct.pack("<4I", n, count, draws, order))
            matrix = struct.Struct(f"<{count}d")
            for row in zip(*vectors, strict=True):
                p.stdin.write(matrix.pack(*row))
            indices = struct.Struct(f"<{n}H")
            for row in schedule(seed, n, draws):
                p.stdin.write(indices.pack(*row))
            p.stdin.close()
            output = p.stdout.read()
            if p.wait() != 0 or len(output) != 16 * count:
                raise ValueError("bootstrap worker failed")
            return list(struct.iter_unpack("<2d", output))
