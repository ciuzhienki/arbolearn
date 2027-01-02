# usage: python3 -BS worker.py ROOTS RECORDS [--workers 4]
"""Buy paired observations and emit fitted coefficients without any policy scores."""

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import re
import resource
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, localcontext
from fractions import Fraction as F
from pathlib import Path

TASKS = ("recovery", "throughput", "buffer", "series")
LAYOUTS = ((0, 1, 2, 6, 8), (0, 2, 6, 7, 8))
READS = (
    ("I", 3),
    ("I", 4),
    ("I", 18),
    ("I", 24),
    ("B", 3),
    ("B", 18),
    ("D", 3),
    ("D", 18),
)
COUNT = 80


def check(ok, text):
    if not ok:
        raise ValueError(text)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def draw(prefix, role):
    source = hashlib.shake_256(f"{prefix}/{role}".encode("ascii"))
    words = source.digest(256)
    pos = 0

    def below(n):
        nonlocal words, pos
        top = (1 << 64) // n * n
        while True:
            if pos == len(words):
                words = source.digest(pos * 2)
            x = struct.unpack_from("<Q", words, pos)[0]
            pos += 8
            if x < top:
                return x % n

    return below


def features(layout):
    return [
        (1.0, x, s, t, x * s, x * t)
        for j in layout
        for x in [j / 4 - 1.0]
        for t in (-1.0, 0.0, 1.0)
        for s in (-1.0, 1.0)
    ]


class Gram:
    """Adjugate and determinant of 16 I plus the outer products of 4z."""

    def __init__(self):
        self.adj = [[16**5 * int(i == j) for j in range(6)] for i in range(6)]
        self.det = 16**6
        self.count = 0

    def project(self, u):
        v = [sum(a * b for a, b in zip(row, u, strict=True)) for row in self.adj]
        return self.det + sum(a * b for a, b in zip(u, v, strict=True)), v

    def update(self, d, v):
        for i, row in enumerate(self.adj):
            for j, x in enumerate(row):
                row[j], rem = divmod(d * x - v[i] * v[j], self.det)
                check(rem == 0, "inexact determinant")
        self.det = d
        self.count += 1


def design(layout, clocks=None):
    start = time.perf_counter_ns()
    z = [tuple(int(4 * v) for v in row) for row in features(layout)]
    r, p = Gram(), Gram()
    order = []
    for _ in range(180):
        best = 0
        for j, u in enumerate(z):
            a = r.project(u)
            b = p.project(u) if j % 6 < 4 else (p.det, None)
            score = a[0] * b[0]
            if score > best:
                choice = j, a, b
                best = score
        k, a, b = choice
        order.append(k)
        r.update(*a)
        if b[1] is not None:
            p.update(*b)
        if clocks is not None and len(order) in (30, 180):
            clocks.append(time.perf_counter_ns() - start)
    return order, [r.count, p.count, r.det, p.det]


def requests(prefix, order):
    """Fix every count before the simulator supplies a single observation."""
    counts = {(m, b): [0] * 90 for m, b in READS}
    permutations = {b: [0] * 90 for b in (3, 18)}
    for j in range(30):
        take = draw(prefix, f"action/{j}")
        row = [0] * 3
        for k in range(1, 25):
            row[take(3)] += 1
            if ("I", k) in counts:
                counts["I", k][3 * j : 3 * j + 3] = row
        shuffle = draw(prefix, f"perm/{j}")
        visits = [0] * 3
        for k in range(1, 7):
            actions = [0, 1, 2]
            for i in (2, 1):
                pick = shuffle(i + 1)
                actions[i], actions[pick] = actions[pick], actions[i]
            for a in actions:
                visits[a] += 1
            if k in (1, 6):
                counts["B", 3 * k][3 * j : 3 * j + 3] = [k] * 3
                permutations[3 * k][3 * j : 3 * j + 3] = visits
    for k in (3, 18):
        for j in order[: 10 * k]:
            for a in range(3):
                counts["D", k][3 * j + a] += 1
        check(permutations[k] == counts["B", k], "permutation")
    check(all(sum(v) == 30 * b for (_, b), v in counts.items()), "request count")
    return counts, permutations


def law(task, anchor, h, a):
    s = h % 2
    t = h // 2
    x = F(anchor, 8)
    if task == "recovery":
        p = 1 - (1 - F(50 + 35 * s, 100) / (1 + 2 * x * x)) * F(3, 5) ** a
        lo, hi = -18 * a, 100 - 18 * a
    elif task == "buffer":
        p = (6 + 12 * s, 8 + 68 * s + 12 * x, 55 + 15 * s + 25 * x)[a] * F(1, 100)
        lo = hi = (s * (12 + 18 * t) - 24 * (1 - s), 2 * s, -9 - 10 * s)[a]
    else:
        check(task in ("throughput", "series"), "unknown task")
        p = F(60 + 30 * s, 100) / (1 + x) ** a
        if task == "series":
            p *= p
        hi = 16 * a - 6 * (a == 2) + 20 * s
        lo = hi - 25 * (1 + t)
    return p.numerator, p.denominator, lo, hi


def bank(task, layout, prefix, needed):
    result = []
    for k, n in enumerate(needed):
        j, a = divmod(k, 3)
        num, den, low, high = law(task, layout[j // 6], j % 6, a)
        take = draw(prefix, f"draw/{j}/{a}")
        path = [(0, 0, 0)]
        y = 0
        for i in range(1, n + 1):
            y += take(den) < num
            path.append((i, low * i + (high - low) * y, y if j % 6 < 4 else 0))
        result.append(path)
    return result


def solve(matrix, rhs):
    f = [[0.0] * 6 for _ in range(6)]
    for i, row in enumerate(f):
        for j in range(i + 1):
            v = matrix[i][j] - sum(row[k] * f[j][k] for k in range(j))
            row[j] = math.sqrt(v) if i == j else v / f[j][j]
    w = []
    for i, row in enumerate(f):
        w.append((rhs[i] - sum(row[j] * w[j] for j in range(i))) / row[i])
    for i in range(5, -1, -1):
        w[i] = (w[i] - sum(f[j][i] * w[j] for j in range(i + 1, 6))) / f[i][i]
    err = max(
        abs(sum(row[j] * w[j] for j in range(6)) - b)
        for row, b in zip(matrix, rhs, strict=True)
    )
    scale = max(sum(map(abs, r)) for r in matrix) * max(map(abs, w)) + max(
        map(abs, rhs)
    )
    check(math.isfinite(scale) and err <= scale * 1e-11, "ridge residual")
    return w


def verify(matrix, rhs, weights):
    """Check the same binary64 system with 44-digit Gauss-Jordan elimination."""
    with localcontext() as ctx:
        ctx.prec = 44
        rows = [
            list(map(Decimal, row + [b])) for row, b in zip(matrix, rhs, strict=True)
        ]
        for i, row in enumerate(rows):
            divisor = row[i]
            for k in range(i, 7):
                row[k] /= divisor
            for j, r in enumerate(rows):
                if i != j:
                    factor = r[i]
                    for k in range(i, 7):
                        r[k] -= factor * row[k]
    check(
        all(abs(float(r[-1]) - w) <= 1e-8 for r, w in zip(rows, weights, strict=True)),
        "elimination mismatch",
    )


def model(z, log, clock=None):
    weights = []
    for live in (False, True):
        for a in range(3):
            gram = [[float(i == k) for k in range(6)] for i in range(6)]
            rhs = [0.0] * 6
            for j, row in enumerate(z):
                n, r, y = log[j * 3 + a]
                if n == 0 or (live and j % 6 >= 4):
                    continue
                v = y if live else r / 100
                for i, u in enumerate(row):
                    rhs[i] += u * v
                    for k, x in enumerate(row):
                        gram[i][k] += n * u * x
            weights.append(solve(gram, rhs))
            if clock is not None:
                start = time.process_time_ns()
                verify(gram, rhs, weights[-1])
                clock[0] += time.process_time_ns() - start
    return weights


def history(root, task, index, orders, clock=None):
    prefix = f"design/1/{root}/{task}/{index}"
    layout = LAYOUTS[draw(prefix, "layout")(2)]
    counts, perms = requests(prefix, orders[layout])
    needed = [max(c) for c in zip(*counts.values(), strict=True)]
    tape = bank(task, layout, prefix, needed)
    z = features(layout)

    def log(ns):
        return [p[k] for p, k in zip(tape, ns, strict=True)]

    digest = hashlib.sha256()
    weights = []
    for key in READS:
        cells = log(counts[key])
        digest.update(
            struct.pack("<" + "BhB" * 90, *(v for cell in cells for v in cell))
        )
        if key[0] == "B":
            check(cells == log(perms[key[1]]), "different shuffled totals")
        weights.extend(v for row in model(z, cells, clock) for v in row)
    return (
        bytes([layout[2]])
        + struct.pack("<H", sum(needed))
        + digest.digest()
        + struct.pack("<288d", *weights)
    )


def block(args):
    root, label, task, orders, size = args
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    clock = [0]
    records = b"".join(history(root, task, i, orders, clock) for i in range(size))
    return records, [
        label,
        task,
        time.perf_counter_ns() - start,
        time.process_time_ns() - cpu,
        sha(records),
        clock[0],
    ]


def run(folder, records, workers):
    roots = {k: (folder / f"{k}.seed").read_bytes() for k in "AB"}
    check(
        all(re.fullmatch(rb"[a-f0-9]{64}\n", b) for b in roots.values())
        and roots["A"] != roots["B"],
        "invalid seed",
    )
    check(
        (folder / "commitment.sha256").read_text()
        == "".join(f"{sha(v)}  {k}.seed\n" for k, v in roots.items()),
        "commitment mismatch",
    )
    check(1 <= workers <= 8, "workers")
    records.mkdir(exist_ok=False)
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    timings = []
    plans = [design(layout, timings) for layout in LAYOUTS]
    orders = {layout: plans[i][0] for i, layout in enumerate(LAYOUTS)}
    setup = time.perf_counter_ns() - start
    jobs = [
        (v.decode().strip(), k, t, orders, COUNT)
        for k, v in roots.items()
        for t in TASKS
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(block, jobs))
    data = b"".join(r[0] for r in results)
    packed = gzip.compress(data, compresslevel=2, mtime=0)
    (records / "fits.gz").write_bytes(packed)
    elapsed = time.perf_counter_ns() - start
    metadata = {
        "elapsed_ns": elapsed,
        "design_ns": setup,
        "prefix_ns": timings,
        "parent_ns": time.process_time_ns() - cpu,
        "processes": [r[1] for r in results],
        "workers": workers,
        "rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "allowed": len(os.sched_getaffinity(0)),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "libc": platform.libc_ver(),
        "system": platform.system(),
        "worker": sha(Path(__file__).read_bytes()),
        "seeds": [sha(x) for x in roots.values()],
        "plans": plans,
        "observations": sha(data),
        "packed": sha(packed),
    }
    (records / "run.json").write_text(json.dumps(metadata, sort_keys=True) + "\n")
    print("sealed", sha(packed), len(packed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args()
    run(options.roots, options.records, options.workers)
