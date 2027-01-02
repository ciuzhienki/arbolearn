"""Open one precommitted map stream, collect raw choices, and audit every root."""

import gzip
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

from replay import ROOTS, Map, credit_shape, credits, flat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
SIZES = {"development": 24, "validation": 48, "a": 64, "b": 64}
FAMILIES = (
    "T16 T4",
    "R16 R4",
    "U16 V16",
    "P16 Q16",
    "W16 W4",
    "M16 M4",
    "K0.25 K1",
    "F4 F8",
)
TASKS = {4: "Tag", 32: "Stations"}
BUDGETS = (32, 128)
STARTS = 32


def groups(width):
    return [
        tuple(
            x for x in pair.split() if width != 4 or x not in ("T4", "R4", "W4", "M4")
        )
        for pair in FAMILIES
    ]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def request(stage, path, tasks, seen):
    commitments = dict(
        line.split() for line in (HERE / "seeds.sha256").read_text().splitlines()
    )
    require(
        list(commitments) == list(SIZES) and digest(path) == commitments[stage], "seeds"
    )
    salt = bytes.fromhex(path.read_text())
    require(len(salt) == 32, "salt")
    requests = []
    for width in tasks:
        for i in range(SIZES[stage]):

            def sample(tag, j=0, size=1 << 32, *, w=width, index=i):
                for retry in range(100):
                    address = f"{stage}/{w}/{index}/{tag}/{j}/{retry}".encode()
                    x = int.from_bytes(
                        hashlib.sha256(salt + address).digest()[:4], "big"
                    )
                    if x >= (1 << 32) % size:
                        return x % size
                raise ValueError("rejection limit")

            seed = sample("map")
            require(seed not in seen, "duplicate map")
            seen.add(seed)
            pool = list(range(ROOTS[width]))
            starts = []
            for j in range(STARTS):
                root = pool.pop(sample("root", j, len(pool)))
                starts.extend([root, sample("search", j)])
            requests.append([width, seed, *starts])
    return requests


def collect(worker, output, stage, requests):
    start = time.monotonic_ns()
    clock = time.process_time_ns()
    cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    text = "".join(" ".join(map(str, row)) + "\n" for row in requests)
    run = subprocess.run([worker], input=text.encode(), capture_output=True, check=True)
    archive = output / f"{stage}.txt.gz"
    with archive.open("xb") as file:
        file.write(gzip.compress(run.stdout, compresslevel=5, mtime=0))
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    receipt = {
        "wall_ns": time.monotonic_ns() - start,
        "parent_ns": time.process_time_ns() - clock,
        "user_s": after.ru_utime - cpu.ru_utime,
        "system_s": after.ru_stime - cpu.ru_stime,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "libc": platform.libc_ver(),
        "nice": os.nice(0),
        "affinity": sorted(os.sched_getaffinity(0)),
        "worker": digest(worker),
        "archive": digest(archive),
        "clocks": [list(map(int, line.split())) for line in run.stderr.splitlines()],
    }
    with (output / f"{stage}.json").open("x") as f:
        json.dump(receipt, f, sort_keys=True, allow_nan=False)
        f.write("\n")


class Trial(NamedTuple):
    action: int
    chosen: int
    best: int
    span: int
    missed: int
    count: int
    estimate: float
    depth: int
    pad: int
    address: tuple[int, int, int] | None = None
    internal: int = 0


def score(q, budget, answer, address=None, internal=0):
    a, h, pad, value, n = answer
    assert len(n) == len(q) and min(n) >= 0 and 0 <= a < len(n) and n[a] > 0
    assert 0 <= pad <= budget and 0 <= h <= budget and math.isfinite(value)
    covered = [x for x, m in zip(q, n, strict=True) if m]
    assert max(covered) >= q[a]
    return Trial(
        a,
        q[a],
        max(q),
        max(q) - min(q),
        max(q) - max(covered),
        len(covered),
        value,
        h,
        pad,
        address,
        internal,
    )


def ints(text):
    return list(map(int, text.split(",")))


def audit(lines, req, cells):
    width, seed, *keys = req
    starts = list(zip(keys[::2], keys[1::2], strict=True))
    assert len(starts) == len({r for r, _ in starts}) == STARTS
    game = Map(width, seed)
    dp_edges = width * game.end
    dp_bytes = 4 * (game.end + 1) + 8 * width * game.roots
    assert list(map(int, next(lines).split())) == [*req, dp_edges, dp_bytes]
    for root, _ in starts:
        q, p, v = next(lines).split()
        _, forecast, weights, *_ = game.row(root)
        assert (ints(q), ints(p), int(v)) == (game.q[root], weights, forecast)

    for budget in BUDGETS:
        for root, key in starts:
            q = game.q[root]
            _, forecast, weights, *_ = game.row(root)
            a = weights.index(max(weights))
            single = [int(j == a) for j in range(width)]
            cells[width, budget, "Prior"].append(
                score(q, budget, (a, 0, 0, forecast, single), (seed, root, key))
            )
            cells[width, budget, "DP"].append(
                score(
                    q,
                    budget,
                    (q.index(max(q)), 0, 0, max(q), [1] * width),
                    (seed, root, key),
                )
            )
        shapes = [credit_shape(game, root, key, budget) for root, key in starts]
        for group in groups(width)[:-1]:
            for name in group:
                for i, (root, key) in enumerate(starts):
                    label, b, r, k, a, h, pad, v, n, *tail = next(lines).split()
                    assert (int(b), int(r), int(k)) == (budget, root, key)
                    assert name == label and len(tail) == int(
                        i == 0 and name.startswith("K")
                    )
                    answer = int(a), int(h), int(pad), 32 * float(v), ints(n)
                    assert sum(answer[-1]) == budget and 1 <= int(h) <= budget
                    internal = budget + 1
                    if name.startswith("K"):
                        counts, height, idle, internal = shapes[i]
                        assert (answer[4], answer[1], answer[2]) == (
                            counts,
                            height,
                            idle,
                        )
                        policy = list(map(float, tail[0].split(","))) if tail else []
                        credits(game, root, key, budget, name, answer, policy)
                    cells[width, budget, name].append(
                        score(game.q[root], budget, answer, (seed, root, key), internal)
                    )
        for method in groups(width)[-1]:
            label, actions = next(lines).split()
            assert label == method
            depth = int(method[1:])
            for a, (root, key) in zip(ints(actions), starts, strict=True):
                answer = flat(game, root, key, budget, depth)
                assert a == answer[0] and depth * sum(answer[-1]) == budget
                cells[width, budget, method].append(
                    score(game.q[root], budget, answer, (seed, root, key))
                )


def read(output, stage, requests, cells, observations):
    path = output / f"{stage}.txt.gz"
    meta = json.loads((output / f"{stage}.json").read_bytes())
    require(
        meta["archive"] == digest(path) and len(bytes.fromhex(meta["worker"])) == 32,
        "archive",
    )
    require(
        min(meta["wall_ns"], meta["parent_ns"], meta["user_s"]) > 0
        and meta["system_s"] >= 0,
        "clock",
    )
    for clock, req in zip(meta["clocks"], requests, strict=True):
        require(
            len(clock) == 5 and clock[:2] == req[:2] and min(clock[2:]) > 0,
            "map timing",
        )
    data = gzip.decompress(path.read_bytes())
    records = iter(data.decode("ascii").splitlines())
    for req in requests:
        audit(records, req, cells)
    require(next(records, None) is None, "extra output")
    observations.append(f"{hashlib.sha256(data).hexdigest()}  {stage}\n")
