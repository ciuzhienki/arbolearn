"""Addressed maps, randomized measurement order, and exact replay of non-tree actions."""

import gzip
import hashlib
import json
import math
import os
import platform
import resource
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.append(str(HERE.parent / "fronts"))

from capture import BUDGETS, SIZES, digest, groups, ints, require, score
from metrics import describe
from replay import Map, credit_shape, credits, flat

WEIGHTS = "58f985dab57f0dfba0292f2262b820323d9d66a93d3dcf3369d869497067ef27"
METHODS = [method for group in groups(32) for method in group]
# Job ids are shared with the Rust adapter. One F8 outcome serves both predictors.
JOBS = {0: "Z", 1: "AL", 2: "AN", 3: "liveN", 68: "liveL", 69: "DP"}
SEARCH = {}
for bi, b in enumerate(BUDGETS):
    for vi, v in enumerate("LN"):
        for j, method in enumerate(METHODS):
            if v == "N" and method == "F8":
                continue
            code = f"{v}{b}.{method}"
            JOBS[4 + 32 * bi + 16 * vi + j] = code
            SEARCH[code] = v, b, method


def quality(rows):
    return describe(rows, 32)


def requests(stage, opening, seen):
    checksums = dict(
        row.split() for row in (HERE / "seeds.sha256").read_text().splitlines()
    )
    require(
        list(checksums) == list(SIZES) and digest(opening) == checksums[stage],
        "commitment",
    )
    salt = bytes.fromhex(opening.read_text())
    require(len(salt) == 32, "salt")
    for index in range(SIZES[stage]):

        def draw(kind, j, n, i=index):
            for retry in range(100):
                token = f"{stage}/{i}/{kind}/{j}/{retry}".encode()
                x = int.from_bytes(hashlib.sha256(salt + token).digest()[:4], "big")
                if x >= 2**32 % n:
                    return x % n
            raise ValueError("address rejection")

        seed = 0x71000000 + draw("map", 0, 2**24)
        require(seed not in seen and seed != 0x719D9CC7, "duplicate map")
        seen.add(seed)
        pool = list(range(1024))
        starts = []
        for j in range(32):
            starts.extend([pool.pop(draw("root", j, len(pool))), draw("key", j, 2**32)])
        ids = sorted(JOBS)
        order = [ids.pop(draw("order", j, len(ids))) for j in range(len(ids))]
        yield [seed, *starts, *order]


def collect(build, weights, records, name, jobs):
    require(digest(weights) == WEIGHTS, "wrong frozen model")
    worker = build / "forecast"
    start = time.monotonic_ns()
    clock = time.process_time_ns()
    cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    text = "".join(" ".join(map(str, x)) + "\n" for x in jobs)
    run = subprocess.run(
        [worker, weights], input=text.encode(), capture_output=True, check=True
    )
    archive = records / f"{name}.txt.gz"
    with archive.open("xb") as f:
        f.write(gzip.compress(run.stdout, compresslevel=5, mtime=0))
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    loading, *clocks = run.stderr.decode().splitlines()
    info = {
        "wall_ns": time.monotonic_ns() - start,
        "parent_ns": time.process_time_ns() - clock,
        "user_s": after.ru_utime - cpu.ru_utime,
        "system_s": after.ru_stime - cpu.ru_stime,
        "machine": platform.machine(),
        "libc": platform.libc_ver(),
        "python": platform.python_version(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "nice": os.nice(0),
        "worker": digest(worker),
        "weights": WEIGHTS,
        "archive": digest(archive),
        "loading_ns": int(loading),
        "clocks": clocks,
    }
    with (records / f"{name}.json").open("x") as file:
        json.dump(info, file, sort_keys=True, allow_nan=False)
        file.write("\n")


class Neural:
    def __init__(self, game, encoded):
        self.game = game
        self.width, self.end = game.width, game.end
        self.values = struct.unpack("<8193f", struct.pack("<8193I", *encoded))
        assert self.values[-1] == 0 and all(map(math.isfinite, self.values))

    def row(self, state):
        _, _, weights, cum, children, rewards = self.game.row(state)
        return 0, 32 * self.values[state], weights, cum, children, rewards


def timing(clock, job):
    seed, build, dp, copy, features, cache, switches, switch, board, total = (
        clock.split()
    )
    times = list(map(int, [build, dp, copy, features, cache, switch, board]))
    assert int(seed) == job[0] and min(times) > 0
    order = [JOBS[index] for index in job[65:]]
    changes = 0
    active = "L"
    for code in order:
        if code in ("Z", "liveL", "liveN", "DP"):
            continue
        predictor = code[-1] if code.startswith("A") else code[0]
        changes += active != predictor
        active = predictor
    assert int(switches) == changes
    durations = ints(total)
    assert int(board) < durations[order.index("liveN")]
    assert len(order) == len(set(order)) == len(JOBS) and min(durations) > 0
    return dict(
        zip(
            ["build", "solve", "copy", "features", "cache", "switch", "board", *order],
            [*times, *durations],
            strict=True,
        )
    )


class Panel:
    def __init__(self, witness=None):
        self.witness = witness
        self.rows = defaultdict(list)
        self.sinks = defaultdict(int)
        self.clocks = []
        self.loads = []
        self.workers = set()
        self.gaps = defaultdict(list)
        self.maps = []

    def audit(self, request, lines, clock):
        seed = request[0]
        self.maps.append(seed)
        self.clocks.append(timing(clock, request))
        starts = list(zip(request[1:65:2], request[2:65:2], strict=True))
        assert len({s for s, _ in starts}) == len(starts) == 32
        assert list(map(int, next(lines).split())) == [*request, 262144, 294916]
        game = Map(32, seed)
        learned = Neural(game, ints(next(lines)))
        if self.witness:
            self.witness.check(learned, starts[0])
        for s, _ in starts:
            assert ints(next(lines)) == game.q[s]
        shapes = {b: [credit_shape(game, s, k, b) for s, k in starts] for b in BUDGETS}
        for job in request[65:]:
            code = JOBS[job]
            if code in ("Z", "DP"):
                tag, actions = next(lines).split()
                assert int(tag) == job
                for action, (s, k) in zip(ints(actions), starts, strict=True):
                    q = game.q[s]
                    source = q if code == "DP" else game.row(s)[2]
                    assert action == source.index(max(source))
                    counts = [int(a == action or code == "DP") for a in range(32)]
                    self.rows[code].append(
                        score(
                            q,
                            0,
                            (
                                action,
                                0,
                                0,
                                q[action] if code == "DP" else game.row(s)[1],
                                counts,
                            ),
                            (seed, s, k),
                        )
                    )
            elif code in ("AL", "AN", "liveL", "liveN"):
                model = learned if code.endswith("N") else game
                for s, k in starts:
                    tag, a, v = next(lines).split()
                    _, _, _, _, children, rewards = game.row(s)
                    predictions = [
                        r + model.row(child)[1]
                        for r, child in zip(rewards, children, strict=True)
                    ]
                    assert int(tag) == job and int(a) == predictions.index(
                        max(predictions)
                    )
                    assert 32 * float(v) == max(predictions)
                    if code.startswith("A"):
                        self.gaps[code].append((game.q[s], predictions))
                    self.rows[code].append(
                        score(
                            game.q[s],
                            32,
                            (int(a), 1, 0, max(predictions), [1] * 32),
                            (seed, s, k),
                        )
                    )
            else:
                value, budget, name = SEARCH[code]
                model = learned if value == "N" else game
                if name.startswith("F"):
                    tag, actions = next(lines).split()
                    assert int(tag) == job
                    depth = int(name[1])
                    for action, (s, k) in zip(ints(actions), starts, strict=True):
                        result = flat(model, s, k, budget, depth)
                        assert result[0] == action and result[2] == 0
                        assert sum(result[4]) * depth == budget
                        self.sinks[code] += budget // 8 if depth == 8 else 0
                        self.rows[code].append(
                            score(game.q[s], budget, result, (seed, s, k))
                        )
                    continue
                for i, (s, k) in enumerate(starts):
                    tag, r, key, a, h, pad, zero, v, n, *extra = next(lines).split()
                    assert (int(tag), int(r), int(key)) == (job, s, k)
                    answer = int(a), int(h), int(pad), 32 * float(v), ints(n)
                    zeros = int(zero)
                    assert sum(answer[4]) == budget and 1 <= answer[1] <= budget
                    assert 0 <= answer[2] <= zeros <= budget
                    assert (answer[1] >= 8) == (zeros > 0) and (answer[1] > 8) == (
                        answer[2] > 0
                    )
                    assert (zeros > answer[2]) == (zeros > 0)
                    self.sinks[code] += zeros
                    assert len(extra) == int(name.startswith("K"))
                    internal = budget + 1
                    if extra:
                        count, height, idle, internal = shapes[budget][i]
                        assert (count, height, idle) == (
                            answer[4],
                            answer[1],
                            answer[2],
                        )
                        p = list(map(float, extra[0].split(",")))
                        assert (
                            int(a) == p.index(max(p)) and abs(math.fsum(p) - 1) < 1e-12
                        )
                        assert all(
                            (x > 0) == (m > 0) and 0 <= x <= 1
                            for x, m in zip(p, count, strict=True)
                        )
                        if i == 0:
                            credits(model, s, k, budget, name, answer, p)
                    self.rows[code].append(
                        score(game.q[s], budget, answer, (seed, s, k), internal)
                    )

        assert next(lines).split() == ["done", str(seed)]

    def read(self, records, name, jobs, hashes):
        archive = records / f"{name}.txt.gz"
        info = json.loads((records / f"{name}.json").read_bytes())
        require(
            info["archive"] == digest(archive) and info["weights"] == WEIGHTS, "dataset"
        )
        require(
            len(bytes.fromhex(info["worker"])) == 32
            and min(
                info["loading_ns"], info["wall_ns"], info["parent_ns"], info["user_s"]
            )
            > 0
            and info["system_s"] >= 0,
            "worker",
        )
        self.loads.append(info["loading_ns"])
        self.workers.add(info["worker"])
        raw = gzip.decompress(archive.read_bytes())
        lines = iter(raw.decode("ascii").splitlines())
        for request, clock in zip(jobs, info["clocks"], strict=True):
            self.audit(request, lines, clock)
        require(next(lines, None) is None, "extra observation")
        hashes.append(f"{hashlib.sha256(raw).hexdigest()}  {name}\n")

    def check(self):
        identities = [r.address for r in self.rows["Z"]]
        assert len(identities) == 32 * len(self.maps) == len(set(identities))
        assert set(self.rows) == set(JOBS.values())
        for key in self.rows:
            assert [r.address for r in self.rows[key]] == identities
        for v in "LN":
            assert self.rows["A" + v] == self.rows["live" + v]
