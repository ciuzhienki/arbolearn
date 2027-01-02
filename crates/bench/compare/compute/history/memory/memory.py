"""Build the worker and verify paired trajectories for the memory screen."""

import argparse
import gzip
import hashlib
import itertools
import math
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(1, str(BASE / "retarget"))
import build
from readout import draw, orders, rewards
from targets import BUDGETS, FIXED, MASKS, digest, manifest, oracle, require

TASKS = ("dispatch", "reserve")
PANELS = ("development", "screen")
N = 32
ARMS = ("4", "8", "16", "32", "64", "128", "256", "infinite", "equal", "adaptive")
READOUTS = ("final", *FIXED)
MODES = ("stable", "jump")
KEYS = tuple(itertools.product(TASKS, MASKS, BUDGETS))
HEAD = struct.Struct("<4s4QB")
CLOCK = struct.Struct("<1284Q")
FILES = ("development.gz", "screen.gz", "selected.tsv", "environment.json")
SOURCES = (
    "learn.rs",
    "task.rs",
    "average.rs",
    "loss.rs",
    "missing/sampling.rs",
    "records.py",
    "oracle.py",
    *(
        f"retarget/{s}"
        for s in ("build.py", "worker.rs", "margin.rs", "readout.py", "targets.py")
    ),
    *(
        f"memory/{s}"
        for s in (
            "protocol.md",
            "seeds.tsv",
            "commitment.sha256",
            "screen.rs",
            "window.rs",
            "tests.rs",
            "memory.py",
            "run.py",
            "review.py",
            "test_memory.py",
        )
    ),
)


def source():
    lock = HERE / "source.sha256"
    require(lock.read_text() == manifest(BASE, SOURCES), "source drift")
    return digest(lock)


def compile_worker(exe, test=False, lint=False):
    prefix, sep, _ = build.source().partition("// The build helper binds")
    require(bool(sep), "missing shared learner")
    task = build.once(
        (BASE / "task.rs").read_text(), "update: usize", "update: usize, change: bool"
    )
    task = build.once(
        task,
        "let ticket = draw",
        "let p = if change {0.6 * p + 0.2} else {p}; let ticket = draw",
    )
    rust = (
        prefix
        + "#[allow(dead_code)]\nmod task {\n"
        + task
        + "\n}\n"
        + (HERE / "screen.rs").read_text()
    )
    subprocess.run(
        [
            "clippy-driver" if lint else "rustc",
            *build.FLAGS,
            *(["--test"] if test else []),
            "--crate-name",
            "memory",
            "-",
            "-o",
            exe.resolve(),
        ],
        input=rust.encode(),
        cwd=HERE,
        check=True,
    )


def jobs(panel, root):
    for task, index in itertools.product(TASKS, range(N)):
        prefix = f"memory/{root}/{panel}/{task}/{index}/"
        seeds = tuple(
            int.from_bytes(
                hashlib.sha256((prefix + role).encode("ascii")).digest()[:8], "little"
            )
            for role in ("replay", "initial", "mask", "switch")
        )
        yield task, index, HEAD.pack(b"MEM1", *seeds, TASKS.index(task))


def roots():
    path = HERE / "seeds.tsv"
    require(
        (HERE / "commitment.sha256").read_text() == manifest(HERE, ("seeds.tsv",)),
        "seed commitment",
    )
    pairs = [row.split("\t") for row in path.read_text().splitlines()]
    require(
        tuple(p for p, _ in pairs) == PANELS and len({r for _, r in pairs}) == 2,
        "seed roles",
    )
    seeds = set()
    for panel, root in pairs:
        require(len(root) == 32 and len(bytes.fromhex(root)) == 16, "seed length")
        for _, _, packet in jobs(panel, root):
            seeds.update(HEAD.unpack(packet)[1:5])
    require(len(seeds) == 4 * len(TASKS) * len(PANELS) * N, "stream collision")
    return dict(pairs)


@cache
def model(task, mode):
    table = []
    for row in range(30):
        actions = []
        for a in range(3):
            p, r = oracle.law(task, row, a)
            if mode == "jump":
                after = 0.6 * p + 0.2
                r += (after - p) * rewards(task, row)
                p = after
            g = 0.95 if row % 6 < 4 else 0.0
            actions.append((r, g * (1 - p), g * p))
        table.append((row // 2 * 2 + 2, actions))
    return tuple(table)


def value(actions, rows):
    require(len(actions) == 30 and max(actions) <= 2, "invalid policy")
    v = [0.0] * 32
    mass = [1.0] * 30 + [0.0, 0.0]
    total = 0.0
    for i, a in enumerate(actions):
        j, table = rows[i]
        r, low, high = table[a]
        total += mass[i] * r
        mass[j] += mass[i] * low
        mass[j + 1] += mass[i] * high
    for i in reversed(range(30)):
        j, table = rows[i]
        r, low, high = table[actions[i]]
        v[i] = r + low * v[j] + high * v[j + 1]
    require(abs(sum(v) - total) < 1e-11, "forward and backward return")
    return total / 30


def independently_score(task, replay, mask, switch, mode, v):
    """Replay one fit per task and panel with direct likelihood products."""
    visible = orders(mask)
    slots = [3 * i + a for i in range(30) if i % 6 < 4 for a in visible[i][:v]]
    probabilities = [oracle.law(task, k // 3, k % 3)[0] for k in slots]
    positive = [[0.0] * len(slots) for _ in range(8)]
    decays = [0.5 ** (1 / (4 << i)) for i in range(7)] + [1.0]
    mass = [0.0] * 8
    weights = [0.125] * 8
    trace = []
    for step in range(672):
        if mode == "jump" and step + 1 == switch:
            probabilities = [0.6 * p + 0.2 for p in probabilities]
        outcomes = [
            draw(replay, step * 90 + k) < p
            for k, p in zip(slots, probabilities, strict=True)
        ]
        for i, (decay, freq) in enumerate(zip(decays, positive, strict=True)):
            likelihood = 1.0
            n = mass[i]
            for j, y in enumerate(outcomes):
                count = freq[j] if y else n - freq[j]
                likelihood *= (0.5 + count) / (1 + n)
                freq[j] = decay * freq[j] + y
            weights[i] *= likelihood
            mass[i] = n * decay + 1
        total = math.fsum(weights)
        weights = [((step + 1) * w / total + 0.125) / (step + 2) for w in weights]
        if step + 1 in (switch - 1, switch + 27, 336, 672):
            trace.append(sum(weights[:4]))
    return trace


def decode(folder, panel, root):
    values, traces, clocks = defaultdict(list), defaultdict(list), defaultdict(list)
    payload = hashlib.sha256()
    with gzip.open(folder / (panel + ".gz"), "rb") as f:

        def read(n):
            b = f.read(n)
            require(len(b) == n, "truncated payload")
            payload.update(b)
            return b

        for task, seed, packet in jobs(panel, root):
            require(read(HEAD.size) == packet, "replay header")
            _, replay, _, mask, jump, _ = HEAD.unpack(packet)
            switch = 169 + int(132 * draw(jump, 0))
            require(read(2) == struct.pack("<H", switch), "switch mismatch")
            require(read(30) == bytes(a[2] for a in orders(mask)), "coverage mismatch")
            before = {}
            for mode, v, i in itertools.product(MODES, MASKS, range(len(ARMS))):
                for t, a in itertools.product(BUDGETS, range(len(READOUTS))):
                    key = task, v, t, mode, i, a
                    values[key].append(value(read(30), model(task, mode)))
                if i == 9:
                    trace = struct.unpack("<4d", read(32))
                    require(all(0 < x < 1 for x in trace), "posterior range")
                    if seed == 0:
                        actual = independently_score(
                            task, replay, mask, switch, mode, v
                        )
                        require(
                            all(
                                abs(x - y) < 1e-9
                                for x, y in zip(trace, actual, strict=True)
                            ),
                            "evidence disagreement",
                        )
                    traces[task, v, mode].append(trace)
                    if mode == "stable":
                        before[v] = trace[0]
                    require(trace[0] == before[v], "different evidence before switch")
            ns = CLOCK.unpack(f.read(CLOCK.size))
            require(min(ns) > 0, "invalid clock")
            ticks = iter(ns)
            for _, v in itertools.product(MODES, MASKS):
                clocks["samples" if v == 3 else "mask"].append(next(ticks))
                for i, t in itertools.product(range(len(ARMS)), BUDGETS):
                    clocks[v, t, i].append(tuple(next(ticks) for _ in range(16)))
            require(next(ticks, None) is None, "clock alignment")
        require(not f.read(1), "trailing bytes")
    return values, traces, clocks, payload.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--lint", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "worker"
        compile_worker(exe, args.test, args.lint)
        if args.test:
            subprocess.run([exe, "--test-threads=1"], check=True)
