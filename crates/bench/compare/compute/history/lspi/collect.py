"""Generate paired histories, fit all methods offline and evaluate anchor policies."""

import hashlib
import json
import lzma
import os
import platform
import re
import struct
import subprocess
import sys
import tempfile
import time
from fractions import Fraction as F
from pathlib import Path

TASKS = ("recovery", "throughput")
METHODS = ("Local", "Quadratic", "Pooled", "FQI", "LSPI")
FLAGS = ["--edition=2024", "-C", "opt-level=3"]
HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, base):
    for line in path.read_text().splitlines():
        sha, name = line.split("  ")
        if digest(base / name) != sha:
            raise ValueError("hash mismatch " + name)


class Source:
    def __init__(self, prefix, name, length=8):
        self.xof = hashlib.shake_256((prefix + name).encode("ascii"))
        self.block = self.xof.digest(8 * length)
        self.position = 0

    def below(self, n):
        limit = (2**64 // n) * n
        while True:
            if self.position == len(self.block):
                self.block = self.xof.digest(2 * len(self.block))
            word = struct.unpack_from("<Q", self.block, self.position)[0]
            self.position += 8
            if word < limit:
                return word % n

    def order(self, n):
        result = list(range(n))
        for j in range(n - 1, 0, -1):
            k = self.below(j + 1)
            result[j], result[k] = result[k], result[j]
        return result


def law(task, x, t, s, a):
    if task == "recovery":
        p = 1 - (1 - F(50 + 35 * s, 100) / (1 + 2 * x * x)) * F(3, 5) ** a
        return p, (-18 * a, 100 - 18 * a)
    p = F(60 + 30 * s, 100) / (1 + x) ** a
    payoff = 16 * a - 6 * (a == 2) + 20 * s
    return p, (payoff - 25 * (1 + t), payoff)


def environment(task, anchors):
    return [
        [law(task, F(anchors[i // 6], 8), i % 6 // 2, i % 2, a) for a in range(3)]
        for i in range(30)
    ]


def history(root, task, index):
    prefix = f"lspi/1/{root}/{task}/{index}/"
    anchors = sorted([0, 2, 6, 8, 1 + 6 * Source(prefix, "layout").below(2)])
    stop = Source(prefix, "stop")
    early, late = 252 + stop.below(84), 504 + stop.below(168)
    mask = Source(prefix, "mask")
    order = [None] * 30
    for h in range(6):
        shuffled = mask.order(5)
        actions = mask.order(3)
        for k, anchor in enumerate(shuffled):
            order[6 * anchor + h] = (actions[k % 3], actions[(k + 1) % 3])
    env = environment(task, anchors)
    outcomes = []
    for i, pair in enumerate(order):
        cells = []
        for u, a in enumerate(pair):
            n = late if u == 0 else late // 2
            stream = Source(prefix, f"draw/{i}/{a}", n)
            p, pay = env[i][a]
            den, num = p.denominator, p.numerator
            cells.append(
                [
                    bytes((a, pay[y] % 256, 255 if i % 6 >= 4 else i - i % 2 + 2 + y))
                    for y in (int(stream.below(den) < num) for _ in range(n))
                ]
            )
        outcomes.append(cells)
    tape = bytearray()
    labels = []
    for visible in (1, 2):
        tape.extend(anchors)
        for m in range(late):
            for pair in outcomes:
                tape.extend(pair[m % visible][m // visible])
            marker = int(m + 1 == early) + 2 * int(m + 1 == late)
            tape.append(marker)
            if marker:
                labels.append(
                    {
                        "task": task,
                        "history": index,
                        "anchors": anchors,
                        "visible": visible,
                        "stop": ("early", "late")[marker - 1],
                        "sweeps": m + 1,
                    }
                )
    return tape, labels


def build(root):
    tape = bytearray()
    labels = []
    for task in TASKS:
        for index in range(32):
            data, rows = history(root, task, index)
            tape.extend(data)
            labels.extend(rows)
    return tape, labels


def values(env, policy=None):
    """Exact finite-horizon expectation via backward induction."""
    v = [0.0] * 30
    q = [None] * 30
    for i in reversed(range(30)):
        j = i - i % 2 + 2
        estimates = []
        for p, (r0, r1) in env[i]:
            future = (
                0.0
                if i % 6 >= 4
                else 0.95 * ((1 - float(p)) * v[j] + float(p) * v[j + 1])
            )
            estimates.append((r0 + float(p) * (r1 - r0)) / 100 + future)
        q[i] = estimates
        v[i] = max(estimates) if policy is None else estimates[policy[i]]
    return sum(v) / 30, q


def score(label, result):
    if result["sweeps"] != label["sweeps"] or tuple(result["fits"]) != METHODS:
        raise ValueError("unexpected readout")
    env = environment(label["task"], label["anchors"])
    best, qstar = values(env)
    scores = {}
    for method, fit in result["fits"].items():
        if fit["status"] != "ok":
            scores[method] = None
            continue
        policy = fit["policy"]
        value, _ = values(env, policy)
        scores[method] = {
            "return": value,
            "regret": best - value,
            "suboptimal": sum(
                max(q) - q[a] > 1e-10 for q, a in zip(qstar, policy, strict=True)
            ),
            "unsupported": sum(
                result["counts"][i][a][0] == 0 for i, a in enumerate(policy)
            ),
        }
    return label | {"optimal": best, "scores": scores}


def archive(path, data):
    with lzma.open(path, "xb", preset=1) as out:
        out.write(data)


def main(directory):
    verify(HERE / "lock.sha256", HERE)
    for name in ("protocol", "source"):
        verify(HERE / f"{name}.sha256", HERE)
    verify(HERE / "commitment.sha256", directory)
    if set(directory.iterdir()) != {directory / "seeds.tsv"}:
        raise ValueError("start with only seeds.tsv in a new directory")
    raw_seed = (directory / "seeds.tsv").read_bytes()
    if not re.fullmatch(rb"[a-f0-9]{64}\n", raw_seed):
        raise ValueError("malformed root")
    metadata = {
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "python": platform.python_version(),
        "system": platform.system(),
        "arch": platform.machine(),
        "flags": FLAGS,
        "lock": digest(HERE / "lock.sha256"),
    }
    if hasattr(os, "sched_getaffinity"):
        metadata["cpu_count"] = len(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory(dir=directory) as td:
        binary = Path(td) / "worker"
        subprocess.run(
            ["rustc", *FLAGS, "worker.rs", "-o", str(binary)], cwd=HERE, check=True
        )
        metadata["worker_sha256"] = digest(binary)
        started = time.perf_counter_ns()
        tape, labels = build(raw_seed[:-1].decode())
        metadata["sampler_ns"] = time.perf_counter_ns() - started
        archive(directory / "tape.bin.xz", tape)
        started = time.perf_counter_ns()
        raw = subprocess.check_output([str(binary)], input=tape)
        metadata["worker_ns"] = time.perf_counter_ns() - started
        archive(directory / "worker.jsonl.xz", raw)
    started = time.perf_counter_ns()
    scores = []
    for idx, (line, label) in enumerate(zip(raw.splitlines(), labels, strict=True)):
        result = json.loads(line)
        if idx != result["index"]:
            raise ValueError("readout order")
        scores.append(
            json.dumps(score(label, result), allow_nan=False, separators=(",", ":"))
        )
    metadata["scoring_ns"] = time.perf_counter_ns() - started
    archive(directory / "scores.jsonl.xz", ("\n".join(scores) + "\n").encode())
    (directory / "metadata.json").write_text(
        json.dumps(metadata, sort_keys=True, indent=2) + "\n"
    )
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
