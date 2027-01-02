# usage: python3 -BS collect.py BUNDLE RECORDS [--workers N]
"""Run one frozen experiment. Each history starts a new CPU worker."""

import argparse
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PERIODS = (7, 14, 28)
STOPS = (96, 192)
ARMS = ("N", "W", "C", "S", "D")
DEV = tuple(f"P{h}" for h in PERIODS)
MASK = (1 << 64) - 1
GRADE = tuple((2 * i + 1) / 32 for i in range(16))
EPS = 1e-10
ORACLE = math.fsum(max(0.18, -0.04 + 0.95 * max(0.08, 0.39 * x)) for x in GRADE) / 16


def require(condition, text):
    if not condition:
        raise ValueError(text)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def line(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )


def state(seed, j):
    return (seed + (j + 1) * 0x9E3779B97F4A7C15) & MASK


def check(bases):
    require(set(bases) == {"development", "screen"}, "seed panels")
    seen = set()
    for name, base in bases.items():
        require(
            len(base) == 3 and all(2**55 <= s < 2**61 and not s % 4096 for s in base),
            "seed range",
        )
        for i in range(1, 13 if name == "development" else 49):
            for s, n in zip(base, (6144, 4, 8), strict=True):
                for j in range(n):
                    key = state(s + i, j)
                    require(key not in seen, "shared random counter")
                    seen.add(key)


def jobs(bases, period, start, end):
    name = "screen" if period else "development"
    arms = ARMS if period else DEV
    for i in range(start, end + 1):
        yield (
            name,
            i,
            {
                "seeds": [s + i for s in bases[name]],
                "period": period,
                "rotation": (i - 1) % len(arms),
            },
        )


def unpack(x):
    y = struct.unpack("<f", struct.pack("<I", x))[0]
    require(math.isfinite(y), "nonfinite value")
    return y


def actions(scores):
    require(len(scores) == 64, "policy size")
    values = list(map(unpack, scores))
    return [a < b for a, b in zip(values[::2], values[1::2], strict=True)]


def policy(scores):
    a = actions(scores)
    return tuple(
        0.18 if not a[i] else -0.04 + 0.95 * (0.39 * x if a[i + 16] else 0.08)
        for i, x in enumerate(GRADE)
    )


def arm(result, name):
    [a] = [a for a in result["arms"] if a["arm"] == name]
    return a


def preferred(means):
    return next(i for i, m in enumerate(means) if max(means) - m <= EPS)


def selection(dev):
    means = [
        math.fsum(
            math.fsum(policy(w["scores"])) / 16
            for out in dev
            for w in arm(out, k)["windows"]
        )
        / (2 * len(dev))
        for k in DEV
    ]
    i = preferred(means)
    gap = ORACLE - means[i]
    return {
        "period": PERIODS[i],
        "gap": gap,
        "margin": max(0.0002, min(0.001, gap / 10)),
        "means": means,
    }


def activity(screen, period):
    counts = [
        sum(a != b for step in arm(out, "C")["labels"] for a, b in step)
        for out in screen
    ]
    nlive = len(screen) * (192 - period) * 24
    active = sum(c > 0 for c in counts)
    return {
        "active": active,
        "changed": sum(counts),
        "live": nlive,
        "extend": active >= 8 and sum(counts) * 100 >= nlive,
    }


def run(worker, req):
    response = subprocess.check_output(
        [worker],
        input=line(req).encode(),
        env=os.environ
        | {
            "RAYON_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        },
    )
    result = json.loads(response)
    cost = result.pop("cost")
    return result, cost


def processor():
    for entry in Path("/proc/cpuinfo").read_text().splitlines():
        if entry.startswith("model name"):
            return entry.partition(":")[2].strip()
    return "unknown"


def collect(packet, records, workers):
    require(
        1 <= workers <= 32 and sys.platform == "linux",
        "worker count or operating system",
    )
    worker = packet / "worker"
    jobfile = packet / "plan.json"
    metadata = json.loads(jobfile.read_text())
    require(
        digest(worker) == metadata["worker"]
        and digest(Path(__file__)) == metadata["dispatch"],
        "changed worker or dispatcher",
    )
    bases = metadata.pop("bases")
    check(bases)
    records.mkdir(exist_ok=True, parents=True)
    content = records / "screen.jsonl.gz"
    costs = records / "screen.cost"
    info = records / "screen.json"
    require(
        not info.exists() and not costs.exists() and not content.exists(),
        "records already present",
    )
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    load = os.getloadavg()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    stages = []
    with (
        gzip.open(content, "xt", compresslevel=2) as raw,
        costs.open("x") as timers,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):

        def panel(h, lo, hi):
            t = time.perf_counter_ns()
            work = list(jobs(bases, h, lo, hi))
            pending = pool.map(lambda x: run(worker, x[2]), work)
            obs = []
            for (name, i, req), (result, cost) in zip(work, pending, strict=True):
                raw.write(line([req, result]))
                timers.write(line([name, i, cost]))
                obs.append(result)
            stages.append(time.perf_counter_ns() - t)
            return obs

        choice = selection(panel(0, 1, 12))
        h = choice["period"]
        n = 12
        gate = None
        if choice["gap"] >= 0.0002:
            gate = activity(panel(h, 1, 16), h)
            n += 16
            if gate["extend"]:
                panel(h, 17, 48)
                n += 32
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    metadata.update(
        elapsed=time.perf_counter_ns() - start,
        stages=stages,
        parent=time.process_time_ns() - cpu,
        children=round(
            1e9 * (after.ru_stime + after.ru_utime - before.ru_stime - before.ru_utime)
        ),
        rss_kib=after.ru_maxrss,
        workers=workers,
        n=n,
        load=[load, os.getloadavg()],
        machine=platform.machine(),
        cpu=processor(),
        libc=platform.libc_ver(),
        python=platform.python_version(),
        data=digest(content),
        cost=digest(costs),
        plan=digest(jobfile),
        selection=choice,
        gate=gate,
    )
    with info.open("x") as f:
        f.write(line(metadata))
    print(n, "jobs complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    collect(args.packet.resolve(), args.records, args.workers)
