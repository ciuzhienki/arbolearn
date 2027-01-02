# usage: python3 -BS dispatch.py BUNDLE RECORDS [--workers N]
"""Process a frozen packet using one CPU thread per fit worker."""

import argparse
import gzip
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def line(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )


def run(worker, args):
    body = subprocess.check_output(
        [worker, "lag::record", "--ignored", "--nocapture", "--test-threads=1"],
        input=line(args).encode(),
        env=os.environ
        | {
            "RAYON_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        },
    )
    [record] = [s[11:] for s in body.splitlines() if s.startswith(b"lag result ")]
    result = json.loads(record)
    cost = result.pop("cost")
    return result, cost


def collect(packet, records, workers):
    if not 1 <= workers <= 32 or sys.platform != "linux":
        raise ValueError("expected 1-32 workers on Linux")
    worker = packet / "worker"
    jobfile = packet / "plan.json"
    metadata = json.loads(jobfile.read_text())
    if (
        digest(worker) != metadata["worker"]
        or digest(Path(__file__)) != metadata["dispatch"]
    ):
        raise ValueError("changed worker or collector")
    panel = metadata["panel"]
    if panel not in ("development", "screen", "a", "b"):
        raise ValueError("unknown panel")
    jobs = metadata.pop("jobs")
    records.mkdir(exist_ok=True, parents=True)
    content = records / f"{panel}.jsonl.gz"
    costs = records / f"{panel}.cost"
    runinfo = records / f"{panel}.json"
    if any(f.exists() for f in (content, costs, runinfo)):
        raise ValueError("panel already present")
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    load = os.getloadavg()
    with (
        gzip.open(content, "xt", compresslevel=2) as raw,
        costs.open("x") as timers,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        pending = pool.map(lambda x: run(worker, x[2]), jobs)
        for (task, index, request), (result, cost) in zip(jobs, pending, strict=True):
            raw.write(line([request, result]))
            timers.write(line([task, index, cost]))
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    metadata.update(
        elapsed=time.perf_counter_ns() - start,
        parent=time.process_time_ns() - cpu,
        children=round(
            1e9 * (after.ru_stime + after.ru_utime - ru.ru_stime - ru.ru_utime)
        ),
        rss_kib=after.ru_maxrss,
        workers=workers,
        n=len(jobs),
        load=[load, os.getloadavg()],
        machine=platform.machine(),
        cpu=processor(),
        libc=platform.libc_ver(),
        python=platform.python_version(),
        data=digest(content),
        cost=digest(costs),
        plan=digest(jobfile),
    )
    with runinfo.open("x") as f:
        f.write(line(metadata))
    print(panel, len(jobs), "jobs complete")


def processor():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.partition(":")[2].strip()
    return "unknown"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    collect(args.packet.resolve(), args.records.resolve(), args.workers)
