"""Collect two independent panels with the unmodified support training interface."""

import argparse
import hashlib
import json
import lzma
import os
import platform
import resource
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ANCHORS = [[2, 2], [4, 3]]
ORIGINAL = "1fbc69b2af4bc3405deb372132002d48e57a8291368bcf02be4693b3c08c2aab"
WORKER = "2fe145fab9a119cda7e49582c8065dc93ee99372de72012bb7590daf232b96f9"
WITNESS = "4e3ba2dc960f837ac2de885d421a6701cf506dfd6b9b5df4562b485f6456358d"
SEEDS = "0a0479f6ddae1ff9cd03cd3ac3e62523ddb26c932a0b864839dbb315875ebdc8"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def encoded(value):
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def seeds(path):
    check(digest(path) == SEEDS, "seed commitment changed")
    groups = {}
    used = set()
    for want, line in zip(("a", "b"), path.read_text().splitlines(), strict=True):
        name, replay, initial, count = line.split("\t")
        check(want == name and count == "256", "unexpected panel")
        pairs = []
        for i in range(1, int(count) + 1):
            left, right = int(replay) + i, int(initial) + i
            for shift in (0, 10**16):
                for value in [right] + [left + j * 10**15 for j in range(4)]:
                    check(value + shift not in used, "overlapping streams")
                    used.add(value + shift)
            pairs.append((left, right))
        groups[name] = pairs
    return groups


def fit(worker, pair, anchors=ANCHORS):
    replay, initial = pair
    data = encoded({"replay": replay, "initial": initial, "anchors": anchors})
    proc = subprocess.check_output(
        [
            worker,
            "--exact",
            "--ignored",
            "stream::biased::record",
            "--nocapture",
            "--test-threads=1",
        ],
        input=data,
        env={
            "PATH": "/usr/bin:/bin",
            "RAYON_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
        timeout=120,
    )
    rows = [
        json.loads(line[8:])
        for line in proc.splitlines()
        if line.startswith(b"support,")
    ]
    for row, task, shift in zip(rows, ("lake", "inventory"), (0, 10**16), strict=True):
        info = row["info"]
        check(
            info["spec"]["seed"] == replay + shift
            and info["initial"] == initial + shift
            and info["spec"]["task"] == task,
            "unexpected fit",
        )
        check(
            [w["end"] for w in row["windows"]] == [768, 1536]
            and len(row["meters"]) == 2,
            "missing horizon",
        )
    return rows


def check_worker(worker):
    rows = fit(worker, (403905602850001, 581536386750001), [[0, 0], [0, 0]])
    for row in rows:
        row.pop("meters")
    check(
        hashlib.sha256(encoded(rows)).hexdigest() == WITNESS,
        "old development witness changed",
    )


def cpu_seconds():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def collect(worker, seed_path, destination, jobs):
    check(1 <= jobs <= 16, "invalid worker count")
    groups = seeds(seed_path)
    destination.mkdir(parents=True, exist_ok=True)
    check(not any(destination.iterdir()), "output directory must be empty")
    check_worker(worker)
    report = {
        "seeds": digest(seed_path),
        "binary": digest(worker),
        "machine": platform.machine(),
        "libc": platform.libc_ver(),
        "cpus": len(os.sched_getaffinity(0)),
        "jobs": jobs,
        "panels": {},
    }
    for name, pairs in groups.items():
        print("Collecting", name, flush=True)
        start = time.monotonic()
        child = cpu_seconds()
        parent = time.process_time()
        path = destination / f"{name}.jsonl.xz"
        raw = hashlib.sha256()
        with lzma.open(path, "xb", preset=2) as out, ThreadPoolExecutor(jobs) as pool:
            for rows in pool.map(lambda pair: fit(worker, pair), pairs):
                data = encoded(rows)
                raw.update(data)
                out.write(data)
        report["panels"][name] = {
            "seconds": time.monotonic() - start,
            "worker_cpu": cpu_seconds() - child,
            "controller_cpu": time.process_time() - parent,
            "peak_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            "seeds": len(pairs),
            "uncompressed": raw.hexdigest(),
            "sha256": digest(path),
            "bytes": path.stat().st_size,
        }
        print(name, report["panels"][name], flush=True)
    (destination / "run.json").write_bytes(encoded(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--seeds", type=Path, default=Path(__file__).with_name("seeds.tsv")
    )
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    collect(args.worker.resolve(), args.seeds, args.destination, args.jobs)
