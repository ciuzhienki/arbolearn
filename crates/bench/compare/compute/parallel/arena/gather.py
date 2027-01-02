"""Run one deterministic interval of a panel without access to other salts."""

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

from methods import HERE
from panel import collect, encode, sha
from tasks import STAGES, require

RUNTIME = (
    "arena/gather.py",
    "arena/methods.py",
    "arena/tasks.py",
    "arena/panel.py",
    "arena/protocol.md",
    "arena/commitments.json",
    "paths/pmcts.py",
    "twice/twice.py",
)


def runtime_hash():
    return sha(encode({f: sha((HERE.parent / f).read_bytes()) for f in RUNTIME}))


def checked(stage, text):
    salt = bytes.fromhex(text)
    hashes = json.loads((HERE / "commitments.json").read_bytes())
    require(
        stage in STAGES
        and len(salt) == 16
        and len(set(hashes.values())) == 4
        and sha(salt) == hashes[stage],
        "stage commitment",
    )
    return salt


def gather(worker, dest, stage, salt, first, count):
    require(0 <= first < first + count <= STAGES[stage], "interval")
    runtime = runtime_hash()
    key = f"{stage}-{first}-{first + count}"
    filename = dest / (key + ".jsonl.gz")
    binary = sha(worker.read_bytes())
    start = time.monotonic_ns()
    before = time.process_time_ns()
    old = resource.getrusage(resource.RUSAGE_CHILDREN)
    collect(worker, dest, key, salt, count, first)
    now = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = time.process_time_ns() - before
    child = round((now.ru_utime + now.ru_stime - old.ru_utime - old.ru_stime) * 1e9)
    wall = time.monotonic_ns() - start
    require(
        runtime_hash() == runtime and sha(worker.read_bytes()) == binary,
        "source changed",
    )
    header = {
        "stage": stage,
        "first": first,
        "stop": first + count,
        "system": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "binary": binary,
        "runtime": runtime,
        "cpu_ns": cpu,
        "worker_ns": child,
        "elapsed_ns": wall,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "worker_kib": now.ru_maxrss,
        "sha256": sha(filename.read_bytes()),
    }
    with (dest / (key + ".json")).open("xb") as f:
        f.write(encode(header))
    return header


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    cli.add_argument("--stage", choices=STAGES, required=True)
    cli.add_argument("--reveal", type=Path, required=True)
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--count", type=int)
    a = cli.parse_args()
    require(
        sys.version_info >= (3, 11) and platform.system() == "Linux",
        "Linux Python 3.11+",
    )
    a.dest.mkdir(parents=True, exist_ok=True)
    salt = checked(a.stage, a.reveal.read_text().strip())
    count = STAGES[a.stage] - a.first if a.count is None else a.count
    print(json.dumps(gather(a.worker.resolve(), a.dest, a.stage, salt, a.first, count)))
