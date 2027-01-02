"""Run each block once and check every original worker response."""

import gzip
import hashlib
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

from proof import require, verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
TASKS = ("load", "storage")
SIZES = {"development": 8, "validation": 1, "a": 8, "b": 8}
ENV = {
    "PATH": "/bin:/usr/bin",
    "RAYON_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_manifest(path, root):
    rows = path.read_text().splitlines()
    require(rows, "empty manifest")
    for row in rows:
        expected, key = row.split("  ", 1)
        require(digest(root / key) == expected, f"changed {key}")


def encode(value):
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def requests(name, chosen, seen):
    commitments = dict(
        line.split() for line in (HERE / "seeds.sha256").read_text().splitlines()
    )
    source = HERE / f"{name}.seeds"
    require(
        tuple(commitments) == tuple(SIZES) and commitments[name] == digest(source),
        "opening",
    )
    bases = json.loads(source.read_bytes())
    require(set(bases) == set(TASKS), "tasks")
    for task in TASKS:
        require(len(bases[task]) == 5, "seed count")
        for b in bases[task]:
            require(
                type(b) is int
                and 2**55 <= b < 2**61
                and b % 4096 == 0
                and b not in seen,
                "seed range",
            )
            seen.add(b)
        for i in range(SIZES[name]):
            rotation = i + (8 if name == "b" else 0)
            yield [
                task,
                name,
                str(rotation),
                *[str(x + i + 1) for x in bases[task]],
                chosen.get(task, "both"),
            ]


def collect(build, output, name, args):
    executable = build / "worker"
    require(
        (build / "rust.sha256").read_bytes() == (HERE / "rust.sha256").read_bytes(),
        "build sources",
    )
    archive = output / f"{name}.jsonl.gz"
    start = time.monotonic_ns()
    parent = time.process_time_ns()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with (
        archive.open("xb") as dest,
        gzip.GzipFile(fileobj=dest, mode="wb", compresslevel=6, mtime=0) as f,
    ):
        for req in args:
            data = subprocess.check_output([executable, *req], env=ENV, timeout=90)
            f.write(data)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    fields = {
        "wall_ns": time.monotonic_ns() - start,
        "child_user_s": after.ru_utime - before.ru_utime,
        "child_system_s": after.ru_stime - before.ru_stime,
        "parent_ns": time.process_time_ns() - parent,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "libc": platform.libc_ver(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "nice": os.nice(0),
        "worker": digest(executable),
        "archive": digest(archive),
    }
    with (output / f"{name}.json").open("xb") as f:
        f.write(encode(fields))


def inspect(output, name, args, hashes):
    path = output / f"{name}.jsonl.gz"
    meta = json.loads((output / f"{name}.json").read_bytes())
    require(
        meta["archive"] == digest(path) and len(bytes.fromhex(meta["worker"])) == 32,
        "receipt",
    )
    require(
        min(meta["wall_ns"], meta["parent_ns"], meta["child_user_s"]) > 0
        and meta["child_system_s"] >= 0,
        "clock",
    )
    h = hashlib.sha256()
    with gzip.open(path) as file:
        for line, req in zip(file, args, strict=True):
            record = json.loads(line)
            result = verify(record, req)
            h.update(encode(record))
            yield req[0], record, *result
    hashes.append(f"{h.hexdigest()}  {name}\n")
