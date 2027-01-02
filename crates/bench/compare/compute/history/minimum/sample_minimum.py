"""Run public CPU jobs from the committed seed bases and a fixed list of treatments."""

import gzip
import hashlib
import json
import os
import platform
import resource
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

TASKS = ("recovery", "throughput")
SIZES = {"development": 32, "validation": 2, "a": 48, "b": 48}
ARMS = ("S1", *(f"{rule}{h}" for rule in "QDM" for h in (7, 14, 28, 100)))
ENV = {
    "PATH": "/usr/bin:/bin",
    "RAYON_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(row):
    return (
        json.dumps(row, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def jobs(panel, bases, periods):
    for task in TASKS:
        arms = list(ARMS)
        if panel != "development":
            selected = set(periods[task]) | {"Q14", "D14", "M14"}
            arms = [a for a in arms if a in selected]
            if set(arms) != selected:
                raise ValueError("unknown configuration")
        for offset in range(1, SIZES[panel] + 1):
            n = (offset - 1) % len(arms)
            seeds = [str(x + offset) for x in bases[task][:4]]
            mode = "test" if panel in ("a", "b") else "seen"
            yield [*seeds, task, mode, str(offset), *arms[n:], *arms[:n]]


def collect(worker, out, panel, bases, periods, workers):
    def run(args):
        return json.loads(
            subprocess.check_output([worker, *args], env=ENV, timeout=120)
        )

    dest = out / f"{panel}.jsonl.gz"
    info = out / f"{panel}.json"
    if dest.exists() or info.exists() or workers < 1:
        raise ValueError("check destination or thread count")
    subprocess.run([worker, "--check"], env=ENV, check=True, timeout=120)
    begin = time.monotonic_ns()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with (
        ThreadPoolExecutor(workers) as pool,
        dest.open("xb") as stream,
        gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, compresslevel=3) as archive,
    ):
        for item in pool.map(run, jobs(panel, bases, periods)):
            archive.write(encode(item))
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    fields = {
        "wall_ns": time.monotonic_ns() - begin,
        "user_s": after.ru_utime - before.ru_utime,
        "system_s": after.ru_stime - before.ru_stime,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "libc": platform.libc_ver(),
        "cpus": len(os.sched_getaffinity(0)),
        "workers": workers,
        "file": digest(dest),
        "worker": digest(worker),
    }
    info.write_bytes(encode(fields))
