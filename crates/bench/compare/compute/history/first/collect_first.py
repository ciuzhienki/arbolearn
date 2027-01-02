# usage: python3 -BS collect_first.py --seeds DIR --records DIR
"""Collect sealed blocks of fitted policies. No true-score evaluation here."""

import argparse
import gzip
import json
import os
import platform
import resource
import struct
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from world import COUNT, HERE, LSPI, TASKS, collect, require, sample

FLAGS = [
    "--edition=2024",
    "--test",
    "-C",
    "opt-level=3",
    "-C",
    "debuginfo=0",
    "-C",
    "strip=symbols",
]


def build(path):
    source = path / "driver.rs"
    source.write_bytes(
        (LSPI / "worker.rs").read_bytes() + b"\n" + (HERE / "first.rs").read_bytes()
    )
    worker = path / "first"
    subprocess.run(["rustc", *FLAGS, str(source), "-o", worker], check=True)
    return worker


def roots(folder):
    collect.verify(HERE / "commitment.sha256", folder)
    out = {}
    for label in "AB":
        root = (folder / f"{label}.seed").read_text()
        require(
            len(root) == 65
            and root[-1] == "\n"
            and set(root[:-1]) <= set("0123456789abcdef"),
            "seed root",
        )
        out[label] = root[:-1]
    require(out["A"] != out["B"], "same root")
    return out


def lines(root, task, worker, size):
    items = []
    tape = bytearray()
    for i in range(size):
        anchors, logs = sample(root, task, i)
        for width, log in enumerate(logs, 1):
            items.append([i, width, anchors, log])
            tape.extend(anchors)
            tape.extend(
                struct.pack("<270i", *(v for row in log for cell in row for v in cell))
            )
    body = subprocess.check_output(
        [
            worker,
            "--exact",
            "first_policy",
            "--nocapture",
            "--test-threads=1",
            "--format",
            "terse",
        ],
        input=tape,
    )
    fits = [
        line.partition(b"first ")[2] for line in body.splitlines() if b"first " in line
    ]
    for entry, fit in zip(items, fits, strict=True):
        yield json.dumps(entry, separators=(",", ":")).encode() + b"\t" + fit + b"\n"


def part(args):
    root, block, task, worker, records, size = args
    start = time.perf_counter_ns()
    with (
        (records / f"{block}-{task}.gz").open("xb") as raw,
        gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", compresslevel=2, mtime=0
        ) as stream,
    ):
        for line in lines(root, task, worker, size):
            stream.write(line)
    return block, task, time.perf_counter_ns() - start


def cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns(), round((r.ru_utime + r.ru_stime) * 1e9)


def collect_blocks(records, inputs, worker, workers, size=COUNT):
    jobs = [
        (root, block, task, worker, records, size)
        for block, root in inputs.items()
        for task in TASKS
    ]
    records.mkdir(parents=True, exist_ok=False)
    require(1 <= workers <= len(jobs), "worker count")
    if workers == 1:
        return list(map(part, jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(part, jobs))


def manifest(folder):
    return "".join(
        f"{collect.digest(x)}  {x.name}\n" for x in sorted(folder.glob("*.gz"))
    )


def main(opts):
    collect.verify(HERE / "lock.sha256", HERE)
    collect.verify(HERE / "source.sha256", HERE)
    collect.verify(HERE / "protocol.sha256", HERE)
    inputs = roots(opts.seeds)
    begin = time.perf_counter_ns()
    before = cpu()
    with tempfile.TemporaryDirectory(dir=opts.records.parent) as temp:
        worker = build(Path(temp))
        compiled = time.perf_counter_ns()
        meta = {
            "worker": collect.digest(worker),
            "flags": FLAGS,
            "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        }
        start = time.perf_counter_ns()
        spans = collect_blocks(opts.records, inputs, worker, opts.workers)
        end = time.perf_counter_ns()
        after = cpu()
    meta.update(
        workers=opts.workers,
        system=platform.system(),
        arch=platform.machine(),
        python=platform.python_version(),
        build_ns=compiled - begin,
        collect_ns=end - start,
        spans=spans,
        controller_cpu_ns=after[0] - before[0],
        children_cpu_ns=after[1] - before[1],
        cpus=len(os.sched_getaffinity(0)),
        priority=os.getpriority(os.PRIO_PROCESS, 0),
        lock=collect.digest(HERE / "lock.sha256"),
    )
    (opts.records / "run.json").write_text(json.dumps(meta, sort_keys=True) + "\n")
    (opts.records / "sealed.sha256").write_text(manifest(opts.records))
    print("sealed", len(spans), "groups")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--seeds", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    main(p.parse_args())
