# usage: python3 -BS train.py WORKER DIRECTORY PANEL [--jobs N] [--seeds FILE]
"""Collect a fallback panel and freeze the two fixed selections before blind collection."""

import argparse
import hashlib
import json
import lzma
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect import machine
from design import PANELS, blocks, calibration, identify
from prepare import DIR, fingerprint
from records import TASKS, canonical, digest, require, verify


def one(worker, replay, initial):
    data = canonical({"replay": replay, "initial": initial, "tables": {}})
    payload = subprocess.check_output(
        [
            worker,
            "--ignored",
            "--exact",
            "stream::guard::collect_guard",
            "--nocapture",
            "--test-threads=1",
        ],
        input=data,
        env=os.environ
        | {
            "RAYON_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
    )
    rows = [line[6:] for line in payload.splitlines() if line.startswith(b"guard,")]
    for task, line in zip(TASKS, rows, strict=True):
        identify(json.loads(line), task, replay, initial)
    return b"\n".join(rows) + b"\n"


def previous(folder, bases, panel):
    if panel == "development":
        return None
    plan = calibration(folder, bases, "development")
    require(
        canonical(plan) == (folder / "development.json").read_bytes(),
        "development finalists changed",
    )
    if panel != "validation":
        verify(DIR / "analysis.sha256", DIR)
        final = calibration(folder, bases, "validation", plan)
        require(
            canonical(final) == (folder / "validation.json").read_bytes(),
            "validation choices changed",
        )
        require(
            hashlib.sha256(canonical(final["picks"])).hexdigest()
            == (DIR / "picks.sha256").read_text().split()[0],
            "different fixed controls on validation",
        )
    return plan


def train(worker, folder, panel, jobs, seed_file):
    verify(DIR / "collector.sha256", DIR)
    verify(DIR / "worker.sha256", worker.parent)
    source = digest(worker.parent / "inputs.sha256")
    require(hashlib.sha256(fingerprint()).hexdigest() == source, "stale worker")
    bases = blocks(seed_file)
    folder.mkdir(parents=True, exist_ok=True)
    plan = previous(folder, bases, panel)
    info = machine() | {
        "panel": panel,
        "seeds": PANELS[panel],
        "worker": digest(worker),
        "source": source,
        "jobs": jobs,
        "development": digest(folder / "development.json") if plan else None,
        "validation": digest(folder / "validation.json")
        if panel in ("a", "b")
        else None,
    }
    first, second = bases[panel]

    def run(offset):
        return one(worker, first + offset, second + offset)

    start = time.monotonic()
    cpu = time.process_time()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    path = folder / f"{panel}.jsonl.xz"
    with lzma.open(path, "xb", preset=1) as stream, ThreadPoolExecutor(jobs) as pool:
        for i, raw in enumerate(pool.map(run, range(1, PANELS[panel] + 1, 2)), 1):
            stream.write(raw)
            if i % 16 == 0:
                print(panel, 2 * i, round(time.monotonic() - start, 2), flush=True)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    info.update(
        wall_s=time.monotonic() - start,
        controller_s=time.process_time() - cpu,
        worker_s=after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
        sha256=digest(path),
    )
    if panel in ("development", "validation"):
        result = calibration(folder, bases, panel, plan)
        with (folder / f"{panel}.json").open("xb") as out:
            out.write(canonical(result))
    with (folder / f"{panel}-cost.json").open("xb") as out:
        out.write(canonical(info))
    print(panel, "sha256", info["sha256"], "seconds", info["wall_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="python3 -BS train.py WORKER DIRECTORY PANEL [--jobs N] [--seeds FILE]",
    )
    parser.add_argument("worker", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seeds", type=Path, default=DIR / "seeds.tsv")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    train(
        args.worker.resolve(strict=True),
        args.directory,
        args.panel,
        args.jobs,
        args.seeds,
    )
