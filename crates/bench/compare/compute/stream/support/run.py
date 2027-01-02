# usage: python3 -BS run.py WORKER DIRECTORY calibration|blind [--jobs N] [--seeds PATH] [--retrained]
"""Collect the two calibration panels or the two locked blind panels."""

import argparse
import json
import lzma
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import calibrate
import measures
from cohort import (
    BLIND,
    CALIBRATION,
    HERE,
    PANELS,
    TASKS,
    canonical,
    choices,
    code_lock,
    digest,
    identity,
    require,
    seeds,
    verify,
    write,
)
from collect import machine
from records import manifest


def single(worker, pair, anchors):
    message = {"replay": pair[0], "initial": pair[1], "anchors": anchors}
    output = subprocess.check_output(
        [
            worker,
            "--exact",
            "--ignored",
            "stream::biased::record",
            "--nocapture",
            "--test-threads=1",
        ],
        input=canonical(message),
        env=os.environ
        | {
            "RAYON_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
    )
    rows = [
        json.loads(line[8:])
        for line in output.splitlines()
        if line.startswith(b"support,")
    ]
    counters = {}
    for task, row in zip(TASKS, rows, strict=True):
        counters[task] = row.pop("meters")
        identity(row, task, *pair)
    return canonical(rows), counters


def files(panels):
    return sorted(name + ext for name in panels for ext in (".json", ".jsonl.xz"))


def inventory(folder, panels):
    require(
        folder.is_dir() and not folder.is_symlink(), "missing support records directory"
    )
    require(
        sorted(p.name for p in folder.iterdir()) == files(panels),
        "missing or extra support records",
    )
    return manifest(folder, files(panels))


def collect(args, name, bases, anchors, dev):
    target = args.directory
    require(
        args.worker.name == "worker"
        and (args.worker.parent / "build.sha256").read_text()
        == manifest(args.worker.parent, ["inputs.sha256", "worker"]),
        "different compiled worker",
    )
    require(
        (args.worker.parent / "inputs.sha256").read_bytes()
        == (HERE / "rust.sha256").read_bytes(),
        "worker source drift",
    )
    info = machine() | {
        "source": code_lock(),
        "worker": digest(args.worker),
        "panel": name,
        "seeds": PANELS[name],
        "jobs": args.jobs,
        "lock": digest(HERE / "analysis.sha256") if name in BLIND else None,
    }
    if name in BLIND:
        verify(HERE / "analysis.sha256", HERE)
    counter = measures.Meter()

    def fit(i):
        return single(args.worker, tuple(value + i for value in bases[name]), anchors)

    raw = target / f"{name}.jsonl.xz"
    start = time.monotonic()
    cpu = time.process_time()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with lzma.open(raw, "xb", preset=1) as file, ThreadPoolExecutor(args.jobs) as pool:
        for i, (data, counters) in enumerate(
            pool.map(fit, range(1, PANELS[name] + 1)), 1
        ):
            for task, rows in counters.items():
                counter.add(task, rows)
            file.write(data)
            if i % 32 == 0:
                print(
                    name,
                    i,
                    round(time.monotonic() - start, 2),
                    file=sys.stderr,
                    flush=True,
                )
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    info.update(
        wall_s=time.monotonic() - start,
        controller_cpu_s=time.process_time() - cpu,
        worker_cpu_s=after.ru_utime
        + after.ru_stime
        - before.ru_utime
        - before.ru_stime,
        stage_child_peak_kib=after.ru_maxrss,
        sums_ns_peaks_bytes=counter.result(),
        sha256=digest(raw),
    )
    check = time.monotonic()
    cpu = time.process_time()
    if name in CALIBRATION:
        info["labels"] = calibrate.measure(target, name, bases, dev)
        info["scoring_s"] = time.monotonic() - check
        info["scoring_cpu_s"] = time.process_time() - cpu
    require(
        info["worker"] == digest(args.worker) and info["source"] == code_lock(),
        "collection inputs changed",
    )
    write(target, f"{name}.json", info)
    return info


def metadata(folder, panels, worker):
    source = code_lock()
    info = {}
    for name in panels:
        lock = digest(HERE / "analysis.sha256") if name in BLIND else None
        info[name] = measures.metadata(folder, name, worker, source, lock)
    return info


def admit(args, bases):
    verify(HERE / "analysis.sha256", HERE)
    hashes = inventory(args.directory, CALIBRATION)
    require(
        args.retrained or hashes == (HERE / "calibration.sha256").read_text(),
        "changed calibration files",
    )
    previous = metadata(args.directory, CALIBRATION, digest(args.worker))
    picks, trace = calibrate.reproduce(args.directory, bases, previous)
    require(trace == (HERE / "selection.tsv").read_text(), "different tuned controls")
    require(hashes == inventory(args.directory, CALIBRATION), "modified calibration")
    return picks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("stage", choices=("calibration", "blind"))
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    require(args.jobs >= 1, "need positive concurrency")
    args.worker = args.worker.resolve(strict=True)
    bases = seeds(args.seeds)
    if args.stage == "calibration":
        args.directory.mkdir(parents=True, exist_ok=False)
        dev = collect(args, "development", bases, choices(), None)
        val = collect(args, "validation", bases, choices(), dev["labels"])
        _, trace = calibrate.choose(dev["labels"], val["labels"])
        print(trace, end="")
        return
    tuned = admit(args, bases)
    print("Calibration independently confirmed", file=sys.stderr, flush=True)
    for name in BLIND:
        start = time.monotonic()
        try:
            collect(args, name, bases, choices(tuned), None)
        finally:
            print(
                name,
                "total seconds",
                round(time.monotonic() - start, 3),
                file=sys.stderr,
                flush=True,
            )


if __name__ == "__main__":
    main()
