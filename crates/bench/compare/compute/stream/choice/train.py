# usage: python3 -BS train.py WORKER DIRECTORY PANEL [--guard RECORDS] [--jobs N] [--seeds FILE] [--retrained]
"""Rebuild the calibration replay or train fresh fits on a locked seed panel."""

import argparse
import json
import lzma
import os
import resource
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect import machine
from experiment import (
    BLIND,
    CALIBRATION,
    DIR,
    PANELS,
    anchors,
    forecasts,
    identity,
    prior,
    prior_hashes,
    reveal,
    validate_sources,
    write_new,
)
from records import BUDGETS, TASKS, canonical, digest, require, verify


def single(worker, selected, replay, initial, previous):
    request = {
        "replay": replay,
        "initial": initial,
        "anchors": selected,
        "forecasts": forecasts(previous) if previous else None,
    }
    output = subprocess.check_output(
        [
            worker,
            "--exact",
            "--ignored",
            "stream::choice::record",
            "--nocapture",
            "--test-threads=1",
        ],
        input=canonical(request),
        env=os.environ
        | {
            "RAYON_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
    )
    rows = [
        json.loads(line[7:])
        for line in output.splitlines()
        if line.startswith(b"choice,")
    ]
    meters = {}
    for i, (task, row) in enumerate(zip(TASKS, rows, strict=True)):
        costs = row.pop("meters")
        identity(row, task, replay, initial, previous is not None)
        if previous:
            info = previous[i][0]
            require(
                all(info[k] == row[k] for k in ("spec", "initial", "legal")),
                "changed calibration input",
            )
        for end, cost in zip(BUDGETS, costs, strict=True):
            meters[f"{task}.{end}"] = cost
    return canonical(rows), meters


def collect(worker, folder, name, bases, jobs, guard, retrained):
    verify(DIR / "worker.sha256", worker.parent)
    validate_sources()
    dependencies = prior_hashes(guard, retrained)
    if name in BLIND:
        verify(DIR / "analysis.sha256", DIR)
        verify(DIR / "screen.sha256", DIR)
        require(
            (DIR / "screen.tsv").read_text().splitlines()[-1].endswith("\t1"),
            "calibration did not qualify",
        )
        for earlier in CALIBRATION:
            expected = json.loads((folder / f"{earlier}-cost.json").read_bytes())
            require(
                expected["guard"] == dependencies
                and expected["sha256"] == digest(folder / f"{earlier}.jsonl.xz"),
                "calibration did not match current inputs",
            )
    calibration = name in CALIBRATION
    metadata = machine() | {
        "source": digest(worker.parent / "inputs.sha256"),
        "worker": digest(worker),
        "guard": dependencies,
        "panel": name,
        "seeds": PANELS[name],
        "collector": digest(DIR / "collector.sha256"),
        "jobs": jobs,
        "analysis": None if calibration else digest(DIR / "analysis.sha256"),
    }
    selected = anchors()
    first, second = bases[name]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{name}.jsonl.xz"
    sums = defaultdict(Counter)
    peak = defaultdict(Counter)

    def inputs():
        reused = prior(guard, name) if calibration else None
        for offset in range(1, PANELS[name] + 1):
            yield offset, next(reused) if calibration else None
        require(not calibration or next(reused, None) is None, "extra guard fits")

    def run(item):
        offset, previous = item
        return single(worker, selected, first + offset, second + offset, previous)

    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = time.process_time()
    start = time.monotonic()
    with lzma.open(target, "xb", preset=1) as stream, ThreadPoolExecutor(jobs) as pool:
        for i, (payload, costs) in enumerate(pool.map(run, inputs()), 1):
            stream.write(payload)
            for key, values in costs.items():
                for metric, x in values.items():
                    if metric.endswith("_bytes"):
                        peak[key][metric] = max(x, peak[key][metric])
                    else:
                        sums[key][metric] += x
            if i % 32 == 0:
                print(name, i, round(time.monotonic() - start, 2), flush=True)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    metadata.update(
        wall_s=time.monotonic() - start,
        controller_s=time.process_time() - cpu,
        worker_s=after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
        peak_child_kib=after.ru_maxrss,
        sums_ns=sums,
        peak_bytes=peak,
        sha256=digest(target),
    )
    write_new(folder / f"{name}-cost.json", metadata)
    print(name, "sha256", metadata["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--guard",
        type=Path,
        help="preceding calibration records, default sibling guard",
    )
    parser.add_argument("--seeds", type=Path, default=DIR / "seeds.tsv")
    parser.add_argument(
        "--retrained", action="store_true", help="newly generated calibration inputs"
    )
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("jobs must be positive")
    collect(
        args.worker.resolve(strict=True),
        args.directory,
        args.panel,
        reveal(args.seeds),
        args.jobs,
        args.guard or args.directory.parent / "guard",
        args.retrained,
    )
