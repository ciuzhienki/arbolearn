# usage: python3 -BS capture.py WORKER DIRECTORY calibration|blind [--jobs N] [--retrained]
"""Collect paired trajectories and lock calibration before evaluating new seeds."""

import argparse
import hashlib
import json
import lzma
import math
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import design as d
import recipes
import work
from collect import machine
from records import canonical, digest, manifest, require, verify

THREADS = {
    "RAYON_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


def runner(worker, test, data=b""):
    return subprocess.check_output(
        [
            worker,
            "--exact",
            "--ignored",
            f"stream::biased::{test}",
            "--nocapture",
            "--test-threads=1",
        ],
        input=data,
        env=os.environ | THREADS,
    )


def speed(worker):
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.monotonic()
    raw = runner(worker, "latency")
    wall = time.monotonic() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    panels = [
        json.loads(x.removeprefix(b"latency,"))
        for x in raw.splitlines()
        if x.startswith(b"latency,")
    ]
    work.latency(panels)
    return {
        "latency": panels,
        "latency_wall_s": wall,
        "latency_worker_cpu_s": after.ru_utime
        + after.ru_stime
        - before.ru_utime
        - before.ru_stime,
    }


def parse(data, pair, late):
    rows = []
    durations = {}
    pos = 0
    marker = b"\nmenu,"
    for task, batch in d.c.TASKS.items():
        head = data.index(marker, pos) + len(marker)
        end = data.index(b"\n", head)
        item = json.loads(data[head:end])
        pos = end + 1 + batch * max(d.c.BUDGETS) * recipes.t.ENTRY.size
        require(data[pos : pos + 1] == b"\n", "missing input bytes")
        item["proof"] = hashlib.sha256(data[end + 1 : pos]).hexdigest()
        durations[task] = item.pop("timing")
        d.identity(task, item, pair, late)
        rows.append(item)
    require(marker not in data[pos:], "extra fit")
    return canonical(rows), durations


def single(worker, pair, late):
    request = canonical({"replay": pair[0], "initial": pair[1], "late": late})
    return parse(runner(worker, "record", request), pair, late)


def inputs(worker):
    require(
        worker.name == "worker"
        and (worker.parent / "build.sha256").read_text()
        == manifest(worker.parent, ["inputs.sha256", "worker"]),
        "different compiled executable",
    )
    require(
        (worker.parent / "inputs.sha256").read_bytes()
        == (d.HERE / "rust.sha256").read_bytes(),
        "worker input drift",
    )
    return digest(worker), d.source()


def collect(args, name, bases, dev=None, steady=None):
    binary, source = inputs(args.worker)
    target = args.directory
    info = machine() | {
        "worker": binary,
        "source": source,
        "panel": name,
        "seeds": d.PANELS[name],
        "jobs": args.jobs,
        "lock": digest(d.HERE / "analysis.sha256") if name in d.BLIND else None,
        "steady": steady,
    }
    if name in d.BLIND:
        info["retrained"] = args.retrained
        info["calibration"] = args.calibration
    if name == "development":
        info.update(speed(args.worker))
    if name in d.BLIND:
        verify(d.HERE / "analysis.sha256", d.HERE)
    counter = work.Meter()
    raw = target / f"{name}.jsonl.xz"

    def fit(i):
        return single(
            args.worker, tuple(v + i for v in bases[name]), name.startswith("late_")
        )

    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start, cpu = time.monotonic(), time.process_time()
    with (
        lzma.open(raw, "xb", preset=1) as output,
        ThreadPoolExecutor(args.jobs) as jobs,
    ):
        for i, (data, timing) in enumerate(
            jobs.map(fit, range(1, d.PANELS[name] + 1)), 1
        ):
            for task, values in timing.items():
                counter.add(task, values)
            output.write(data)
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
        driver_cpu_s=time.process_time() - cpu,
        worker_cpu_s=after.ru_utime
        + after.ru_stime
        - before.ru_utime
        - before.ru_stime,
        driver_child_high_water_kib=after.ru_maxrss,
        sums_ns_peak_bytes=counter.result(),
        sha256=digest(raw),
    )
    if name in d.CAL:
        start, cpu = time.monotonic(), time.process_time()
        info["labels"] = recipes.measure(target, name, bases, dev)
        info.update(
            scoring_s=time.monotonic() - start, scoring_cpu_s=time.process_time() - cpu
        )
    require(inputs(args.worker) == (binary, source), "collector source drift")
    d.c.write(target, f"{name}.json", info)
    return info


def metadata(folder, panels, binary):
    source = d.source()
    found = {}
    calibration = recipes.lock(manifest(folder, d.files(d.CAL)))
    for panel in panels:
        row = json.loads((folder / f"{panel}.json").read_bytes())
        lock = digest(d.HERE / "analysis.sha256") if panel in d.BLIND else None
        require(
            row["panel"] == panel
            and row["seeds"] == d.PANELS[panel]
            and row["jobs"] > 0
            and row["worker"] == binary
            and row["source"] == source
            and row["lock"] == lock
            and row["sha256"] == digest(folder / f"{panel}.jsonl.xz"),
            "wrong metadata",
        )
        clocks = work.CLOCKS
        if panel in d.CAL:
            clocks += ("scoring_s", "scoring_cpu_s")
        else:
            require(
                "labels" not in row
                and row["steady"] is None
                and type(row["retrained"]) is bool
                and row["calibration"] == calibration,
                "unexpected test calibration",
            )
        if panel == "development":
            work.latency(row["latency"])
            clocks += ("latency_wall_s", "latency_worker_cpu_s")
        require(
            all(math.isfinite(row[k]) and row[k] > 0 for k in clocks), "invalid timing"
        )
        found[panel] = row
    return found


def admit(args, bases):
    verify(d.HERE / "analysis.sha256", d.HERE)
    folder = args.directory
    hashes = d.inventory(folder, d.CAL)
    require(
        args.retrained or hashes == (d.HERE / "calibration.sha256").read_text(),
        "different calibration",
    )
    panels = metadata(folder, d.CAL, digest(args.worker))
    _, table = recipes.reproduce(folder, bases, panels)
    require(
        table == (d.HERE / "selection.tsv").read_text(), "calibration choices changed"
    )
    require(hashes == d.inventory(folder, d.CAL), "calibration files changed")
    args.calibration = recipes.lock(hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("stage", choices=("calibration", "blind"))
    parser.add_argument("--seeds", type=Path, default=d.HERE / "seeds.tsv")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    args.worker = args.worker.resolve(strict=True)
    require(args.jobs > 0, "need a worker")
    bases = d.seeds(args.seeds)
    if args.stage == "calibration":
        args.directory.mkdir(parents=True, exist_ok=False)
        results = {}
        committed = None
        for source, panels in (("steady", d.STEADY), ("late", d.LATE)):
            first, second = panels
            dev = collect(args, first, bases, steady=committed)["labels"]
            val = collect(args, second, bases, dev, committed)["labels"]
            results[source] = recipes.choose(source, dev, val)
            if source == "steady":
                committed = recipes.lock(results["steady"][1])
                print(
                    "Steady selection SHA-256", committed, file=sys.stderr, flush=True
                )
        print(recipes.combine(results)[1], end="")
    else:
        admit(args, bases)
        print("Calibration matched", file=sys.stderr, flush=True)
        for panel in d.BLIND:
            collect(args, panel, bases)


if __name__ == "__main__":
    main()
