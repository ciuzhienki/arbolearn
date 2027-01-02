# usage: python3 -BS capture.py --worker BUILD/worker --records DIRECTORY [--workers 1]
"""Collect in order. Freeze development choices and verify the mechanism before tests."""

import argparse
import gzip
import hashlib
import json
import os
import platform
import resource
import statistics as st
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from coordinates import (
    ARMS,
    CANDIDATES,
    EPS,
    GAMMA,
    PANELS,
    STOPS,
    TASKS,
    anchors,
    backward,
    digest,
    forward,
    greedy,
    require,
    table,
)
from verify import inspect

HERE = Path(__file__).resolve().parent
ENV = {
    "RAYON_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "PATH": "/usr/bin:/bin",
}


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def seeds(panel, seen, folder=HERE):
    hashes = dict(
        line.split() for line in (HERE / "seeds.sha256").read_text().splitlines()
    )
    path = folder / f"{panel}.seeds"
    require(
        tuple(hashes) == tuple(PANELS) and digest(path) == hashes[panel],
        "seed commitment",
    )
    bases = json.loads(path.read_bytes())
    require(set(bases) == set(TASKS), "tasks")
    for stream in bases.values():
        require(len(stream) == 4 + (panel == "development"), "streams")
        for x in stream:
            require(
                type(x) is int
                and 2**55 <= x < 2**61
                and not x % 4096
                and x not in seen,
                "seed collision",
            )
            seen.add(x)
    return bases


def jobs(panel, bases, selected):
    for task in TASKS:
        choices = selected.get(task, {})
        mask = "".join(
            str(2 | (1 << choices[arm][0])) if panel in ("a", "b") else "7"
            for arm in ARMS
        )
        for i in range(1, PANELS[panel] + 1):
            yield [*(str(x + i) for x in bases[task][:4]), task, panel, str(i), mask]


def tune(checked, bases):
    scores = {
        task: {arm: {pair: [] for pair in CANDIDATES} for arm in ARMS} for task in TASKS
    }
    for row, (outputs, *_) in checked:
        args = row["args"]
        task = args[4]
        laws = table(task, anchors(int(args[2])), bases[task][4] + int(args[6]))
        for (name, rate), windows in outputs.items():
            for rr in windows:
                for j, pred in enumerate(rr):
                    actions = greedy(pred)
                    x = forward(laws, GAMMA[task], actions)
                    require(
                        abs(x - st.fmean(backward(laws, GAMMA[task], actions)[0]))
                        < 1e-12,
                        "label table",
                    )
                    scores[task][name][rate, j].append(x)
    selected = {t: {} for t in TASKS}
    rows = []
    for task in TASKS:
        for name, grid in scores[task].items():
            require(
                all(
                    len(v) == PANELS["development"] * len(STOPS) for v in grid.values()
                ),
                "tuning budget",
            )
            estimates = [st.fmean(v) for v in grid.values()]
            choice = next(
                p
                for p, x in zip(grid, estimates, strict=True)
                if max(estimates) - x <= EPS
            )
            selected[task][name] = list(choice)
            rows.append((task, name, *estimates, *choice))
    return selected, rows


def review(raw, requests):
    checked = []
    observed = hashlib.sha256()
    with gzip.open(raw, "rb") as f:
        for line, request in zip(f, requests, strict=True):
            item = json.loads(line)
            evidence = inspect(item, request)
            observed.update(encode({k: v for k, v in item.items() if k != "ns"}))
            checked.append((item, evidence))
    return checked, observed.hexdigest()


def timed_panel(worker, raw, requests, workers):
    def run(args):
        return json.loads(
            subprocess.check_output([worker, *args], env=ENV, timeout=120)
        )

    start = time.monotonic_ns()
    initial = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = time.process_time_ns()
    with (
        ThreadPoolExecutor(workers) as pool,
        raw.open("xb") as out,
        gzip.GzipFile(fileobj=out, mode="wb", mtime=0, compresslevel=2) as f,
    ):
        for item in pool.map(run, requests):
            f.write(encode(item))
    end = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "wall_ns": time.monotonic_ns() - start,
        "parent_ns": time.process_time_ns() - cpu,
        "children_ns": round(
            1e9 * (end.ru_utime - initial.ru_utime + end.ru_stime - initial.ru_stime)
        ),
        "process_max_child_kib": end.ru_maxrss,
    }


def launch(worker, records, workers, stage=None):
    records.mkdir(exist_ok=True, parents=True)
    require(1 <= workers <= 16, "worker limit")
    identity = digest(worker)
    selected = {}
    seen = set()
    prior = ""
    subprocess.run([worker, "--check"], env=ENV, check=True, timeout=15)
    for panel in PANELS:
        path = records / f"{panel}.json"
        raw = records / f"{panel}.jsonl.gz"
        bases = seeds(panel, seen)
        if stage and stage != panel:
            info = json.loads(path.read_bytes())
            require(
                info["observations"]
                and info["file"] == digest(raw)
                and info["previous"] == prior
                and info["worker"] == identity,
                "preceding panel",
            )
            prior = digest(path)
            selected = info["selected"]
            continue
        require(not raw.exists() and not path.exists(), "preexisting observations")
        requests = list(jobs(panel, bases, selected))
        times = timed_panel(worker, raw, requests, workers)
        clock = time.monotonic_ns()
        rows, observed = review(raw, requests)
        if panel == "development":
            selected, _ = tune(rows, bases)
        elapsed = time.monotonic_ns() - clock
        info = dict(
            **times,
            worker=identity,
            workers=workers,
            selected=selected,
            file=digest(raw),
            observations=observed,
            previous=prior,
            review_ns=elapsed,
            machine=platform.machine(),
            python=platform.python_version(),
            libc=platform.libc_ver(),
            cpus=len(os.sched_getaffinity(0)),
        )
        with path.open("xb") as f:
            f.write(encode(info))
        prior = digest(path)
        print(panel, len(requests), prior, times["wall_ns"], elapsed, flush=True)
        if stage:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--stage", choices=PANELS)
    options = p.parse_args()
    launch(options.worker.resolve(), options.records, options.workers, options.stage)
