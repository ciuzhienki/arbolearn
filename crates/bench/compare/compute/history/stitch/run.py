# usage: python3 -BS run.py --worker EXECUTABLE --records DIRECTORY [--workers 1]
"""Collect a fixed panel at a time. Verify samples and stored choices before continuing."""

import argparse
import gzip
import hashlib
import json
import os
import platform
import resource
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from analysis import evaluate, gate, tune
from design import PANELS, TASKS, digest, jobs, line, opening, require
from verify import audit

ENV = {
    "PATH": "/usr/bin:/bin",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
}


def paths(records, panel, task):
    stem = records / f"{panel}-{task}"
    return stem.with_suffix(".jsonl.gz"), stem.with_suffix(".json")


def collect(worker, raw, requests, workers):
    def call(args):
        return json.loads(
            subprocess.check_output([worker, *args], env=ENV, timeout=150)
        )

    start = time.monotonic_ns()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    parent = time.process_time_ns()
    with (
        ThreadPoolExecutor(workers) as pool,
        raw.open("xb") as stream,
        gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, compresslevel=2) as archive,
    ):
        for item in pool.map(call, requests):
            archive.write(line(item))
    end = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "worker": digest(worker),
        "workers": workers,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpus": len(os.sched_getaffinity(0)),
        "libc": platform.libc_ver(),
        "wall_ns": time.monotonic_ns() - start,
        "parent_ns": time.process_time_ns() - parent,
        "peak_kib": end.ru_maxrss,
        "children_ns": round(
            1e9 * (end.ru_utime - before.ru_utime + end.ru_stime - before.ru_stime)
        ),
    }


def observe(raw, requests, panel, task, bases, choices):
    checked = []
    observed = hashlib.sha256()
    with gzip.open(raw, "rb") as stream:
        for encoded, args in zip(stream, requests, strict=True):
            row = json.loads(encoded)
            proof = audit(row, args)
            observed.update(line({k: v for k, v in row.items() if k != "ns"}))
            checked.append((row, proof))
    decision = details = None
    planner = [0] * 4
    if panel == "development":
        choices, details = tune(checked, bases[4])
        results = costs = None
    else:
        results, costs, planner = evaluate(checked, choices)
        if panel == "screen":
            decision, details = gate(task, results)
    signature = {
        "choices": choices,
        "advance": decision,
        "observations": observed.hexdigest(),
    }
    return signature, details, checked, results, costs, planner


def launch(worker, records, workers, requested=None):
    require(1 <= workers <= 16, "worker limit")
    records.mkdir(exist_ok=True, parents=True)
    subprocess.run([worker, "--check"], check=True, env=ENV, timeout=10)
    sha = digest(worker)
    choices = {}
    seen = set()
    prior = ""
    proceed = True
    for panel in PANELS:
        if not proceed:
            require(not requested, "development screen did not advance")
            return
        opened = opening(panel, seen)
        for task in TASKS:
            raw, receipt = paths(records, panel, task)
            if not requested or requested == panel + "-" + task:
                require(not receipt.exists() and not raw.exists(), "panel present")
                selected = choices.get(task, {})
                req = list(jobs(panel, opened[task], task, selected))
                elapsed = collect(worker, raw, req, workers)
                start = time.monotonic_ns()
                verified = observe(raw, req, panel, task, opened[task], selected)
                signature, _, _, _, _, planner = verified
                elapsed.update(check_ns=time.monotonic_ns() - start, planner_ns=planner)
                meta = {**signature, **elapsed, "previous": prior, "data": digest(raw)}
                with receipt.open("xb") as f:
                    f.write(line(meta))
                print(
                    panel,
                    task,
                    digest(receipt),
                    elapsed["wall_ns"],
                    elapsed["check_ns"],
                    meta["advance"],
                    flush=True,
                )
                if requested:
                    return
            meta = json.loads(receipt.read_bytes())
            require(
                meta["worker"] == sha
                and meta["previous"] == prior
                and digest(raw) == meta["data"],
                "broken receipt chain",
            )
            if panel == "development":
                choices[task] = meta["choices"]
            else:
                require(choices[task] == meta["choices"], "selection changed")
            if panel == "screen":
                proceed = proceed and meta["advance"] is True
            prior = digest(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--only", choices=[p + "-" + t for p in PANELS for t in TASKS])
    options = parser.parse_args()
    launch(options.worker.resolve(), options.records, options.workers, options.only)
