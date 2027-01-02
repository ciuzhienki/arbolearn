"""Collect the four committed panels. Only old laws inform development and validation."""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import worlds as w
from build import FLAGS, build
from outcomes import validation
from policies import tune
from read_twins import read
from values import evaluate_law, score
from worlds import digest, require

PREBLIND = {
    "development": "4af9b59355197c7545380ae5144d097739865c0cc9d5749706c8d32e496cb9d6",
    "validation": "9f81b9ab525e0baf1582071c32b00f45f983186fd5bcd9c28b78da4e492b8851",
    "selected": "1b53b12e0a73bc94d63cb13cf272cceb4995bedb08e262c0a852aa1ea4d99f2d",
}


def panel(folder, exe, name, root):
    start = time.perf_counter()
    body = folder / f"{name}.bin.gz"
    times = folder / f"{name}.time.gz"
    fingerprint = hashlib.sha256()

    def execute(job):
        result = subprocess.run(
            [exe], input=job.packet(), capture_output=True, check=True
        )
        require(result.stdout.startswith(job.header()), "different job header")
        return result.stdout, w.CLOCK.pack(*map(int, result.stderr.split()))

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=2) as workers,
        body.open("xb") as a,
        times.open("xb") as b,
        gzip.GzipFile(
            fileobj=a, filename="", mode="wb", compresslevel=3, mtime=0
        ) as out,
        gzip.GzipFile(
            fileobj=b, filename="", mode="wb", compresslevel=3, mtime=0
        ) as ns,
    ):
        for payload, timers in workers.map(execute, w.jobs(name, root)):
            fingerprint.update(payload)
            out.write(payload)
            ns.write(timers)
    seconds = time.perf_counter() - start
    print(
        f"{name} finished in {seconds:.3f} seconds, payload {fingerprint.hexdigest()}",
        flush=True,
    )
    return {
        "seconds": seconds,
        "body_sha256": digest(body),
        "time_sha256": digest(times),
        "payload_sha256": fingerprint.hexdigest(),
    }


def collect(folder):
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()), "use an empty directory")
    roots = w.roots()
    env = {
        "arch": platform.machine(),
        "processor": w.prior.collect.processor(),
        "system": platform.system(),
        "python": platform.python_version(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "workers": 2,
        "flags": FLAGS,
        "contention": "Shared CPU. Component times are descriptive.",
        "synchronization": "Panels run sequentially. Two paired workers return records in seed order.",
        "seeds_sha256": digest(w.HERE / "seeds.tsv"),
        "source_sha256": w.fingerprint(),
        "panels": {},
    }
    print("Source", env["source_sha256"], "seeds", env["seeds_sha256"], flush=True)
    lock = folder / "selected.tsv"
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        exe = Path(tmp) / "worker"
        build(exe)
        fixed = {}
        for name, root in roots.items():
            require(w.fingerprint() == env["source_sha256"], "source drift")
            if name != "development":
                require(digest(lock) == env["fixed_sha256"], "choices drift")
            env["panels"][name] = panel(folder, exe, name, root)
            if name in PREBLIND:
                require(
                    env["panels"][name]["payload_sha256"] == PREBLIND[name],
                    "old panel changed",
                )
            start = time.perf_counter()
            if name == "development":
                fixed, _, selection = tune(read(folder, name, root), score)
                with lock.open("x") as stream:
                    stream.write(selection)
                env["fixed_sha256"] = digest(lock)
                require(
                    env["fixed_sha256"] == PREBLIND["selected"],
                    "changed old-task choice",
                )
                env["development_seconds"] = time.perf_counter() - start
                print("Choices fixed", env["fixed_sha256"], flush=True)
            if name == "validation":
                groups = defaultdict(list)
                for record in read(folder, name, root):
                    for key, row in evaluate_law(*record, fixed):
                        groups[key].append(row)
                validation(groups)
                env["validation_seconds"] = time.perf_counter() - start
                print("Old-law validation checks passed.", flush=True)
    require(
        w.fingerprint() == env["source_sha256"] and digest(lock) == env["fixed_sha256"],
        "input drift",
    )
    with (folder / "environment.json").open("x") as stream:
        stream.write(json.dumps(env, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    args = parser.parse_args()
    collect(args.records.resolve())
