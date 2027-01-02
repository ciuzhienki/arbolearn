# usage: run.py --records DIR
"""Collect four frozen panels into an empty directory, without any external data."""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import platform
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from build import FLAGS, build
from readout import read
from scores import tune
from targets import HERE, PANELS, digest, jobs, require, roots, source


def processor():
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            k, _, v = line.partition(":")
            if k.strip() == "model name":
                return v.strip()
    return platform.processor() or platform.machine()


def compile_counter(path):
    subprocess.run(
        ["rustc", *FLAGS, "counter.rs", "-o", path.resolve()], check=True, cwd=HERE
    )


def execute(worker, job):
    packet = job.packet()
    process = subprocess.run([worker], input=packet, capture_output=True, check=True)
    require(process.stdout.startswith(packet), "worker header")
    ns = list(map(int, process.stderr.splitlines()))
    require(
        len(ns) == 1 + sum(1 + 2 * len(r) for *_, r in job.reads()) and min(ns) > 0,
        "worker clocks",
    )
    return process.stdout, struct.pack(f"<{len(ns)}Q", *ns)


def archive(folder, name, root, controls, worker):
    start = time.perf_counter()
    raw = folder / f"{name}.bin.gz"
    clock = folder / f"{name}.time.gz"
    content = hashlib.sha256()
    size = 0
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
        raw.open("xb") as binary,
        clock.open("xb") as timing,
        gzip.GzipFile("", mode="wb", fileobj=binary, compresslevel=3, mtime=0) as a,
        gzip.GzipFile("", mode="wb", fileobj=timing, compresslevel=3, mtime=0) as b,
    ):
        results = pool.map(lambda j: execute(worker, j), jobs(name, root, controls))
        for data, ns in results:
            content.update(data)
            size += len(data)
            a.write(data)
            b.write(ns)
    return {
        "seconds": time.perf_counter() - start,
        "payload_sha256": content.hexdigest(),
        "payload_bytes": size,
        "body": digest(raw),
        "timing": digest(clock),
    }


def collect(folder):
    from analyze import validate

    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()), "destination must be empty")
    salt = roots()
    info = {
        "system": platform.system(),
        "processor": processor(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "flags": FLAGS,
        "workers": 2,
        "synchronization": "Two worker processes at a time. One seed and both masks per process. Write outputs in input order and finish each panel before the next.",
        "contention": "Shared host. Timings are descriptive.",
        "source": source(),
        "roots": digest(HERE / "seeds.tsv"),
        "panels": {},
    }
    path = folder / "selected.tsv"
    controls = {}
    with tempfile.TemporaryDirectory(dir=folder.parent) as work:
        worker = Path(work).resolve() / "worker"
        counter = worker.with_name("counter")
        build(worker)
        compile_counter(counter)
        for name in PANELS:
            require(source() == info["source"], "source drift")
            if name != "development":
                require(digest(path) == info["controls"], "selection drift")
            result = archive(folder, name, salt[name], controls, worker)
            info["panels"][name] = result
            start = time.perf_counter()
            if name == "development":
                controls, _, selected = tune(
                    read(folder, name, salt[name], {}, counter)
                )
                with path.open("x") as f:
                    f.write(selected)
                info["controls"] = digest(path)
                info["tune_seconds"] = time.perf_counter() - start
            if name == "validation":
                validate(read(folder, name, salt[name], controls, counter), controls)
                info["validation_seconds"] = time.perf_counter() - start
            print(f"{name} completed in {result['seconds']:.2f} seconds", flush=True)
        require(
            source() == info["source"] and digest(path) == info["controls"],
            "final drift",
        )
    with (folder / "environment.json").open("x") as f:
        json.dump(info, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    collect(parser.parse_args().records)
