# usage: train.py --records DIR [--seeds FILE]
"""Collect a new study without reading archived measurements."""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import experiment as e
from experiment import digest, require
from screen import collect


def panel(worker, folder, name, root, controls):
    start = time.perf_counter()
    path = folder / f"{name}.bin.gz"
    checksum = hashlib.sha256()
    info = {"ns": {}}

    def execute(job):
        proc = subprocess.run(
            [worker, *map(str, job.args(controls))], capture_output=True, check=True
        )
        require(proc.stdout.startswith(job.header(controls)), "worker output")
        return job.task, proc.stdout, proc.stderr.split()

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=e.WORKERS) as pool,
        path.open("xb") as raw,
        gzip.GzipFile(
            fileobj=raw, filename="", mode="wb", mtime=0, compresslevel=3
        ) as stream,
    ):
        for task, record, times in pool.map(execute, e.jobs(name, root)):
            if task not in info["ns"]:
                info["ns"][task] = {
                    t: dict.fromkeys(e.TIMERS, 0) for t in e.records.BUDGETS
                }
            ns = iter(map(int, times))
            size = next(ns)
            require(info.setdefault("table_bytes", size) == size, "table layout")
            for row in info["ns"][task].values():
                for key in row:
                    row[key] += next(ns)
            require(next(ns, None) is None, "extra timers")
            stream.write(record)
            checksum.update(record)
    info.update(
        seconds=time.perf_counter() - start,
        sha256=digest(path),
        payload_sha256=checksum.hexdigest(),
    )
    print(f"{name} complete in {info['seconds']:.3f} seconds.", flush=True)
    return info


def train(folder, seeds):
    folder.mkdir(exist_ok=True, parents=True)
    require(not any(folder.iterdir()), "use an empty directory")
    roots = e.roots(seeds)
    env = {
        "arch": platform.machine(),
        "system": platform.system(),
        "processor": collect.processor(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "flags": collect.FLAGS,
        "python": platform.python_version(),
        "jobs": e.WORKERS,
        "contention": "Shared CPU. Elapsed times include contention.",
        "synchronization": "Consume fits in seed order and join all workers before the next panel.",
        "source_sha256": e.fingerprint(),
        "seeds_sha256": digest(seeds),
        "panels": {},
    }
    with tempfile.TemporaryDirectory(dir=folder.parent) as scratch:
        worker = Path(scratch).resolve() / "worker"
        subprocess.run(
            ["rustc", *collect.FLAGS, "worker.rs", "-o", worker], cwd=e.HERE, check=True
        )
        controls = (0, 0)
        lock = folder / "selected.tsv"
        for name, root in roots.items():
            require(e.fingerprint() == env["source_sha256"], "source drift")
            if name != "development":
                require(digest(lock) == env["fixed_sha256"], "control drift")
            env["panels"][name] = panel(worker, folder, name, root, controls)
            if name == "development":
                start = time.perf_counter()
                controls, _ = e.calibrate(folder, name, root)
                with lock.open("x") as file:
                    file.write(e.lock(controls))
                env["fixed_sha256"] = digest(lock)
                env["control_seconds"] = time.perf_counter() - start
                print(f"Control digest {env['fixed_sha256']}", flush=True)
        require(
            digest(seeds) == env["seeds_sha256"]
            and e.fingerprint() == env["source_sha256"],
            "input drift",
        )
    with (folder / "environment.json").open("x") as file:
        file.write(json.dumps(env, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(usage="train.py --records DIR [--seeds FILE]")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=e.HERE / "seeds.tsv")
    args = parser.parse_args()
    try:
        train(args.records, args.seeds)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
