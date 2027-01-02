# usage: run.py --records DIR [--seeds FILE]
"""Collect independent panels in seed order and lock development choices first."""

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

import design as d
from design import digest, require
from screen import collect


def panel(folder, worker, name, root, controls):
    start = time.perf_counter()
    path = folder / f"{name}.bin.gz"
    checksum = hashlib.sha256()
    ns = {task: {t: dict.fromkeys(d.TIMERS, 0) for t in d.BUDGETS} for task in d.TASKS}
    info = {"ns": ns}

    def execute(job):
        proc = subprocess.run(
            [worker, *map(str, job.args(controls))], capture_output=True, check=True
        )
        require(proc.stdout.startswith(job.header(controls)), "wrong job")
        return job.fit.task, proc.stdout, iter(map(int, proc.stderr.split()))

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=d.e.WORKERS) as pool,
        path.open("xb") as raw,
        gzip.GzipFile(
            fileobj=raw, filename="", mode="wb", compresslevel=3, mtime=0
        ) as stream,
    ):
        for task, payload, times in pool.map(execute, d.jobs(name, root)):
            for key in ("table_bytes", "batch_bytes"):
                n = next(times)
                require(info.setdefault(key, n) == n, "layout mismatch")
            for row in ns[task].values():
                for k in row:
                    row[k] += next(times)
            require(next(times, None) is None, "extra timings")
            checksum.update(payload)
            stream.write(payload)
    info.update(
        seconds=time.perf_counter() - start,
        sha256=digest(path),
        payload_sha256=checksum.hexdigest(),
    )
    print(f"{name} completed in {info['seconds']:.3f} seconds.", flush=True)
    return info


def run(folder, seeds):
    folder.mkdir(exist_ok=True, parents=True)
    require(not any(folder.iterdir()), "use an empty directory")
    roots = d.roots(seeds)
    env = {
        "arch": platform.machine(),
        "processor": collect.processor(),
        "system": platform.system(),
        "python": platform.python_version(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "jobs": d.e.WORKERS,
        "flags": collect.FLAGS,
        "source_sha256": d.source(),
        "seeds_sha256": digest(seeds),
        "contention": "Shared CPU. Component times include contention.",
        "synchronization": "Ordered fits with a worker join after every panel.",
        "panels": {},
    }
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        worker = Path(tmp).resolve() / "worker"
        subprocess.run(
            ["rustc", *collect.FLAGS, "worker.rs", "-o", worker], cwd=d.HERE, check=True
        )
        controls = {}
        lock = folder / "selected.tsv"
        for name, root in roots.items():
            require(d.source() == env["source_sha256"], "source drift")
            if name != "development":
                require(env["fixed_sha256"] == digest(lock), "changed fixed choices")
            env["panels"][name] = panel(folder, worker, name, root, controls)
            if name == "development":
                start = time.perf_counter()
                controls, _ = d.develop(folder, root)
                with lock.open("x") as f:
                    f.write(d.lock(controls))
                env.update(
                    control_seconds=time.perf_counter() - start,
                    fixed_sha256=digest(lock),
                )
                print(f"Control digest {env['fixed_sha256']}", flush=True)
    require(
        d.source() == env["source_sha256"] and digest(seeds) == env["seeds_sha256"],
        "input drift",
    )
    with (folder / "environment.json").open("x") as f:
        f.write(json.dumps(env, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(usage="run.py --records DIR [--seeds FILE]")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=d.HERE / "seeds.tsv")
    args = parser.parse_args()
    try:
        run(args.records, args.seeds)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
