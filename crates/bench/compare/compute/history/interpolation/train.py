# usage: train.py --records DIR [--history DIR] [--seeds FILE]
"""Collect both new panels only after reconstructing a passing screen."""

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import study
from screen import HERE, collect, digest, require, screen


def run(folder, history, seeds):
    folder.mkdir(exist_ok=True, parents=True)
    require(not any(folder.iterdir()), "use an empty directory")
    source = study.fingerprint()
    env = {
        "arch": platform.machine(),
        "processor": collect.processor(),
        "python": platform.python_version(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "flags": collect.FLAGS,
        "jobs": 1,
        "system": platform.system(),
        "synchronization": "Join each worker before starting the next fit and panel.",
        "contention": "Shared CPU. Timings include contention.",
        "panels": {},
        "source_sha256": source,
        "seeds_sha256": digest(seeds),
    }
    roots = study.roots(seeds)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        passes, result = screen(history or Path(tmp) / "history", history is None)
        require(
            passes and result == (HERE / "screen.tsv").read_text(), "screen mismatch"
        )
        choices = study.controls()
        worker = Path(tmp).resolve() / "worker"
        subprocess.run(
            ["rustc", *collect.FLAGS, "worker.rs", "-o", worker], cwd=HERE, check=True
        )
        for name, root in roots.items():
            require(source == study.fingerprint(), "changed source")
            start = time.perf_counter()
            path = folder / f"{name}.bin.gz"
            h = hashlib.sha256()
            times = {
                task: {t: dict.fromkeys(study.TIMERS, 0) for t in study.records.BUDGETS}
                for task in study.panel.SOURCES
            }
            with (
                path.open("xb") as file,
                gzip.GzipFile(
                    fileobj=file, filename="", mode="wb", compresslevel=3, mtime=0
                ) as out,
            ):
                for job in study.jobs(name, root):
                    args = [
                        worker,
                        job.task,
                        str(job.replay),
                        str(job.initial),
                        *map(str, study.indices(job, choices)),
                        "audit" if job.pair == 0 else "run",
                    ]
                    proc = subprocess.run(args, capture_output=True, check=True)
                    require(
                        proc.stdout.startswith(study.header(job, choices)),
                        "worker header",
                    )
                    ns = iter(map(int, proc.stderr.split()))
                    size = next(ns)
                    require(env.setdefault("table_bytes", size) == size, "table layout")
                    for timers in times[job.task].values():
                        for k in timers:
                            timers[k] += next(ns)
                    require(next(ns, None) is None, "extra timer")
                    out.write(proc.stdout)
                    h.update(proc.stdout)
            elapsed = time.perf_counter() - start
            env["panels"][name] = {
                "seconds": elapsed,
                "sha256": digest(path),
                "payload_sha256": h.hexdigest(),
                "ns": times,
            }
            print(f"{name} collected in {elapsed:.3f} seconds.", flush=True)
    require(
        study.fingerprint() == source and digest(seeds) == env["seeds_sha256"],
        "input drift",
    )
    with (folder / "environment.json").open("x") as file:
        file.write(json.dumps(env, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        usage="train.py --records DIR [--history DIR] [--seeds FILE]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    args = parser.parse_args()
    try:
        run(args.records, args.history, args.seeds)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
