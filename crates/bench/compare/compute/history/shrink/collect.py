# usage: collect.py --records DIR [--jobs N] [--seeds FILE]
"""Run the shrinkage comparison in a fresh output directory."""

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

import data
from data import BUDGETS, HERE, PANELS, digest, require
from review import controls, development

FLAGS = [
    "--edition",
    "2024",
    "-Dwarnings",
    "-C",
    "opt-level=3",
    "-C",
    "codegen-units=1",
]


def processor():
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def collect_panel(worker, folder, name, root, count):
    rules = data.fixed()

    def execute(job):
        args = job.arguments()
        args[3:3] = [rules[job.task, t] for t in BUDGETS]
        payload = subprocess.check_output([str(worker), *args])
        require(payload.startswith(data.header(job)), "worker job mismatch")
        return payload

    start = time.perf_counter()
    target = folder / f"{name}.bin.gz"
    checksum = hashlib.sha256()
    size = 0
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool,
        target.open("xb") as raw,
        gzip.GzipFile(
            filename="", mode="wb", compresslevel=3, fileobj=raw, mtime=0
        ) as archive,
    ):
        for payload in pool.map(execute, data.jobs(name, root)):
            checksum.update(payload)
            size += len(payload)
            archive.write(payload)
    seconds = time.perf_counter() - start
    print(f"{name} complete in {seconds:.3f} seconds.", flush=True)
    return {
        "seconds": seconds,
        "sha256": digest(target),
        "payload_sha256": checksum.hexdigest(),
        "bytes": size,
    }


def collect(folder, count, seeds):
    require(count > 0, "jobs must be positive")
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()), "collection requires an empty output directory")
    roots = data.roots(seeds)
    env = {
        "arch": platform.machine(),
        "processor": processor(),
        "system": platform.system(),
        "python": platform.python_version(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "flags": FLAGS,
        "jobs": count,
        "synchronization": "One task and pair per process. Join ordered output before each subsequent panel.",
        "contention": "Shared CPU. Timings include process startup and compression. No speed comparison.",
        "source_sha256": data.source(),
        "seed_sha256": digest(seeds),
        "panels": {},
    }
    selected = folder / "selected.tsv"
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        worker = Path(tmp).resolve() / "worker"
        subprocess.run(
            ["rustc", *FLAGS, "worker.rs", "-o", worker], check=True, cwd=HERE
        )
        for name in PANELS:
            require(
                data.source() == env["source_sha256"],
                "source changed during collection",
            )
            if name != "development":
                require(
                    digest(selected) == env["selection_sha256"], "selection changed"
                )
            info = collect_panel(worker, folder, name, roots[name], count)
            if name == "development":
                start = time.perf_counter()
                chosen, _ = development(folder, roots[name])
                with selected.open("x") as file:
                    file.write(controls(chosen))
                env["selection_sha256"] = digest(selected)
                env["development_seconds"] = time.perf_counter() - start
            else:
                info["selection_sha256"] = env["selection_sha256"]
            env["panels"][name] = info
    require(
        data.source() == env["source_sha256"] and digest(seeds) == env["seed_sha256"],
        "input changed",
    )
    with (folder / "environment.json").open("x") as file:
        file.write(json.dumps(env, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(
        usage="collect.py --records DIR [--jobs N] [--seeds FILE]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    args = parser.parse_args()
    try:
        collect(args.records, args.jobs, args.seeds)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
