# usage: collect.py --records DIR [--jobs N] [--seeds FILE]
"""Rebuild every observation in a fresh directory from source and committed seeds."""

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

from records import HERE, PANELS, digest, jobs, require, roots, source
from review import controls, groups, select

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


def panel(worker, folder, name, count, root):
    def execute(job):
        data = subprocess.check_output([str(worker), *job.arguments()])
        require(data.startswith(job.header()), "worker job mismatch")
        return data

    start = time.perf_counter()
    target = folder / f"{name}.bin.gz"
    checksum = hashlib.sha256()
    size = 0
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool,
        target.open("xb") as raw,
        gzip.GzipFile(
            filename="", mode="wb", compresslevel=3, fileobj=raw, mtime=0
        ) as stream,
    ):
        for data in pool.map(execute, jobs(name, root)):
            checksum.update(data)
            stream.write(data)
            size += len(data)
    result = {
        "seconds": time.perf_counter() - start,
        "bytes": size,
        "payload_sha256": checksum.hexdigest(),
        "sha256": digest(target),
    }
    print(f"{name} complete in {result['seconds']:.3f} seconds.", flush=True)
    return result


def collect(folder, count, seed_file):
    require(count > 0, "jobs must be positive")
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()), "collection requires an empty output directory")
    seeds = roots(seed_file)
    environment = {
        "arch": platform.machine(),
        "processor": processor(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "flags": FLAGS,
        "system": platform.system(),
        "python": platform.python_version(),
        "jobs": count,
        "synchronization": "One process per seed pair and task. Join the ordered output of each panel before the next.",
        "contention": "Shared CPU. Collection includes process startup and compression. No timing comparison.",
        "source_sha256": source(),
        "seeds_sha256": digest(seed_file),
        "panels": {},
    }
    selection = folder / "selected.tsv"
    with tempfile.TemporaryDirectory(dir=folder.parent) as scratch:
        worker = Path(scratch).resolve() / "history"
        subprocess.run(
            ["rustc", *FLAGS, "history.rs", "-o", worker], cwd=HERE, check=True
        )
        for name in PANELS:
            require(
                source() == environment["source_sha256"],
                "source changed during collection",
            )
            if name != "development":
                require(
                    digest(selection) == environment["selection_sha256"],
                    "selection changed",
                )
            info = panel(worker, folder, name, count, seeds[name])
            if name == "development":
                start = time.perf_counter()
                dev, *_ = groups(folder, seeds, ("development",))
                selected = controls(select(dev))
                with selection.open("x") as file:
                    file.write(selected)
                environment["selection_sha256"] = digest(selection)
                environment["development_seconds"] = time.perf_counter() - start
            else:
                info["selection_sha256"] = environment["selection_sha256"]
            environment["panels"][name] = info
    require(
        source() == environment["source_sha256"], "source changed during collection"
    )
    require(
        digest(seed_file) == environment["seeds_sha256"],
        "seeds changed during collection",
    )
    with (folder / "environment.json").open("x") as file:
        file.write(json.dumps(environment, indent=2, sort_keys=True) + "\n")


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
