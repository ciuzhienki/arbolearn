# usage: collect.py --records DIR [--seeds FILE]
"""Collect the source-only study in order with a single CPU worker."""

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import panel
from panel import HERE, PANELS, digest, require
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
    cpu = Path("/proc/cpuinfo")
    if cpu.is_file():
        for line in cpu.read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def collect_one(folder, worker, name, root, selected):
    start = time.perf_counter()
    target = folder / f"{name}.bin.gz"
    h = hashlib.sha256()
    length = 0
    timings = dict.fromkeys(panel.TIMINGS, 0)
    with (
        target.open("xb") as raw,
        gzip.GzipFile(
            filename="", mode="wb", compresslevel=3, fileobj=raw, mtime=0
        ) as out,
    ):
        for job in panel.jobs(name, root):
            result = subprocess.run(
                [worker, *job.args(selected)],
                input=panel.PACK.pack(*job.seeds),
                capture_output=True,
                check=False,
            )
            require(result.returncode == 0, result.stderr.decode(errors="replace"))
            for stage, value in zip(panel.TIMINGS, result.stderr.split(), strict=True):
                timings[stage] += int(value)
            payload = result.stdout
            require(payload.startswith(job.header(selected)), "worker identity")
            out.write(payload)
            h.update(payload)
            length += len(payload)
    seconds = time.perf_counter() - start
    print(f"{name} complete in {seconds:.3f} seconds.", flush=True)
    return {
        "seconds": seconds,
        "sha256": digest(target),
        "payload_sha256": h.hexdigest(),
        "bytes": length,
        "stage_ns": timings,
    }


def collect(folder, seeds):
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()), "use an empty record directory")
    roots = panel.roots(seeds)
    env = {
        "arch": platform.machine(),
        "processor": processor(),
        "system": platform.system(),
        "python": platform.python_version(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "flags": FLAGS,
        "jobs": 1,
        "synchronization": "One source fit per process. Wait before the next fit and close each panel before continuing.",
        "contention": "Shared CPU. Elapsed time includes startup and compression. No speed comparison.",
        "source_sha256": panel.fingerprint(),
        "seed_sha256": digest(seeds),
        "panels": {},
    }
    selected = {}
    lock = folder / "selected.tsv"
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        worker = Path(tmp).resolve() / "worker"
        subprocess.run(
            ["rustc", *FLAGS, "worker.rs", "-o", worker], check=True, cwd=HERE
        )
        for name in PANELS:
            require(panel.fingerprint() == env["source_sha256"], "changed source")
            if name != "development":
                require(digest(lock) == env["selection_sha256"], "controls changed")
            info = collect_one(folder, worker, name, roots[name], selected)
            if name == "development":
                start = time.perf_counter()
                selected, _ = development(folder, roots[name])
                with lock.open("x") as file:
                    file.write(controls(selected))
                env["selection_sha256"] = digest(lock)
                env["selection_seconds"] = time.perf_counter() - start
            else:
                info["selection_sha256"] = env["selection_sha256"]
            env["panels"][name] = info
    require(
        env["source_sha256"] == panel.fingerprint()
        and env["seed_sha256"] == digest(seeds),
        "changed inputs",
    )
    with (folder / "environment.json").open("x") as file:
        file.write(json.dumps(env, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(usage="collect.py --records DIR [--seeds FILE]")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    args = parser.parse_args()
    try:
        collect(args.records, args.seeds)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
