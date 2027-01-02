# usage: python3 -BS collect.py WORKER DIRECTORY PANEL [--jobs N] [--seeds FILE]
"""Train all readouts for one panel. Complete development and validation before either new panel."""

import argparse
import hashlib
import json
import lzma
import os
import platform
import resource
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import build
from records import (
    HERE,
    PANELS,
    TASKS,
    canonical,
    development,
    digest,
    identity,
    packed,
    require,
    seeds,
    validation,
    verify,
)


def machine():
    cpu = platform.processor()
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    require(cpu, "please record the processor model")
    return {
        "architecture": platform.machine(),
        "processor": cpu,
        "rustc": subprocess.check_output(["rustc", "-V"], text=True).strip(),
        "cargo": subprocess.check_output(["cargo", "-V"], text=True).strip(),
        "python": platform.python_version(),
    }


def one(executable, replay, initial, tables):
    request = canonical({"replay": replay, "initial": initial, "tables": tables})
    raw = subprocess.check_output(
        [
            executable,
            "--ignored",
            "--exact",
            "stream::collect",
            "--nocapture",
            "--test-threads=1",
        ],
        input=request,
        env=dict(
            os.environ,
            RAYON_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        ),
    )
    rows = [line[7:] for line in raw.splitlines() if line.startswith(b"stream,")]
    for task, line in zip(TASKS, rows, strict=True):
        identity(json.loads(line), task, replay, initial)
    return b"\n".join(rows) + b"\n"


def checks(folder, panel, bases):
    if panel == "development":
        return {}
    plan = development(folder, bases)
    require(
        canonical(plan) == (folder / "development.json").read_bytes(),
        "development changed",
    )
    if panel != "validation":
        controls = validation(folder, bases, plan)
        require(
            canonical(controls) == (folder / "validation.json").read_bytes(),
            "validation changed",
        )
    return packed(plan["tables"])


def train(executable, folder, panel, jobs, bases):
    folder.mkdir(parents=True, exist_ok=True)
    tables = checks(folder, panel, bases)
    metadata = machine() | {
        "source": digest(executable.parent / "inputs.sha256"),
        "worker": digest(executable),
        "panel": panel,
        "jobs": jobs,
        "templates": digest(folder / "development.json") if tables else None,
        "selection": digest(folder / "validation.json")
        if panel in ("a", "b")
        else None,
        "seeds": PANELS[panel],
    }
    first, second = bases[panel]

    def run(offset):
        return one(executable, first + offset, second + offset, tables)

    start = time.monotonic()
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = time.process_time()
    path = folder / f"{panel}.jsonl.xz"
    with lzma.open(path, "xb", preset=1) as stream, ThreadPoolExecutor(jobs) as workers:
        pairs = workers.map(run, range(1, PANELS[panel] + 1, 2))
        for i, payload in enumerate(pairs, 1):
            stream.write(payload)
            if i % 8 == 0:
                print(
                    panel,
                    "seeds",
                    i * 2,
                    "wall_s",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )

    final = resource.getrusage(resource.RUSAGE_CHILDREN)
    metadata.update(
        wall_s=time.monotonic() - start,
        controller_s=time.process_time() - cpu,
        child_user_s=final.ru_utime - usage.ru_utime,
        child_system_s=final.ru_stime - usage.ru_stime,
        sha256=digest(path),
    )
    if panel in ("development", "validation"):
        plan = development(folder, bases)
        content = plan if panel == "development" else validation(folder, bases, plan)
        with (folder / f"{panel}.json").open("xb") as out:
            out.write(canonical(content))
    with (folder / f"{panel}-cost.json").open("xb") as out:
        out.write(canonical(metadata))
    print(panel, "sha256", metadata["sha256"], "seconds", metadata["wall_s"])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="python3 -BS collect.py WORKER DIRECTORY PANEL [--jobs N] [--seeds FILE]",
    )
    parser.add_argument("worker", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    executable = args.worker.resolve(strict=True)
    inputs = executable.parent / "inputs.sha256"
    verify(HERE / "worker.sha256", executable.parent)
    require(
        hashlib.sha256(build.fingerprint()).hexdigest() == digest(inputs), "stale build"
    )
    verify(HERE / "collector.sha256", HERE)
    if args.panel in ("a", "b"):
        verify(HERE / "analysis.sha256", HERE)
    train(executable, args.directory, args.panel, args.jobs, seeds(args.seeds))


if __name__ == "__main__":
    main()
