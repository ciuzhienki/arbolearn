"""Build the learning-only worker and collect each phase after checking its predecessor."""

import argparse
import gzip
import json
import os
import platform
import resource
import subprocess
import tempfile
import time
from pathlib import Path

from audit import inspect, select
from world import HERE, ROOT, jobs, require, seeds, sha, sources

FLAGS = ["--edition=2024", "-Copt-level=3", "-Ccodegen-units=1"]
LIB = ["--crate-type=rlib", "--crate-name", "arbolearn", "--cfg", 'feature="learning"']


def build(folder):
    deps = folder / "lib.d"
    lib = folder / "libarbolearn.rlib"
    exe = folder / "worker"
    subprocess.run(
        ["rustc", *FLAGS, *LIB, f"--emit=dep-info={deps},link={lib}", "src/lib.rs"],
        cwd=ROOT,
        check=True,
    )
    verify_deps(deps)
    subprocess.run(
        [
            "rustc",
            *FLAGS,
            "-Cstrip=symbols",
            "--extern",
            f"arbolearn={lib}",
            "-o",
            exe,
            (HERE / "worker.rs").relative_to(ROOT),
        ],
        cwd=ROOT,
        check=True,
    )
    return exe


def verify_deps(deps):
    actual = set(deps.read_text().splitlines()[0].split(": ", 1)[1].split())
    declared = {
        line.split("  ")[1]
        for line in (HERE / "source.sha256").read_text().splitlines()
    }
    require(
        actual == {v for v in declared if v.startswith("src/")},
        "learning crate source mismatch",
    )


def stamps():
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (
        time.perf_counter_ns(),
        time.process_time_ns(),
        round(1e9 * (child.ru_utime + child.ru_stime)),
    )


def elapsed(start):
    return [new - old for new, old in zip(stamps(), start, strict=True)]


def collect(folder, exe, roots):
    source = sources()
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()), "records directory must be empty")
    model = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith(("model name", "Hardware", "Processor"))
    )
    info = {
        "arch": platform.machine(),
        "cpu": model,
        "kernel": platform.release(),
        "python": platform.python_version(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "flags": [*FLAGS, *LIB, "-Cstrip=symbols (worker)"],
        "source": source,
        "worker": sha(exe.read_bytes()),
        "threads": 1,
        "nice": os.nice(0),
        "sync": "Synchronous worker per phase. Shared Linux host without isolation.",
        "phases": {},
    }
    start = stamps()
    selected = folder / "selected.tsv"
    for name, key in roots.items():
        require(
            source == sources() and info["worker"] == sha(exe.read_bytes()),
            "input changed",
        )
        if name != "develop":
            require(info["selected"] == sha(selected.read_bytes()), "control changed")
        mark = stamps()
        samples = b"".join(raw for _, raw in jobs(name, key))
        (folder / f"{name}.input").write_bytes(samples)
        init = elapsed(mark)
        mark = stamps()
        output = subprocess.check_output([exe], input=samples)
        worker = elapsed(mark)
        mark = stamps()
        (folder / f"{name}.bin.gz").write_bytes(
            gzip.compress(output, mtime=0, compresslevel=3)
        )
        packing = elapsed(mark)
        mark = stamps()
        groups, payload, error = inspect(name, key, samples, output)
        if name == "develop":
            selected.write_text(select(groups))
            info["selected"] = sha(selected.read_bytes())
        info["phases"][name] = {
            "input_ns": init,
            "worker_ns": worker,
            "packing_ns": packing,
            "audit_ns": elapsed(mark),
            "payload": payload,
            "max_error": error,
        }
        info["total_ns"] = elapsed(start)
        (folder / "environment.json").write_text(
            json.dumps(info, indent=2, sort_keys=True) + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    args = parser.parse_args()
    os.nice(max(0, 15 - os.nice(0)))
    sources()
    args.records.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.records.parent) as build_dir:
        collect(args.records, build(Path(build_dir).resolve()), seeds())


if __name__ == "__main__":
    main()
