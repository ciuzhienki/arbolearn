"""Collect one registered batch. Peak resident memory uses fresh worker processes."""

import argparse
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import build


def executable(work):
    worker, manifest = work / "reuse", work / "build.json"
    if worker.is_file() and manifest.is_file():
        info = json.loads(manifest.read_bytes())
        if info == {
            "sha256": build.digest(worker),
            "rustc": build.compiler(),
            "sources": build.binary_sources(),
        }:
            return worker
    build.build(work)
    return worker


def peaks(worker):
    arms = ("reverse", "serial", "static", "equal", "repack")
    for epoch in range(5):
        for name in ("local", "fleet", "last", "depot", "mixed"):
            prices = subprocess.check_output([worker, "prices", name, str(epoch)])
            for entry in ("table", "street"):
                for arm in arms[epoch:] + arms[:epoch]:
                    yield subprocess.check_output(
                        [worker, "peak", name, str(epoch), entry, arm],
                        input=prices if entry == "table" else b"",
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 1:
        parser.error("pin the process to one available CPU")
    mode = "pilot" if args.pilot else "bench"
    records = args.records
    if records.exists():
        parser.error("use a new records directory")
    sources = build.inputs()
    worker = executable(args.work.resolve())
    cpu = next(
        (
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name") and ":" in s
        ),
        platform.machine(),
    )
    meta = {
        "cpu": cpu,
        "mode": mode,
        "machine": platform.machine(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "rustc": build.compiler(),
        "worker": build.digest(worker),
        "inputs": sources,
        "affinity": affinity,
        "nice": os.nice(0),
        "utc": datetime.now(UTC).isoformat(),
    }
    records.mkdir(parents=True)
    start = perf_counter()
    with (records / "blocks.tsv").open("xb") as f:
        subprocess.run([worker, mode], check=True, stdout=f)
    meta["elapsed"] = perf_counter() - start
    if not args.pilot:
        start = perf_counter()
        with (records / "peaks.tsv").open("xb") as f:
            f.writelines(peaks(worker))
        meta["peak_elapsed"] = perf_counter() - start
    if sources != build.inputs() or meta["worker"] != build.digest(worker):
        raise ValueError("inputs changed during collection")
    meta["records"] = {path.name: build.digest(path) for path in records.glob("*.tsv")}
    (records / "run.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(mode, "batch seconds", round(meta["elapsed"], 3))


if __name__ == "__main__":
    main()
