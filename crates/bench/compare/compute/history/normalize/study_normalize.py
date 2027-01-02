# usage: python3 -BS study_normalize.py --records DIR [--build DIR] [--retrained]
"""Run the frozen jobs or recheck the three files from the CPU screen."""

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from normalize_design import HERE, LAG, PRIOR, d, jobs, require

# isort: split
import build
import drive
import recheck
from report import Report
from study_triangle import metadata


def manifest():
    paths = {
        HERE / "protocol.md",
        HERE / "rust.sha256",
        HERE / "seeds.sha256",
        HERE / "worker.sha256",
        LAG / "dispatch.py",
        PRIOR,
        *HERE.glob("*.py"),
    }
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and Path(path).resolve().is_relative_to(HERE.parents[1]):
            paths.add(Path(path).resolve())
    return build.manifest(paths)


def packet(worker):
    saved = (HERE / "rust.sha256").read_text()
    sources = [build.ROOT / line.split("  ", 1)[1] for line in saved.splitlines()]
    require(saved == build.manifest(sources), "Rust inputs changed")
    require(manifest() == (HERE / "source.sha256").read_text(), "study files changed")
    return {
        "source": d.digest(HERE / "source.sha256"),
        "worker": worker,
        "panel": "screen",
        "dispatch": d.digest(LAG / "dispatch.py"),
        "jobs": list(jobs()),
    }


def review(folder, plan):
    files = metadata(folder, plan)
    identity = hashlib.sha256()
    report = Report()
    with (
        gzip.open(folder / "screen.jsonl.gz", "rt") as data,
        (folder / "screen.cost").open() as costs,
    ):
        for (task, index, req), line, clock in zip(
            plan["jobs"], data, costs, strict=True
        ):
            _, result = json.loads(line)
            _, _, timer = json.loads(clock)
            require(line == d.jsonline([req, result]), "job order or replay request")
            require(clock == d.jsonline([task, index, timer]), "misaligned timing")
            identity.update(line.encode())
            report.record(task, req, result, timer)
    return report.tables() | {
        "records.sha256": files,
        "observations.sha256": f"{identity.hexdigest()}  screen.jsonl\n",
    }


def execute(args):
    worker = (HERE / "worker.sha256").read_text().split()[0]
    if args.build:
        require(
            (args.build / "inputs.sha256").read_bytes()
            == (HERE / "rust.sha256").read_bytes(),
            "changed compiler inputs",
        )
        binary = d.digest(args.build / "worker")
        require(args.retrained or worker == binary, "worker mismatch")
        worker = binary
    elif args.retrained:
        worker = json.loads((args.records / "screen.json").read_text())["worker"]
    plan = packet(worker)
    if args.prepare:
        require(args.build is not None, "missing worker")
        drive.bundle(args.prepare, args.build / "worker", plan)
        return
    if args.build and not (args.records / "screen.json").exists():
        with tempfile.TemporaryDirectory(dir=args.build) as tmp:
            folder = Path(tmp) / "packet"
            drive.bundle(folder, args.build / "worker", plan)
            subprocess.run(
                [
                    sys.executable,
                    "-BS",
                    folder / "dispatch.py",
                    folder,
                    args.records,
                    "--workers",
                    str(args.workers),
                ],
                check=True,
            )
    tables = review(args.records, plan)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for name, body in tables.items():
            (args.write / name).write_text(body)
    else:
        recheck.compare(tables, HERE, args.retrained)
    print(tables["summary.tsv"], end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--retrained", action="store_true")
    group.add_argument("--write", type=Path)
    execute(parser.parse_args())
