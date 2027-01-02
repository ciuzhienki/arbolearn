# usage: python3 -BS study_triangle.py --records DIR [--build DIR] [--retrained]
"""Prepare or repeat all fits, then recheck every paired inference result."""

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "lag"))
import build
import drive
import recheck
from clocks import costs
from design_triangle import HERE, LAG, PRIOR, d, jobs, require
from tables import Report

PANEL = "screen"


def manifest():
    files = {
        HERE / "protocol.md",
        HERE / "rust.sha256",
        HERE / "seeds.sha256",
        HERE / "worker.sha256",
        LAG / "dispatch.py",
        LAG / "rust.sha256",
        PRIOR,
        *HERE.glob("*.py"),
    }
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and Path(path).resolve().is_relative_to(HERE.parent):
            files.add(Path(path).resolve())
    return build.manifest(files)


def source():
    build.verify()
    saved = (HERE / "rust.sha256").read_text()
    paths = [build.ROOT / line.split("  ", 1)[1] for line in saved.splitlines()]
    require(saved == build.manifest(paths), "Rust source mismatch")
    require(
        manifest() == (HERE / "source.sha256").read_text(), "analysis source mismatch"
    )
    return d.digest(HERE / "source.sha256")


def packet(worker):
    return {
        "source": source(),
        "panel": PANEL,
        "worker": worker,
        "dispatch": d.digest(LAG / "dispatch.py"),
        "jobs": list(jobs()),
    }


def metadata(folder, plan):
    files = recheck.files(PANEL)
    require({p.name for p in folder.iterdir()} == set(files), "archive contents")
    data, clock, run = files
    info = json.loads((folder / run).read_text())
    for k, v in plan.items():
        if k != "jobs":
            require(info[k] == v, "metadata mismatch")
    require(
        info["data"] == d.digest(folder / data)
        and info["cost"] == d.digest(folder / clock),
        "record digests",
    )
    require(
        info["plan"] == hashlib.sha256(d.jsonline(plan).encode()).hexdigest()
        and info["n"] == len(plan["jobs"]),
        "wrong packet",
    )
    require(
        all(
            type(info[k]) is int and info[k] > 0
            for k in ("workers", "elapsed", "rss_kib", "children", "parent")
        )
        and info["workers"] <= 32,
        "worker measurements",
    )
    return "".join(f"{d.digest(folder / p)}  {p}\n" for p in sorted(files))


def review(folder, plan):
    start = perf_counter_ns()
    archives = metadata(folder, plan)
    identity = hashlib.sha256()
    sample, clock, _ = recheck.files(PANEL)
    results = Report()
    timers = []
    with (
        gzip.open(folder / sample, "rt") as fits,
        (folder / clock).open() as costs_file,
    ):
        for (task, i, request), line, time in zip(
            plan["jobs"], fits, costs_file, strict=True
        ):
            _, raw = json.loads(line)
            _, _, timer = json.loads(time)
            require(
                line == d.jsonline([request, raw]) and set(raw) == {"data", "model"},
                "wrong inputs, order, or record",
            )
            require(time == d.jsonline([task, i, timer]), "timer order")
            identity.update(line.encode())
            results.record(task, request, raw)
            timers.append((task, request["witness"], timer))
    stamp = perf_counter_ns()
    tables = results.finish()
    tables["costs.tsv"] = costs(timers)
    tables["records.sha256"] = archives
    tables["observations.sha256"] = f"{identity.hexdigest()}  {PANEL}.jsonl\n"
    print(
        "scoring_ns",
        results.score_ns,
        "tables_ns",
        perf_counter_ns() - stamp,
        "review_ns",
        perf_counter_ns() - start,
        file=sys.stderr,
    )
    return tables


def execute(args):
    worker = (HERE / "worker.sha256").read_text().split()[0]
    if args.build:
        require(
            (args.build / "inputs.sha256").read_bytes()
            == (HERE / "rust.sha256").read_bytes(),
            "changed build",
        )
        actual = d.digest(args.build / "worker")
        require(args.retrained or actual == worker, "unregistered worker")
        worker = actual
    elif args.retrained:
        worker = json.loads((args.records / "screen.json").read_text())["worker"]
    plan = packet(worker)
    if args.prepare:
        require(args.build is not None, "packet needs a worker")
        drive.bundle(args.prepare, args.build / "worker", plan)
        return
    if args.build and not (args.records / "screen.json").exists():
        with tempfile.TemporaryDirectory(dir=args.build) as tmp:
            folder = Path(tmp) / PANEL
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
                stdout=sys.stderr,
            )
    tables = review(args.records, plan)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for name, content in tables.items():
            (args.write / name).write_text(content)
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
