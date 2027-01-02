# usage: python3 -BS study_additive.py --records DIR [--build DIR] [--retrained]
"""Reconstruct the screen histories and compare their records with the frozen tables."""

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from additive_design import DUEL, HERE, LAG, SYSTEM, jobs, require
from additive_tables import STREAM, Report

# isort: split
from dispatch import digest, line

ROOT = HERE.parents[5]


def manifest(paths, root):
    return "".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in sorted(paths))


def sources():
    paths = {
        HERE / name
        for name in (
            "protocol.md",
            "worker.sha256",
            "seeds.sha256",
            "rust.sha256",
        )
    }
    return manifest(
        paths
        | set(HERE.glob("*.py"))
        | {
            LAG / "dispatch.py",
            SYSTEM / "replay.py",
            STREAM / "records.py",
            STREAM / "intervals.py",
            DUEL / "costs.tsv",
            DUEL / "duel_design.py",
            DUEL / "check_duel.py",
        },
        ROOT,
    )


def packet(worker):
    rust = (HERE / "rust.sha256").read_text()
    require(
        rust
        == manifest([ROOT / row.split("  ", 1)[1] for row in rust.splitlines()], ROOT),
        "Rust sources changed",
    )
    require((HERE / "source.sha256").read_text() == sources(), "study changed")
    return {
        "worker": worker,
        "source": digest(HERE / "source.sha256"),
        "dispatch": digest(LAG / "dispatch.py"),
        "panel": "screen",
        "jobs": jobs(),
    }


def bundle(path, binary, plan):
    path.mkdir(parents=True, exist_ok=False)
    shutil.copy2(binary, path / "worker")
    shutil.copyfile(LAG / "dispatch.py", path / "dispatch.py")
    (path / "plan.json").write_text(line(plan))


def review(folder, plan):
    files = sorted(folder.iterdir())
    require(
        [p.name for p in files] == ["screen.cost", "screen.json", "screen.jsonl.gz"],
        "archive contents",
    )
    info = json.loads(files[1].read_text())
    require(all(info[k] == v for k, v in plan.items() if k != "jobs"), "metadata")
    require(
        info["plan"] == hashlib.sha256(line(plan).encode()).hexdigest(), "wrong packet"
    )
    require(
        info["data"] == digest(files[2]) and info["cost"] == digest(files[0]),
        "record digest",
    )
    require(
        all(
            type(info[k]) is int and info[k] > 0
            for k in ("elapsed", "workers", "parent", "children", "rss_kib")
        )
        and info["n"] == len(plan["jobs"]),
        "run totals",
    )
    identity = hashlib.sha256()
    report = Report()
    with gzip.open(files[2], "rt") as data, files[0].open() as timers:
        for (task, i, req), body, clock in zip(plan["jobs"], data, timers, strict=True):
            _, out = json.loads(body)
            _, _, time = json.loads(clock)
            require(
                line([req, out]) == body and line([task, i, time]) == clock,
                "wrong replay or order",
            )
            identity.update(body.encode())
            report.add(task, req, out, time)
    return report.tables() | {
        "records.sha256": manifest(files, folder),
        "observations.sha256": f"{identity.hexdigest()}  screen.jsonl\n",
    }


def execute(args):
    worker = (HERE / "worker.sha256").read_text().split()[0]
    if args.build:
        require(
            (args.build / "inputs.sha256").read_text()
            == (HERE / "rust.sha256").read_text(),
            "worker inputs",
        )
        actual = digest(args.build / "worker")
        require(args.retrained or actual == worker, "different binary")
        worker = actual
    elif args.retrained:
        worker = json.loads((args.records / "screen.json").read_text())["worker"]
    plan = packet(worker)
    if args.prepare:
        require(args.build is not None, "missing worker")
        bundle(args.prepare, args.build / "worker", plan)
        return
    if args.build and not (args.records / "screen.json").exists():
        with tempfile.TemporaryDirectory(dir=args.build) as tmp:
            path = Path(tmp) / "packet"
            bundle(path, args.build / "worker", plan)
            subprocess.run(
                [
                    sys.executable,
                    "-BS",
                    path / "dispatch.py",
                    path,
                    args.records,
                    "--workers",
                    str(args.workers),
                ],
                check=True,
            )
    tables = review(args.records, plan)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for name, text in tables.items():
            (args.write / name).write_text(text)
    else:
        for name, text in tables.items():
            if args.retrained and name in (
                "costs.tsv",
                "coverage.tsv",
                "records.sha256",
            ):
                continue
            require((HERE / name).read_text() == text, f"different {name}")
    print(tables["summary.tsv"], end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--build", type=Path)
    p.add_argument("--workers", type=int, default=1)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--retrained", action="store_true")
    mode.add_argument("--write", type=Path)
    mode.add_argument("--prepare", type=Path)
    execute(p.parse_args())
