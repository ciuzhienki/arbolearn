# usage: review.py (--jobs PANEL | --records DIR [--select] | --fresh DIR)
"""Audit a frozen policy from transition counts through its deployed return."""

import argparse
import csv
import gzip
import hashlib
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from record import collect
from report import audit_cost, reports, selection
from study import HERE, PANELS, ROOT, TASKS, TRAIN, digest, fields, jobs, require, seeds


def inventory(base, names):
    return "".join(f"{digest((base / x).read_bytes())}  {x}\n" for x in sorted(names))


def sources():
    names = [
        x.split("  ", 1)[1] for x in (HERE / "source.sha256").read_text().splitlines()
    ]
    required = {
        "Cargo.toml",
        "Cargo.lock",
        "src/lib.rs",
        "crates/envs/src/grid.rs",
        "crates/envs/Cargo.toml",
    }
    required.update(
        (HERE.relative_to(ROOT) / x).as_posix()
        for x in [
            "build.py",
            "protocol.md",
            "commitments.json",
            "world.rs",
            "tree.rs",
            "main.rs",
            "review.py",
            "graph.py",
            "study.py",
            "record.py",
            "report.py",
            "test_occupancy.py",
        ]
    )
    required.update(
        (HERE.parent.relative_to(ROOT) / x).as_posix() for x in ("oracle.py", "plan.py")
    )
    require(
        required.issubset(names)
        and len(names) == len(set(names))
        and all(".." not in Path(x).parts and not Path(x).is_absolute() for x in names),
        "source names",
    )
    require(
        inventory(ROOT, names) == (HERE / "source.sha256").read_text(),
        "source fingerprint",
    )


def choices():
    require(
        inventory(HERE, ["selected.tsv"]) == (HERE / "selection.sha256").read_text(),
        "selection lock",
    )
    with (HERE / "selected.tsv").open() as f:
        data = {
            (r["task"], int(r["b"]), r["schedule"]): r["config"]
            for r in csv.DictReader(f, delimiter="\t")
            if r["selected"] == "1"
        }
    require(len(data) == 12, "incomplete selection")
    return data


def check_files(folder, panels):
    files = {p + ".tsv.gz" for p in panels}
    require(
        folder.is_dir() and {x.name for x in folder.iterdir()} == files,
        "missing or extra recordings",
    )
    return files


def scan(args):
    path, panel, salts, selected = args
    signature = hashlib.sha256()
    group = defaultdict(list)
    costs = defaultdict(list)
    runs = defaultdict(list)
    with gzip.open(path, "rt", encoding="ascii") as f:
        reader = csv.reader(f, delimiter="\t")
        for job in jobs(panel, salts):
            task = job[1]
            data, clocks = collect(reader, job, selected, signature)
            costs[task].append(clocks)
            runs[task].extend(data.values())
            for key, value in data.items():
                group[task, *key].append(value)
        require(next(reader, None) is None, "unconsumed records")
    summary = [audit_cost(panel, t, costs[t], runs[t]) for t in TASKS if t in costs]
    return group, summary, signature.hexdigest()


def audit(path, salts, choose, fresh, emit, workers):
    panels = TRAIN if choose else tuple(PANELS)
    files = check_files(path, panels)
    hashes = inventory(path, files)
    if not choose and not fresh and not emit:
        require(hashes == (HERE / "records.sha256").read_text(), "record digest")
    selected = {} if choose else choices()
    batches = [
        (path / (p + ".tsv.gz"), p, salts, {} if p in TRAIN else selected)
        for p in panels
    ]
    if workers == 1:
        outputs = list(map(scan, batches))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outputs = list(pool.map(scan, batches))
    groups = {}
    costs = []
    signatures = "panel\tsha256\n"
    for panel, (group, rows, sha) in zip(panels, outputs, strict=True):
        groups[panel] = group
        costs.extend(rows)
        signatures += f"{panel}\t{sha}\n"
    actual, text = selection(groups)
    if choose:
        return text
    require(
        actual == selected and text == (HERE / "selected.tsv").read_text(),
        "selection changes",
    )
    result = reports(groups, costs, actual)
    if emit:
        emit.mkdir()
        for name, data in {
            **result,
            "records.sha256": hashes,
            "decisions.tsv": signatures,
        }.items():
            with (emit / name).open("x", encoding="ascii") as f:
                f.write(data)
    else:
        require(
            signatures == (HERE / "decisions.tsv").read_text(),
            "changed observations or choices",
        )
        if not fresh:
            for name, data in result.items():
                require(data == (HERE / name).read_text(), f"report mismatch in {name}")
    return result["summary.tsv"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--jobs", choices=PANELS)
    mode.add_argument("--records", type=Path)
    mode.add_argument("--fresh", type=Path)
    parser.add_argument("--emit", type=Path)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if (args.select or args.emit) and not args.records or args.select and args.emit:
        parser.error("selection or initial export requires --records alone")
    sources()
    salts = seeds(args.seeds)
    if args.jobs:
        selected = {} if args.jobs in TRAIN else choices()
        for job in jobs(args.jobs, salts):
            print(*job, *fields(job[1], selected), sep="\t")
    else:
        sys.stdout.write(
            audit(
                args.records or args.fresh,
                salts,
                args.select,
                bool(args.fresh),
                args.emit,
                args.workers,
            )
        )


if __name__ == "__main__":
    main()
