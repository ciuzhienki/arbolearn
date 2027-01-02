"""Verify full records or repeat the opened panels with fresh timings."""
# usage: review.py --records DIR [--repeat WORKER | --collect WORKER --stage NAME --salts DIR | --prepare DIR --salts DIR [--development]]

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from evidence import score, select, tests
from oracle import allocation, labels
from panel import (
    DEVELOP,
    HERE,
    collect,
    encode,
    listing,
    read,
    require,
    sha,
    source_lock,
)
from recount import sample
from summary import export


def same(name, data):
    require(data == (HERE / name).read_bytes(), name + " changed")


def frozen():
    lock = (HERE / "freeze.json").read_bytes()
    info = json.loads(lock)
    files = source_lock()
    same("source.sha256", files)
    require(
        info["source"] == sha(files)
        and info["protocol"] == sha((HERE / "protocol.md").read_bytes())
        and info["inference"] == sha((HERE / "inference.md").read_bytes()),
        "source mismatch",
    )
    return sha(lock), info


def selection(seal):
    raw = (HERE / "selection.json").read_bytes()
    saved = json.loads(raw)
    require(saved["freeze"] == seal and raw == encode(saved), "invalid selection")
    return saved, sha(raw)


def open_panel(worker, records, salts, stage):
    seal, lock = frozen()
    require(sha(worker.read_bytes()) == lock["worker"], "worker changed")
    active = DEVELOP
    previous = None
    if stage == "validation":
        saved, previous = selection(seal)
        active = saved["active"]
        require(
            active
            and sha((records / "development.json").read_bytes()) == saved["header"],
            "no approved validation or development changed",
        )
        require(
            sha((records / "development.jsonl.gz").read_bytes()) == saved["records"],
            "panel changed",
        )
    key = (salts / stage).read_text().strip()
    collect(worker.resolve(), records, stage, key, active, seal, previous)
    require(frozen() == (seal, lock), "changed during collection")


def audit(records, prepare=None, salts=None, development=False, repeat=None):
    seal, lock = frozen()
    if repeat:
        records.mkdir()
        worker = sha(repeat.read_bytes())
    else:
        require(records.is_dir() and not records.is_symlink(), "missing full records")
        worker = lock["worker"]
    original = listing(records, records.iterdir()) if not repeat else None
    results = {}
    revealed = {}
    digests = {}
    reports = []
    keys = set()
    files = []
    active = DEVELOP
    previous = None
    for stage in ("development", "validation"):
        if stage == "validation" and (development or not active):
            break
        if salts:
            key = (salts / stage).read_text().strip()
        else:
            key = json.loads((HERE / "reveals.json").read_bytes())[stage]
        revealed[stage] = key
        if repeat:
            collect(repeat.resolve(), records, stage, key, active, seal, previous)
        head = records / f"{stage}.json"
        body = records / f"{stage}.jsonl.gz"
        files.extend((head, body))
        require(
            all(f.is_file() and not f.is_symlink() for f in (head, body)),
            "missing " + stage + " records",
        )
        rows, meta, digest = read(records, stage, key, active, seal, worker, previous)
        digests[stage] = digest
        streams = {k for c, _ in rows for k in (c.planner, c.layout)}
        require(not keys & streams, "reused panel streams")
        keys.update(streams)
        sample(rows)
        require(allocation(labels()) == lock["repeats"], "validation plan changed")
        cells = score(rows, stage)
        if stage == "development":
            choices, stats = select(cells)
            active = choices["active"]
            expected = {**choices, "freeze": seal, "development": key, "digest": digest}
            if not repeat:
                expected.update(
                    {
                        "header": sha(head.read_bytes()),
                        "records": sha(body.read_bytes()),
                    }
                )
            if development:
                results["selection.json"] = encode(
                    {**expected, "sealed": datetime.now(UTC).isoformat()}
                )
            else:
                saved, previous = selection(seal)
                if repeat:
                    saved.pop("header")
                    saved.pop("records")
                require(
                    saved.pop("sealed") > lock["sealed"] and saved == expected,
                    "selection changed",
                )
        else:
            stats = tests(stage, cells, choices["opened"])
        reports.append((stage, cells, stats, meta))
        print(stage, len(cells), digest, flush=True)
    require(set(files) == set(records.iterdir()), "extra archive files")
    inventory = listing(records, files)
    require(repeat or original == inventory, "records changed")
    results.update(export(reports))
    if not (development and active):
        results.update(
            {
                "reveals.json": encode(revealed),
                "decisions.json": encode(digests),
                "records.sha256": inventory,
            }
        )
    require(frozen() == (seal, lock), "source changed")
    if prepare:
        prepare.mkdir()
        for name, data in results.items():
            with (prepare / name).open("xb") as f:
                f.write(data)
    else:
        for name, data in results.items():
            if not repeat or name not in ("records.sha256", "cost.tsv", "runs.tsv"):
                same(name, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--collect", type=Path)
    group.add_argument("--repeat", type=Path)
    group.add_argument("--prepare", type=Path)
    parser.add_argument("--salts", type=Path)
    parser.add_argument("--stage", choices=("development", "validation"))
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    require(
        bool(args.salts) == bool(args.collect or args.prepare),
        "private salts only for collection and preparation",
    )
    require(bool(args.stage) == bool(args.collect), "choose stage for collection")
    require(not args.development or args.prepare, "development requires preparation")
    if args.collect:
        open_panel(args.collect, args.records, args.salts, args.stage)
    else:
        audit(args.records, args.prepare, args.salts, args.development, args.repeat)
