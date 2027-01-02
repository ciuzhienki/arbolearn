"""Check a complete archive or recompute all opened scenarios."""
# usage: review.py --records DIR [--repeat WORKER | --collect WORKER --stage NAME --salts DIR | --prepare DIR --salts DIR [--development]]

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from audit import read
from runs import HERE, STAGES, collect, encode, frozen, listing, require, sha
from summary import advance, export


def same(name, data):
    require(data == (HERE / name).read_bytes(), name + " changed")


def selection(seal):
    raw = (HERE / "selection.json").read_bytes()
    saved = json.loads(raw)
    require(raw == encode(saved) and saved["freeze"] == seal, "changed selection")
    return saved, sha(raw)


def launch(worker, records, salts, stage):
    seal, _ = frozen()
    previous = None
    if stage == "validation":
        saved, previous = selection(seal)
        require(
            saved["open"]
            and saved["inventory"] == sha(listing(records, records.iterdir())),
            "validation closed or archive changed",
        )
    collect(worker, records, stage, (salts / stage).read_text().strip(), previous)


def audit(records, prepare=None, salts=None, development=False, repeat=None):
    seal, lock = frozen()
    if repeat:
        records.mkdir()
    require(records.is_dir() and not records.is_symlink(), "need a full archive")
    original = None if repeat else listing(records, records.iterdir())
    worker = sha(repeat.read_bytes()) if repeat else lock["worker"]
    revealed = {}
    panels = {}
    results = {}
    files = []
    previous = None
    for stage in STAGES:
        key = (
            (salts / stage).read_text().strip()
            if salts
            else json.loads((HERE / "reveals.json").read_bytes())[stage]
        )
        revealed[stage] = key
        if repeat:
            collect(repeat, records, stage, key, previous, repeat=True)
        p = read(records, stage, key, previous, seal, worker)
        panels[stage] = p
        files.extend(records / f"{stage}.{suffix}" for suffix in ("json", "jsonl.gz"))
        print(stage, p.digest, flush=True)
        if stage == "development":
            decision = {
                "freeze": seal,
                "open": advance(p),
                "salt": key,
                "decisions": p.digest,
            }
            if not repeat:
                decision["inventory"] = sha(listing(records, files))
            if development:
                results["selection.json"] = encode(
                    {**decision, "sealed": datetime.now(UTC).isoformat()}
                )
            else:
                saved, previous = selection(seal)
                if repeat:
                    saved.pop("inventory")
                require(
                    datetime.fromisoformat(saved.pop("sealed"))
                    > datetime.fromisoformat(lock["sealed"])
                    and saved == decision,
                    "selection changed",
                )
            if development or not decision["open"]:
                break
    require(set(files) == set(records.iterdir()), "extra records")
    results.update(export(panels))
    if not development or not advance(panels["development"]):
        results.update(
            {
                "reveals.json": encode(revealed),
                "records.sha256": listing(records, files),
                "decisions.json": encode({s: p.digest for s, p in panels.items()}),
            }
        )
    require(repeat or listing(records, files) == original, "archive changed")
    require(frozen() == (seal, lock), "source changed")
    if prepare:
        prepare.mkdir()
        for name, data in results.items():
            with (prepare / name).open("xb") as out:
                out.write(data)
    else:
        for name, data in results.items():
            if not repeat or name in (
                "decisions.json",
                "reveals.json",
                "quality.tsv",
                "depth.tsv",
            ):
                same(name, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--repeat", type=Path)
    group.add_argument("--prepare", type=Path)
    group.add_argument("--collect", type=Path)
    parser.add_argument("--stage", choices=tuple(STAGES))
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--salts", type=Path)
    args = parser.parse_args()
    require(bool(args.stage) == bool(args.collect), "choose stage for collection")
    require(
        bool(args.salts) == bool(args.prepare or args.collect),
        "private salts only for collection and preparation",
    )
    require(not args.development or args.prepare, "development requires preparation")
    if args.collect:
        launch(args.collect, args.records, args.salts, args.stage)
    else:
        audit(args.records, args.prepare, args.salts, args.development, args.repeat)
