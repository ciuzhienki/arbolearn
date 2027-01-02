"""Check a complete archive or recompute all opened scenarios."""
# usage: review.py --records DIR [--repeat WORKER | --prepare DIR --salts DIR [--development]]

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from audit import frozen, read
from record import HERE, STAGES, collect, encode, listing, require, selection, sha
from summary import advance, export


def same(name, data):
    require(data == (HERE / name).read_bytes(), name + " changed")


def audit(records, prepare=None, salts=None, development=False, repeat=None):
    seal, lock = frozen()
    if repeat:
        records.mkdir()
    require(records.is_dir() and not records.is_symlink(), "need a full archive")
    original = None if repeat else listing(records, records.iterdir())
    worker = sha(repeat.read_bytes()) if repeat else None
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
            collect(repeat, records, stage, key, repeat=True)
        p = read(records, stage, key, previous, seal, lock["workers"], worker)
        if not repeat:
            after = (
                lock["sealed"]
                if stage == "development"
                else selection(seal)[0]["sealed"]
            )
            require(
                datetime.fromisoformat(p.meta["permit"]["issued"])
                > datetime.fromisoformat(after),
                "collection predates decision",
            )
        if stage == "validation":
            require(p.actors == panels["development"].actors, "frozen action mismatch")
        panels[stage] = p
        files.extend(records / f"{stage}.{suffix}" for suffix in ("json", "jsonl.gz"))
        print(stage, p.digest, flush=True)
        if stage == "development":
            decision = {
                "freeze": seal,
                "open": advance(p),
                "salt": key,
                "decisions": p.digest,
                "actors": sha(encode(p.actors)),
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
                else:
                    require(
                        datetime.fromisoformat(saved["sealed"])
                        > datetime.fromisoformat(p.meta["finished"]),
                        "selection predates development",
                    )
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
                "risk.tsv",
                "evidence.tsv",
                "actors.json",
            ):
                same(name, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--repeat", type=Path)
    group.add_argument("--prepare", type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--salts", type=Path)
    args = parser.parse_args()
    require(
        bool(args.salts) == bool(args.prepare),
        "private salts only for preparation",
    )
    require(not args.development or args.prepare, "development requires preparation")
    audit(args.records, args.prepare, args.salts, args.development, args.repeat)
