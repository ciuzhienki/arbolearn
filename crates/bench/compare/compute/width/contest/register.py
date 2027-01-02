"""Bind fresh draws to source and binary checksums before sampling."""

import argparse
import json
import secrets
from pathlib import Path

from build import ROOT
from replay import (
    GAMES,
    HERE,
    SIZES,
    check_seeds,
    emit,
    inputs,
    require,
    sha,
    text_json,
)
from run import run

COUNT = 253952
HISTORY = "085a10fc03987fcd695df7c03276600e1cbdcf7c1043538f1d88800b0df02977"
SCRIPTS = (
    "build.py",
    "means.py",
    "register.py",
    "run.py",
    "replay.py",
    "review.py",
    "test_contest.py",
    "protocol.md",
)


def signature(work):
    paths = set((work / "rust.txt").read_text().splitlines())
    paths.update((HERE / p).relative_to(ROOT).as_posix() for p in SCRIPTS)
    paths.update(("Cargo.toml", "Cargo.lock"))
    return "".join(f"{sha((ROOT / p).read_bytes())}  {p}\n" for p in sorted(paths))


def opening_check(work, salts, history):
    jobs = [
        "\t".join(job.split("\t")[:2]) + "\n"
        for panel in SIZES
        for _, _, job in inputs(salts, panel, ())
    ]
    actual = run(work / "contest", "".join(jobs).encode()).splitlines()
    require(len(actual) == len(jobs) == len(set(actual)), "duplicate position")
    if history:
        old = history.read_bytes()
        require(sha(old) == HISTORY and len(old.splitlines()) == COUNT, "history")
        require(not set(actual).intersection(old.splitlines()), "old opening")
    return sha(b"\n".join(actual) + b"\n")


def register(work, path, seeds, history):
    path.mkdir(parents=True, exist_ok=True)
    require(not any(path.iterdir()), "registration requires an empty directory")
    if seeds is None:
        require(history, "new salts need the history filter")
        salts = {panel: secrets.token_hex(32) for panel in SIZES}
    else:
        salts = json.loads(seeds.read_text())
    check_seeds(salts)
    opening = opening_check(work, salts, history)
    source = signature(work)
    record = {
        "binary": {n: sha((work / n).read_bytes()) for n in ("contest", *GAMES)},
        "source": sha(source.encode()),
        "runner": {
            n: sha((HERE / n).read_bytes()) for n in ("run.py", "replay.py", "means.py")
        },
        "seeds": sha(text_json(salts).encode()),
        "openings": opening,
        "history": HISTORY,
    }
    emit(path / "source.sha256", source, True)
    emit(path / "registration.json", text_json(record), True)
    emit(path / "seeds.json", text_json(salts), True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--history", type=Path)
    cli.add_argument("--seeds", type=Path)
    args = cli.parse_args()
    register(args.work.resolve(), args.records.resolve(), args.seeds, args.history)
