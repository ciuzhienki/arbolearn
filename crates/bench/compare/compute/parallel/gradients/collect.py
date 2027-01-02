"""Collect one 16-game panel with the frozen board engine. No training or timing gate."""

import argparse
import gzip
import platform
import shutil
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
BOARDS = HERE.parent / "boards"
sys.path.insert(0, str(BOARDS))

# isort: split
from engine import Engine
from plans import GAMES, TURNS
from positions import MODEL, checksum, encode, expect
from screen import WARM, generate, inventory, measure, observe

GROUPS = ("validation", "a0", "a1", "b0", "b1")


def check_inventory(name):
    records = (HERE / name).read_text(encoding="ascii").splitlines()
    files = set()
    for line in records:
        digest, path = line.split("  ")
        expect(path not in files and checksum(HERE / path) == digest, path)
        files.add(path)
    return files


def binding(group, key):
    expect(len(key) == 32, "key length")
    digest = sha256(key).hexdigest()
    index = HERE / "collection.sha256"
    commits = (HERE / "commitments.sha256").read_text(encoding="ascii").splitlines()
    expect(len(commits) == len(GROUPS) + 1, "commitments")
    expect(commits[GROUPS.index(group)] == f"{digest}  {group}.bin", "key mismatch")
    expect(commits[-1] == f"{checksum(index)}  {index.name}", "source commitment")
    expect(
        check_inventory(index.name)
        == {"protocol.md", "gradient.py", "collect.py", "../boards/source.sha256"},
        "collection inventory",
    )
    return [digest, checksum(index), inventory()]


def collect(group, key, binary, model, tuning, work, records):
    source = binding(group, key)
    out = records / group
    out.mkdir(parents=True)
    room = work / group
    tuning_dir = room / "data" / "opencltuning"
    tuning_dir.mkdir(parents=True)
    shutil.copyfile(tuning, tuning_dir / tuning.name)
    start = perf_counter_ns()
    with (
        observe(out) as monitor,
        Engine(binary, model, room, threads=16, batch=16) as engine,
    ):
        controls = engine.ask(WARM, policy=True, timeout=480)
        expect(engine.ask(WARM * 32, policy=True) == controls * 32, "drift")
        with gzip.open(out / "games.jsonl.gz", "xb", compresslevel=3) as z:
            states = generate(engine, key, z)
        with gzip.open(out / "calls.jsonl.gz", "xb", compresslevel=3) as z:
            for phase in range(len(TURNS)):
                for arm in ("tickets", "dense"):
                    row = measure(engine, key, states, phase, range(GAMES), arm)
                    z.write(encode(row))
    expect(not monitor["sensor_early_exit"], "measurement stopped")
    info = {
        "group": group,
        "binding": source,
        "control": controls,
        "binary": checksum(binary),
        "model": MODEL,
        "tuning": checksum(tuning),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "gpu": engine.gpu,
        "waves": engine.ledger,
        "stats": engine.stats,
        "elapsed_ns": perf_counter_ns() - start,
    }
    (out / "session.json").write_bytes(encode(info))
    print(group, source[0], info["stats"], info["elapsed_ns"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--group", required=True, choices=GROUPS)
    for arg in ("key", "binary", "model", "tuning", "work", "records"):
        cli.add_argument("--" + arg, required=True, type=Path)
    args = cli.parse_args()
    args.key = args.key.read_bytes()
    collect(**vars(args))
