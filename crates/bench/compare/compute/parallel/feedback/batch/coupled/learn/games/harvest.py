"""Acquire one or more fresh groups with the frozen engine in an isolated directory."""
# usage: python3 -BS harvest.py STAGE MODEL TUNING CONTROL SEED OUTPUT [--start N] [--stop N]

import argparse
import gzip
import json
import os
import platform
import shutil
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns, sleep

from features import BOARDS
from material import BINARY, PANELS, TUNING, derive, order

sys.path.insert(0, str(BOARDS.parents[2] / "training" / "targets"))
import monitor
from engine import Engine
from plans import GAMES, TURNS
from positions import MODEL, checksum, encode, expect
from screen import WARM, generate, inventory, measure


def collect(root, binary, model, tuning, control, stage, seed, index):
    name = f"{stage}-{index:02}"
    key = derive(seed, stage, index)
    device = monitor.idle()
    where = root / name
    where.mkdir()
    work = where / "engine"
    table = work / "data" / "opencltuning"
    table.mkdir(parents=True)
    shutil.copyfile(tuning, table / tuning.name)
    clock = perf_counter_ns
    start = clock()
    with (
        monitor.sample(where / "device.csv"),
        Engine(binary, model, work, threads=16, batch=16) as engine,
    ):
        observed = engine.ask(WARM, policy=True, timeout=480)
        expect(engine.ask(32 * WARM, policy=True) == 32 * observed, "control drift")
        expect(encode(observed) == control, "changed calibration")
        ready = clock()
        with gzip.open(where / "games.jsonl.gz", "xb", compresslevel=3) as sink:
            positions = generate(engine, key, sink)
        played = clock()
        with gzip.open(where / "calls.jsonl.gz", "xb", compresslevel=3) as sink:
            for phase in range(len(TURNS)):
                for arm in order(index, phase):
                    sink.write(
                        encode(
                            measure(engine, key, positions, phase, range(GAMES), arm)
                        )
                    )
        served = clock()
    end = clock()
    summary = {
        "group": name,
        "binding": [sha256(key).hexdigest(), inventory()],
        "binary": checksum(binary),
        "model": MODEL,
        "tuning": engine.tuning,
        "gpu": engine.gpu,
        "device": device,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "waves": engine.ledger,
        "stats": engine.stats,
        "control": observed,
        "elapsed_ns": end - start,
        "ready_ns": ready - start,
        "generation_ns": played - ready,
        "service_ns": served - played,
        "finish_ns": end - served,
    }
    expect(
        summary["binary"] == BINARY and summary["tuning"] == TUNING, "service changed"
    )
    (where / "session.json").write_bytes(encode(summary))
    print(name, summary["binding"][0], engine.stats, summary["elapsed_ns"], flush=True)


def run(args):
    binary = shutil.which("katago")
    expect(binary and checksum(binary) == BINARY, "required KataGo build")
    expect(
        checksum(args.model) == MODEL and checksum(args.tuning) == TUNING,
        "teacher inputs",
    )
    expect(len(os.sched_getaffinity(0)) == 3 and os.nice(0) == 15, "placement")
    seed = args.seed.read_bytes()
    control = args.control.read_bytes()
    expect(encode(json.loads(control)) == control, "calibration encoding")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    saved = output / "control.json"
    if not saved.exists():
        saved.write_bytes(control)
    expect(saved.read_bytes() == control, "control file changed")
    stop = PANELS[args.stage] if args.stop is None else args.stop
    expect(0 <= args.start < stop <= PANELS[args.stage], "requested groups")
    for index in range(args.start, stop):
        if index != args.start:
            # Allow the previous session's utilization window to expire.
            sleep(2.5)
        collect(
            output, binary, args.model, args.tuning, control, args.stage, seed, index
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=PANELS)
    for arg in ("model", "tuning", "control", "seed", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int)
    run(cli.parse_args())
