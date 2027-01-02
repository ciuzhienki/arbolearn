"""Compare fixed replay workers with the graph timing contract."""
# usage: python3 -B collect.py DIRECTORY PHASE --base PROGRAM --candidate PROGRAM [--seed FILE]

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import monitor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "turing"))

from accuracy import SHAPES, require
from graphics import launch
from panel import TASKS, sha
from screen import seeds

KEYS = {
    "validation": "b6421e4d02d4e0631c8fef14ee7daa18b0d79487a006d2f8dd92b498845980e1",
    "a": "42f18c69f6c52e7ad78a23599c7044c7b6934bb90d04e6440f75a700f6db7164",
    "b": "ba7d1831d060dbc5c286e71e0f4d3216f843791f2e6d3af0dfa8b12614cc1acf",
}
ARMS = ("base", "candidate")


def grid(phase, key=None, *, fresh=False):
    if phase == "development":
        require(not fresh and key is None, "development uses known cases")
        numbers = [41, 76203]
    else:
        require(key is not None and len(key) == 32, "need a 32-byte seed")
        require(fresh or hashlib.sha256(key).hexdigest() == KEYS[phase], "seed")
        numbers = seeds(key, 4 if phase == "validation" else 12)
    for group, seed in enumerate(numbers):
        cases = [(i, task, 8) for i in range(3) for task in TASKS]
        if phase == "development":
            # One returns fit and one synchronization every step, on each seed.
            cases.extend([(3, "cliff", 8), (0, "lake", 1)])
        for i, (shape, task, sync) in enumerate(cases):
            method, steps, batch, hidden = SHAPES[shape]
            spec = {
                "method": method,
                "task": task,
                "seed": seed,
                "batch": batch,
                "steps": steps,
                "hidden": hidden,
                "sync": sync,
                "gamma": 0.95,
                "rate": 0.004,
                "engine": "graph",
                "inference": "graph",
                "boundary": "fit",
            }
            order = ARMS[::-1] if (group + i) % 2 else ARMS
            yield group, f"{group:02}-{i:02}", spec, list(order)


def args_for(cli):
    cli.add_argument("directory", type=Path)
    cli.add_argument("phase", choices=["development", *KEYS])
    cli.add_argument("--seed", type=Path)
    cli.add_argument("--fresh", action="store_true")
    options = cli.parse_args()
    key = options.seed.read_bytes() if options.seed else None
    return options, list(grid(options.phase, key, fresh=options.fresh))


def collect(root, jobs, programs):
    affinity = sorted(os.sched_getaffinity(0))
    require(len(affinity) == 2, "reserve two host CPUs")
    os.environ.update(RAYON_NUM_THREADS="2", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    digests = {arm: sha(path) for arm, path in programs.items()}
    require(len(set(digests.values())) == 2, "identical builds")
    root.mkdir()
    stamp = {
        "device": monitor.idle(),
        "affinity": affinity,
        "jobs": jobs,
        "workers": digests,
        "start": time.time_ns(),
    }
    (root / "design.json").write_text(json.dumps(stamp, indent=2))
    with monitor.sample(root / "device.csv"):
        run(root, jobs, programs, digests)
    require(all(sha(programs[a]) == digests[a] for a in ARMS), "changed worker")
    require(monitor.identity() == stamp["device"], "changed device")
    (root / "end.txt").write_text(str(time.time_ns()))


def run(root, jobs, programs, digests):
    start = time.monotonic()
    for _, tag, spec, order in jobs:
        print(
            tag,
            spec["task"],
            spec["steps"],
            spec["sync"],
            round(time.monotonic() - start, 2),
            flush=True,
        )
        for arm in order:
            require(time.monotonic() - start < 5400, "budget")
            row = launch(programs[arm], spec, digests[arm], root / f"{tag}-{arm}.err")
            with gzip.open(root / f"{tag}-{arm}.json.gz", "xt", compresslevel=2) as f:
                json.dump(row, f, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arm in ARMS:
        cli.add_argument("--" + arm, type=Path, required=True)
    opts, assignments = args_for(cli)
    collect(opts.directory, assignments, {arm: getattr(opts, arm) for arm in ARMS})
