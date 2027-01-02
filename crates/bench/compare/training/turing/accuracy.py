"""Pair the Adam workers with common trajectories and store every input and output."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from panel import TASKS, sha
from screen import seeds

KEYS = {
    "development": "caed684d264f2fd9d54aa818113a4e51b05f102efd1a7cbac1971993bc5ef7de",
    "validation": "334650aa0e691903ec0b072e4288eedb4b51a26b5227f11a4914799c2d71db4d",
    "a": "02c21c3906e8c4f3b30d5548282906c09424e2d17c4ae2075701b73c0ea4f282",
    "b": "c3e66bc094d4db0d909906e645f818528390d7fae0b4c464025e7484023c409b",
}
SIZES = {"development": 4, "validation": 8, "a": 24, "b": 24}
SHAPES = (
    ("double", 64, 64, 64),
    ("double", 128, 63, 95),
    ("dqn", 35, 17, 31),
    ("returns", 129, 13, 47),
)
ARMS = ("base-burn", "wider-burn", "base-schedule", "wider-schedule", "stock-burn")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


RECEIPTS = {
    "development": "50a584b7729cac5dd8e41aedd67aefb6fc75955aa43c0ceef6ae2cd19a72ae05",
    "validation": "675524211307c00d1bed7654fe01ed4a57858ef053679c7fb39f50970c5ad0f6",
    "a": "650528300467c1d2866dbed0fb998b8a59ed1732106e6d3bc53ed22a231ffdaa",
    "b": "38353e5d76fd096b0198b8e5c322b7c0cb51edb30ac8cbb36e6b7a3dbc24d31b",
}


def recorded(directory, phase):
    """Recover the realized seed grid from the exact original traces."""
    files = [*sorted(directory.glob("*.json.gz")), directory / "inputs.json"]
    records = "".join(f"{sha(path)}  {path.name}\n" for path in files)
    require(
        hashlib.sha256(records.encode()).hexdigest() == RECEIPTS[phase], "wrong archive"
    )
    require(json.loads(files[-1].read_text())["key"] == KEYS[phase], "key digest")
    numbers = []
    for i in range(SIZES[phase]):
        with gzip.open(directory / f"{i:02}-00.json.gz", "rt") as stream:
            batch = json.load(stream)
        numbers.append(batch[ARMS[0]]["header"]["problem"]["spec"]["seed"])
    return grid(phase, numbers)


def cases(key, phase, fresh):
    if not fresh:
        require(hashlib.sha256(key).hexdigest() == KEYS[phase], "unregistered key")
    return grid(phase, seeds(key, SIZES[phase]))


def grid(phase, numbers):
    require(len(numbers) == SIZES[phase], "seed count")
    if phase == "development":
        numbers = [*numbers, 41, 76203]
    require(len(set(numbers)) == len(numbers), "duplicate seed")
    for group, seed in enumerate(numbers):
        for i, (method, steps, batch, hidden) in enumerate(SHAPES):
            for j, task in enumerate(TASKS):
                spec = {
                    "seed": seed,
                    "method": method,
                    "steps": steps,
                    "batch": batch,
                    "hidden": hidden,
                    "task": task,
                    "sync": 8,
                    "boundary": "fit",
                    "gamma": 0.95,
                    "rate": 0.004,
                    "inference": "resident",
                }
                index = len(TASKS) * i + j
                offset = (group + index) % len(ARMS)
                arms = ARMS[offset:] + ARMS[:offset]
                if (group + i + j) % 2:
                    arms = arms[::-1]
                yield group, f"{group:02}-{index:02}", spec, arms


def call(process, command=None):
    if command is not None:
        process.stdin.write(json.dumps(command, allow_nan=False) + "\n")
        process.stdin.flush()
    data = process.stdout.readline()
    if not data:
        raise RuntimeError("worker exited before responding")
    return json.loads(data)


def invoke(path, spec):
    start = time.monotonic_ns()
    with subprocess.Popen(
        [path, json.dumps(spec, sort_keys=True), "--serve"],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as worker:
        header = call(worker)
        require(header["backend"] == "cpu", "expected CPU")
        require(header["problem"]["spec"] == spec, "worker changed inputs")
        warmup = call(worker, {"train": 1})
        fit = call(worker, {"train": 5})
        model = call(worker, "verify")
        quality = call(worker, {"score": fit["values"]})
    require(worker.returncode == 0, "worker status")
    for field in ("values", "losses"):
        require(warmup[field] == fit[field], "unexpected repeat difference")
    return {
        "header": header,
        "warmup": warmup,
        "fit": fit,
        "model": model,
        "quality": quality,
        "total_ns": time.monotonic_ns() - start,
    }


def inputs(row):
    header = row["header"]
    return (header["problem"], header["weights"])


def collect(build, destination, key, phase, fresh, *, archive=None):
    jobs = recorded(archive, phase) if archive else cases(key, phase, fresh)
    destination.mkdir()
    names = ("base", "wider", "stock")
    hashes = {name: sha(build / name) for name in names}
    require(len(set(hashes.values())) == len(names), "duplicate build")
    machine = {
        "programs": hashes,
        "key": KEYS[phase] if archive else hashlib.sha256(key).hexdigest(),
        "grid_source": "archive" if archive else "key",
        "affinity": sorted(os.sched_getaffinity(0)),
        "cpu_threads": os.environ["RAYON_NUM_THREADS"],
        "system": (os.uname().machine, os.uname().release),
    }
    (destination / "inputs.json").write_text(json.dumps(machine, indent=2))
    for _, name, spec, order in jobs:
        start = time.monotonic()
        data = {}
        for arm in order:
            binary, engine = arm.split("-")
            result = invoke(build / binary, spec | {"engine": engine})
            fast = result["header"]["build"]["cpu_fast"]
            require(fast == (binary != "stock"), "incorrect features")
            data[arm] = result
        with gzip.open(destination / f"{name}.json.gz", "xt", compresslevel=2) as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
        for engine in ("schedule", "burn"):
            require(
                inputs(data["base-" + engine]) == inputs(data["wider-" + engine]),
                "different replay or initialization",
            )
        require(
            inputs(data["base-burn"]) == inputs(data["stock-burn"]), "changed control"
        )
        print(name, round(time.monotonic() - start, 3), flush=True)
    require(hashes == {name: sha(build / name) for name in names}, "changed programs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("phase", choices=KEYS)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--key", type=Path)
    source.add_argument("--archive", type=Path, help="replay the recorded seed grid")
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    if args.fresh and args.archive:
        cli.error("--fresh requires --key")
    os.sched_setaffinity(0, {args.cpu})
    os.environ["RAYON_NUM_THREADS"] = "1"
    collect(
        args.build.resolve(),
        args.destination,
        args.key.read_bytes() if args.key else None,
        args.phase,
        args.fresh,
        archive=args.archive,
    )
