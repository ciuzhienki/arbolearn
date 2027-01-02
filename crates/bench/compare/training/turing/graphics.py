"""Collect paired CUDA graph traces and timing blocks for the Adam comparison."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from accuracy import SHAPES, call, require
from panel import TASKS, sha
from screen import seeds

KEYS = {
    "validation": "338a945e10d52a3602dd515c3c06299c6a61fbbc5db2994b0d7288618a66cab9",
    "a": "0a2e79a5b7fc0e15f9a6089e4da039f175d916b9528521bb368eac6a26b1fdf4",
    "b": "b543bebf37b23e0610e3668d0033248bb4eb90f84a5289bba9f911645bbe3ef0",
}
ARMS = ("base", "wider")
BLOCK = 21


def schedule(phase, key, *, fresh=False, sentinels=()):
    if phase == "development":
        require(key is None and not fresh, "development uses known cases only")
        cases = [(0, i, 41) for i in range(12)]
        cases.extend(
            (i + 1, column, seed) for i, (column, seed) in enumerate(sentinels)
        )
    else:
        require(
            not sentinels and (fresh or hashlib.sha256(key).hexdigest() == KEYS[phase]),
            "unregistered inputs",
        )
        count = 4 if phase == "validation" else 12
        cases = [
            (i, col, x) for i, x in enumerate(seeds(key, count)) for col in range(12)
        ]
    for group, index, seed in cases:
        method, steps, batch, hidden = SHAPES[index // len(TASKS)]
        spec = {
            "seed": seed,
            "task": TASKS[index % len(TASKS)],
            "method": method,
            "engine": "graph",
            "boundary": "fit",
            "inference": "graph",
            "sync": 8,
            "gamma": 0.95,
            "rate": 0.004,
            "steps": steps,
            "batch": batch,
            "hidden": hidden,
        }
        arms = ARMS if (group + index) % 2 == 0 else ARMS[::-1]
        yield group, f"{group:02}-{index:02}", spec, arms


def device():
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    )
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    )
    require(len(result.splitlines()) == 1 and not busy.strip(), "expected one free GPU")
    return result.strip()


def launch(program, config, digest, log):
    start = time.monotonic_ns()
    environment = dict(os.environ, CUBECL_ENVIRONMENT="q-control-" + digest[:16])
    with (
        log.open("xb") as f,
        subprocess.Popen(
            ["q_control", json.dumps(config, sort_keys=True), "--serve"],
            executable=program.resolve(),
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=f,
            text=True,
        ) as worker,
    ):
        header = call(worker)
        require(
            header["backend"] == "gpu" and header["build"]["cube_lt"], "wrong build"
        )
        require(header["problem"]["spec"] == config, "changed settings")
        first = call(worker, {"train": 1})
        warm = call(worker, {"train": 3})
        extra = []
        while sum(sum(part["times_ns"]) for part in extra) < 80_000_000:
            part = call(worker, {"train": 4})
            require(len(part["times_ns"]) == 4 and min(part["times_ns"]) > 0, "timer")
            extra.append(part)
        fit = call(worker, {"train": BLOCK})
        model = call(worker, "verify")
        quality = call(worker, {"score": fit["values"]})
        host = call(worker, "host_memory")
        memory = call(worker, "memory")
    require(worker.returncode == 0, "worker failure")
    return {
        "header": header,
        "warmup": first,
        "warm": warm,
        "extra": extra,
        "fit": fit,
        "model": model,
        "quality": quality,
        "memory": memory,
        "host": host,
        "total_ns": time.monotonic_ns() - start,
    }


def collect(builds, root, jobs, budget):
    require(len(os.sched_getaffinity(0)) == 2, "reserve two host CPUs with taskset")
    os.environ.update(RAYON_NUM_THREADS="2", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    workers = {arm: builds / f"gpu-{arm}" for arm in ARMS}
    digests = {arm: sha(path) for arm, path in workers.items()}
    require(len(set(digests.values())) == 2, "duplicate builds")
    root.mkdir()
    stamp = {
        "device": device(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "workers": digests,
        "jobs": jobs,
        "start": time.time_ns(),
    }
    (root / "design.json").write_text(json.dumps(stamp, indent=2))
    start = then = time.monotonic()
    last = None
    for group, tag, config, order in jobs:
        now = time.monotonic()
        if group != last:
            if last is not None:
                require(now - start + (now - then) <= budget, "time budget")
            then = now
            last = group
        rows = {}
        for arm in order:
            rows[arm] = launch(
                workers[arm], config, digests[arm], root / f"{tag}-{arm}.err"
            )
            with gzip.open(root / f"{tag}-{arm}.json.gz", "xt", compresslevel=2) as f:
                json.dump(rows[arm], f, allow_nan=False, separators=(",", ":"))
        for field in ("problem", "weights"):
            require(
                rows["base"]["header"][field] == rows["wider"]["header"][field],
                "inputs differ",
            )
        print(
            tag,
            round(time.monotonic() - now, 2),
            round(time.monotonic() - start, 2),
            flush=True,
        )
    require(
        {arm: sha(path) for arm, path in workers.items()} == digests, "changed worker"
    )
    require(device() == stamp["device"], "changed device")
    (root / "end.txt").write_text(str(time.time_ns()))


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("phase", choices=["development", *KEYS])
    cli.add_argument("--builds", type=Path)
    cli.add_argument("--key", type=Path)
    cli.add_argument("--sentinels", type=Path, help="CPU summary for development only")
    cli.add_argument("--fresh", action="store_true")
    cli.add_argument("--budget", type=float, default=7200)
    opts = cli.parse_args()
    if (opts.key is None) != (opts.phase == "development"):
        cli.error("supply a key for validation and confirmation only")
    if opts.sentinels and opts.phase != "development":
        cli.error("extra examples are for development only")
    known = []
    if opts.sentinels:
        data = json.loads(opts.sentinels.read_text())
        known = [
            (int(tag.split("-")[1]), data[tag]["config"]["seed"])
            for tag in ("01-04", "02-04", "17-10")
        ]
    key = opts.key.read_bytes() if opts.key else None
    jobs = list(schedule(opts.phase, key, fresh=opts.fresh, sentinels=known))
    return opts, jobs


if __name__ == "__main__":
    args, jobs = arguments()
    if args.builds is None:
        raise SystemExit("provide --builds")
    collect(args.builds, args.destination, jobs, args.budget)
