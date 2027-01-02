"""Pin a collector and its worker, keeping the board sampler separate."""

import argparse
import os
import platform
import secrets
import shutil
import time
from pathlib import Path

import placement as p
from placement import HERE, capture, check, order, require
from placement import shared as s
from results import audit


def bind(path):
    keys = [secrets.token_hex(32) for _ in range(2)]
    s.save(path, keys)
    s.save(
        HERE / "commitments.json",
        {"keys": order.committed(keys), "inputs": s.bindings()},
    )
    s.write(HERE / "source.sha256", p.sources())
    p.verify(keys)


def siblings(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    return path.read_text().strip()


def run(args):
    registered = args.keys is not None
    keys = s.read(args.keys if registered else HERE / "reveals.json")
    p.verify(keys)
    identities = s.identity(args.worker)
    evidence = p.build(args.worker.parent / "build.jsonl")
    if registered:
        prior = s.read(p.BASE / "timing.json")
        require(
            all(prior[k] == v for k, v in identities.items()), "changed build or GPU"
        )
        require(
            not any(
                (HERE / path).exists()
                for path in ("claim.json", "reveals.json", "records.sha256")
            ),
            "cannot replace registered result",
        )
    allowed = sorted(os.sched_getaffinity(0))
    ids = [*args.cpus, args.sampler]
    require(
        len(set(ids)) == 3
        and set(ids) <= set(allowed)
        and len({siblings(i) for i in ids}) == 3,
        "three separate available physical cores required",
    )
    require(os.environ.get("RAYON_NUM_THREADS") == "1", "one Rayon thread")
    topology = [
        [
            int(Path(f"/sys/devices/system/cpu/cpu{i}/topology/{name}").read_text())
            for name in ("physical_package_id", "core_id")
        ]
        for i in ids
    ]
    p.physical(topology)
    folder = args.output
    folder.mkdir()
    start = {
        **identities,
        **evidence,
        "cpus": args.cpus,
        "sampler": args.sampler,
        "siblings": [siblings(i) for i in ids],
        "topology": topology,
        "source": s.sha(HERE / "source.sha256"),
        "python": platform.python_version(),
        "purpose": "registered" if registered else "repeat",
        "utc_ns": time.time_ns(),
        "start": time.monotonic_ns(),
    }
    if registered:
        s.save(HERE / "claim.json", start)
    s.save(folder / "session.json", {**start, "keys": keys})
    stage = "inputs"
    try:
        inputs = folder / "input"
        inputs.mkdir()
        for filename in s.files:
            shutil.copyfile(args.inputs / filename, inputs / filename)
        boards, labels = s.inputs(inputs)
        observed = []
        for name in p.JOBS:
            stage = name
            mask = p.mask(name, args.cpus)
            os.sched_setaffinity(0, mask)
            observed.append(sorted(os.sched_getaffinity(0)))
            require(observed[-1] == mask, "requested CPU affinity unavailable")
            requests = p.requests(name, keys)
            job = folder / name
            capture.collect(args.worker, inputs, requests, job, args.sampler)
            if name == "audit":
                expected = {}
                check.read(job, requests, boards, labels, expected)
                audit(expected, labels)
        stage = "close"
        s.save(folder / "closed.json", {"masks": observed, "end": time.monotonic_ns()})
        p.verify(keys)
        require(s.identity(args.worker) == identities, "changed executable")
        if registered:
            s.write(HERE / "records.sha256", s.inventory(folder))
            s.save(HERE / "reveals.json", keys)
    except BaseException as error:
        s.save(folder / "failed.json", {"stage": stage, "error": type(error).__name__})
        raise
    finally:
        os.sched_setaffinity(0, allowed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("bind").add_argument("keys", type=Path)
    for action in ("run", "repeat"):
        cmd = commands.add_parser(action)
        cmd.set_defaults(keys=None)
        if action == "run":
            cmd.add_argument("--keys", type=Path, required=True)
        cmd.add_argument("worker", type=Path)
        cmd.add_argument("inputs", type=Path)
        cmd.add_argument("output", type=Path)
        cmd.add_argument("--cpus", type=int, nargs=2, required=True)
        cmd.add_argument("--sampler", type=int, required=True)
    a = cli.parse_args()
    if a.action == "bind":
        bind(a.keys)
    else:
        run(a)
