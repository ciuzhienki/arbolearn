"""Bind a new endgame panel and serve every placement on the same model."""

import argparse
import os
import platform
import runpy
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

import attempt
import boards
import quality
import routes
import solution
from routes import HERE, order, require, s

sys.path.insert(0, str(HERE.parent / "affinity"))
import capture
import placement

BUILD = runpy.run_path(str(HERE / "build.py"))
CPUS = ("physical_package_id", "core_id")


def sources():
    original = s.sources()
    s.workload.checked(placement.BASE / "source.sha256", original)
    require(
        Path(capture.__file__) == placement.BASE / "capture.py"
        and Path(placement.__file__) == HERE.parent / "affinity/placement.py",
        "unexpected collector module",
    )
    paths = {
        *HERE.glob("*.py"),
        *HERE.glob("*.rs"),
        *(
            HERE / (k + ".md")
            for k in (
                "positions",
                "criteria",
                "protocol",
                "exact",
                "quality",
                "interface",
                "qualification",
            )
        ),
        HERE / "commitments.json",
        placement.BASE / "source.sha256",
        HERE.parent / "affinity/placement.py",
        *(s.ROOT / line.split("  ", 1)[1] for line in original.decode().splitlines()),
    }
    return s.listing(s.ROOT, paths)


def locked(keys):
    s.workload.checked(HERE / "source.sha256", sources())
    spec = s.read(HERE / "commitments.json")
    require(
        order.committed(keys) == spec["keys"]
        and s.bindings()[s.MODEL] == spec["model"],
        "panel, order or model",
    )
    return spec


def bind(args):
    record = BUILD["verify"](args.build)
    keys = [secrets.token_hex(32) for _ in range(2)]
    spec = {
        "keys": order.committed(keys),
        "build": record,
        "model": s.bindings()[s.MODEL],
        "board": s.monitor.board(),
        "cpu": [*args.cpus, args.sampler],
    }
    s.save(args.keys, keys)
    s.save(HERE / "commitments.json", spec)
    s.write(HERE / "source.sha256", sources())
    locked(keys)


def audit(expected, labels):
    routes.storage(expected)
    tables = quality.tables(expected, labels)
    gpu = {"eager", "capture", "queue"}
    for r in tables["agreement"]:
        pair = {r["left"], r["right"]}
        if pair <= gpu or pair == {"bridge", "replay"}:
            require(r["binary_identical"], "unstable prediction backend inside a tree")
    return tables


def score(data, positions):
    truth, rows = solution.check(data / "exact", positions, boards.legal)
    require(
        truth == [boards.wdl(b) for b in positions], "disagreement with Python minimax"
    )
    return truth, rows


def set_mask(mask):
    os.sched_setaffinity(0, mask)
    actual = sorted(os.sched_getaffinity(0))
    require(mask == actual, "unavailable CPU mask")
    return actual


def topology(ids):
    info, groups = [], []
    for i in ids:
        source = Path(f"/sys/devices/system/cpu/cpu{i}/topology")
        info.append([int((source / f).read_text()) for f in CPUS])
        groups.append((source / "thread_siblings_list").read_text().strip())
    placement.physical(info)
    require(len(set(groups)) == 3, "overlapping hardware threads")
    return {"siblings": groups, "topology": info}


def run(args):
    registered = args.action in ("run", "recover")
    recovering = args.action == "recover"
    keys = s.read(args.keys if registered else HERE / "reveals.json")
    spec = locked(keys)
    identity = BUILD["verify"](args.build)
    device = s.monitor.board()
    ids = [*args.cpus, args.sampler]
    if registered:
        require(
            spec["build"] == identity
            and spec["board"] == device
            and spec["cpu"] == ids,
            "registered hardware or program changed",
        )
        require(
            not any(
                (HERE / f).exists()
                for f in (
                    ("recovery.json" if recovering else "claim.json"),
                    "reveals.json",
                    "records.sha256",
                )
            ),
            "result already claimed",
        )
    require(s.sha(args.model) == spec["model"], "wrong weights")
    allowed = sorted(os.sched_getaffinity(0))
    require(len(set(ids)) == 3 and set(ids) <= set(allowed), "three CPUs required")
    require(os.environ.get("RAYON_NUM_THREADS") == "1", "one Rayon thread")
    folder = args.output
    folder.mkdir()
    meta = {
        "build": identity,
        "board": device,
        "cpu": ids,
        **placement.build(args.build / "build.jsonl"),
        **topology(ids),
        "python": platform.python_version(),
        "source": s.sha(HERE / "source.sha256"),
        "purpose": "registered" if registered else "repeat",
        "utc_ns": time.time_ns(),
        "start": time.monotonic_ns(),
    }
    if recovering:
        meta["recovery"] = attempt.recover(args.previous, folder, keys, args.reason)
        s.save(HERE / "recovery.json", meta)
    elif registered:
        s.save(HERE / "claim.json", meta)
    s.save(folder / "session.json", {**meta, "keys": keys})
    stage = "inputs"
    try:
        masks = [set_mask([args.cpus[0]])]
        probe = int(
            subprocess.check_output(
                [
                    "taskset",
                    "-c",
                    str(args.sampler),
                    sys.executable,
                    "-BS",
                    "-c",
                    "import os; print(*os.sched_getaffinity(0))",
                ]
            )
        )
        require(probe == args.sampler, "cannot pin sampler from a worker CPU mask")
        positions = boards.positions(keys[0])
        inputs = folder / "input"
        inputs.mkdir()
        s.write(inputs / s.BOARDS, boards.encode(positions))
        shutil.copyfile(args.model, inputs / s.MODEL)
        require(s.sha(inputs / s.MODEL) == spec["model"], "model changed")
        stage = "exact"
        start = time.monotonic_ns()
        solution.run(args.build / "exact", inputs / s.BOARDS, folder / "exact")
        until = time.monotonic_ns()
        labels, _ = score(folder, positions)
        verified = time.monotonic_ns()
        expected = {}
        for stage in routes.JOBS:
            masks.append(set_mask(routes.placement(stage, args.cpus)))
            reqs = routes.requests(stage, keys[1])
            path = folder / stage
            capture.collect(args.build / "worker", inputs, reqs, path, args.sampler)
            if stage == "audit":
                routes.read(path, reqs, positions, labels, expected)
                audit(expected, labels)
        stage = "close"
        s.save(
            folder / "closed.json",
            {
                "masks": masks,
                "probe": probe,
                "exact_start": start,
                "exact_end": until,
                "verified": verified,
                "end": time.monotonic_ns(),
            },
        )
        locked(keys)
        require(BUILD["verify"](args.build) == identity, "binary changed")
        if registered:
            import recheck

            stage = "check"
            inventory = s.inventory(folder)
            recheck.tables(folder, pending=keys)
            require(
                inventory == s.inventory(folder), "records changed during verification"
            )
            s.write(HERE / "records.sha256", inventory)
            s.save(HERE / "reveals.json", keys)
    except BaseException as exc:
        s.save(folder / "failed.json", attempt.fault(stage, exc))
        raise
    finally:
        os.sched_setaffinity(0, allowed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    for name in ("bind", "run", "recover", "repeat"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--build", type=Path, required=True)
        cmd.add_argument("--cpus", nargs=2, type=int, required=True)
        cmd.add_argument("--sampler", type=int, required=True)
        if name == "recover":
            cmd.add_argument("--previous", type=Path, required=True)
            cmd.add_argument("--reason", choices=sorted(attempt.RETRY), required=True)
        if name != "repeat":
            cmd.add_argument("--keys", type=Path, required=True)
        if name != "bind":
            cmd.add_argument("--model", type=Path, required=True)
            cmd.add_argument("--output", type=Path, required=True)
    opt = cli.parse_args()
    if opt.action == "bind":
        bind(opt)
    else:
        run(opt)
