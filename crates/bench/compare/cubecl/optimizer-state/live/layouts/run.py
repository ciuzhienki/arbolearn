"""Compare replay layouts in fresh processes with balanced execution orders."""

import argparse
import itertools
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from variants import ARMS

SEED = 95001
JOINT = ("vjp", "naive")
RUNNERS = (*ARMS, "published", *JOINT)


def orders(arms, repeats, *, known=ARMS):
    if (
        not 2 <= len(arms) <= 4
        or len(set(arms)) != len(arms)
        or not set(arms) <= set(known)
        or type(repeats) is not int
        or repeats < 1
    ):
        raise ValueError("use two to four distinct arms and a positive repeat count")
    rows = list(itertools.permutations(arms))
    rng = random.Random(SEED)
    for _ in range(repeats):
        rng.shuffle(rows)
        yield from rows


def invoke(cmd, env, log, cwd=None):
    # One waited child per trial. Cumulative RUSAGE_CHILDREN would leak earlier peaks.
    start = time.monotonic_ns()
    with (
        log.open("xb") as sink,
        subprocess.Popen(
            cmd, env=env, cwd=cwd, stdout=sink, stderr=subprocess.STDOUT
        ) as p,
    ):
        _, status, usage = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
    return p.returncode, usage.ru_maxrss, time.monotonic_ns() - start


def rust(log):
    messages = log.read_text().splitlines()
    prefix = "MCTS_LIVE_SOLO "
    (payload,) = [s.split(prefix, 1)[1] for s in messages if prefix in s]
    if not any(s.startswith("test result: ok. 1 passed; 0 failed;") for s in messages):
        raise ValueError(f"solo test missing in {log}")
    return json.loads(payload)


def run(folder, task, anchor, binary, order, index, workers=None):
    for arm in order:
        name = f"{index:02}-{arm}"
        output = folder / (name + ".json")
        log = folder / (name + ".log")
        env = dict(os.environ, MCTS_LIVE_VALUES_PATH=str(anchor))
        jax = arm == "jax4" or arm in JOINT
        cwd = None
        if jax:
            if workers is not None:
                cwd = workers / ("control" if arm == "jax4" else arm)
            elif arm in JOINT:
                raise ValueError("joint layouts require staged workers")
            cmd = [
                sys.executable,
                "-B",
                "solo_jax.py",
                task,
                output.resolve(),
                "--values",
                anchor,
                "--repeat",
                "1",
                "--unroll",
                "4",
                "--default-xla",
            ]
        else:
            cmd = [
                binary / (arm + "-tests"),
                "--ignored",
                "--nocapture",
                "--test-threads=1",
                "--exact",
                "dqn::rolling::timing::live_solo_" + task,
            ]
        code, rss, elapsed = invoke(cmd, env, log, cwd)
        if jax and code in (0, 1) and output.is_file():
            checks = json.loads(output.read_bytes())["checks"]
            ok = all(t["close"] for t in checks.values())
            if code != int(not ok):
                raise ValueError(f"unexpected JAX status in {log}")
        elif not jax and not code:
            timing = rust(log)
            ok = timing["verified"]
            if arm == "published" and (
                timing.get("arm") != arm
                or type(timing.get("adopt_ns")) is not int
                or timing["adopt_ns"] < 0
            ):
                raise ValueError(f"missing optimizer handoff in {log}")
            if ok is not True:
                raise ValueError(f"unverified trajectory in {log}")
            output.write_text(json.dumps(timing))
        else:
            raise ValueError(f"trial failed, see {log}")
        meta = {
            "name": name,
            "order": list(order),
            "elapsed_ns": elapsed,
            "maxrss_kib": rss,
            "code": code,
            "ok": ok,
        }
        with (folder / "orders.jsonl").open("a") as out:
            print(json.dumps(meta), file=out)
        print(name, "ok", ok, "peak RSS (KiB)", rss, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("anchor", type=Path, help="Rust trajectory recorded before timing")
    cli.add_argument("binary", type=Path, help="directory with NAME-tests executables")
    cli.add_argument("arms", nargs="+", choices=RUNNERS)
    cli.add_argument(
        "--workers", type=Path, help="JAX trees from published/joint/stage.py"
    )
    cli.add_argument("--repeats", type=int, default=2)
    args = cli.parse_args()
    inputs = args.anchor.resolve(strict=True)
    task = json.loads(inputs.read_bytes())["task"]
    if task not in {"lake", "cliff"} or sys.platform != "linux":
        cli.error("expected a Lake or Cliff trajectory on a Linux worker")
    if set(args.arms).intersection(JOINT) and (not args.workers or task != "lake"):
        cli.error("joint workers need --workers and the Double DQN case")
    args.folder.mkdir()
    for i, row in enumerate(orders(args.arms, args.repeats, known=RUNNERS), 1):
        run(args.folder, task, inputs, args.binary.resolve(), row, i, args.workers)


if __name__ == "__main__":
    main()
