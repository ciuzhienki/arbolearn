"""Repeat the three-method CPU experiment. Emit one JSON record per worker."""

import argparse
import itertools
import json
import random
import sys
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "bench/compare/training"))
import control_config as cfg


def schedule():
    rng = random.Random(976416)
    orders = list(itertools.permutations(("returns", "dqn", "double")))
    for cycle in range(2):
        rng.shuffle(orders)
        for i, order in enumerate(orders):
            tasks = ["lake", "cliff", "inventory"]
            rng.shuffle(tasks)
            for task in tasks:
                for method in order:
                    yield 6 * cycle + i, task, method


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def retain(store, key, value):
    if store.setdefault(key, value) != value:
        raise ValueError(f"inconsistent worker response for {key}")


def measure(args, task, method, seen):
    spec = cfg.settings(args, task, method, 41) | {"gamma": 0.95, "rate": 0.004}
    with cfg.process([str(args.program), json.dumps(spec), "--serve"]) as worker:
        h = cfg.require_host_result(cfg.read(worker))
        cfg.check_build(h, "cpu", True)
        if h["model_transfer"] or not h["build"]["cpu_fast"]:
            raise ValueError("need resident CPU training with cpu-fast")
        retain(seen, "build", h["build"])
        meta = cfg.replay_metadata(h, spec)
        common = meta["spec"].copy()
        del common["method"]
        problem = h["problem"] | {"spec": common}
        if len(problem["samples"]) != spec["steps"] * spec["batch"]:
            raise ValueError("incomplete replay")
        work = digest([problem, h["weights"]])
        retain(seen, task, work)
        warm = cfg.call(worker, {"train": 13})
        before = cfg.scheduling(worker)
        result = cfg.call(worker, {"train": 41})
        threads = cfg.time_by_thread(before, cfg.scheduling(worker))
        times = result.pop("times_ns")
        if len(warm.pop("times_ns")) != 13 or warm != result or len(times) != 41:
            raise ValueError("inconsistent warmup and measurement")
        if (
            len(result["losses"]) != spec["steps"]
            or len(result["values"]) != h["host_head"][0]
            or any(type(t) is not int or t <= 0 for t in times)
        ):
            raise ValueError("incomplete worker output")
        weights = cfg.call(worker, "verify")
        if set(weights) != {"online", "target"} or any(
            len(v) != len(h["weights"]) for v in weights.values()
        ):
            raise ValueError("incomplete final weights")
        output = (
            meta
            | result
            | {
                "build": h["build"],
                "work": work,
                "weights_sha256": digest(weights),
                "quality": cfg.call(worker, {"score": result["values"]}),
            }
        )
        retain(seen, (task, method), output)
        return output | {
            "times_ns": times,
            "cpu_ms": sum(t["cpu_ms"] for t in threads),
            "runnable_ms": sum(t["runnable_ms"] for t in threads),
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.set_defaults(
        workers=1,
        jax=False,
        engine="burn",
        boundary="fit",
        inference="resident",
        batch=17,
        hidden=31,
        steps=35,
        sync=8,
    )
    args = cli.parse_args()
    args.program = args.program.resolve(strict=True)
    host = cfg.configure(args, cuda=False)
    seen = {}
    for group, task, method in schedule():
        row = measure(args, task, method, seen)
        print(json.dumps(host | {"group": group} | row, allow_nan=False))
    cfg.check_programs(host, args)


if __name__ == "__main__":
    main()
