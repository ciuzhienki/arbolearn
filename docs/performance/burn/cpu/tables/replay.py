"""Run four Rust programs on one CPU and export the per-block measurements."""

import argparse
import csv
import json
import math
import os
import random
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median

sys.path[:0] = ["bench/compare/training", "crates/device/bench"]
import control_config as cfg
from _timing import balanced, p95

ARMS = ("old", "map", "meta", "both")
CASES = tuple(product(("lake", "inventory"), ("returns", "double")))
OPS = ("train", "infer")


def schedule():
    rng = random.Random(181702)

    def square(items):
        labels = list(items)
        rng.shuffle(labels)
        rows = [balanced(labels, i + 1) for i in range(4)]
        rng.shuffle(rows)
        return rows

    for _ in range(3):
        programs = {case: square(ARMS) for case in CASES}
        for i, cases in enumerate(square(CASES)):
            for case in cases:
                yield case, programs[case][i]


def digest(obj):
    raw = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def request(worker, op, count, cpu=None):
    before = cfg.scheduling(worker) if cpu is not None else None
    out = cfg.call(worker, {op: count})
    after = cfg.scheduling(worker) if before is not None else None
    times = out.pop("times_ns")
    if len(times) != count or any(type(t) is not int or t < 1 for t in times):
        raise ValueError("invalid worker times")
    if before is None:
        return out, None
    threads = cfg.time_by_thread(before, after)
    if not threads or any(
        t["last_cpu_before"] != cpu or t["last_cpu_after"] != cpu for t in threads
    ):
        raise ValueError("missing or misplaced worker")
    used = sum(t["cpu_ms"] for t in threads)
    wait = sum(t["runnable_ms"] for t in threads)
    status = Path(f"/proc/{worker.pid}/status").read_text().splitlines()
    peak = next(int(s.split()[1]) for s in status if s.startswith("VmHWM:"))
    return out, {
        "times_ns": times,
        "wait_share": wait / (wait + used),
        "peak_kib": peak,
    }


def run(args, case, arm, cpu, seen):
    spec = cfg.settings(args, *case, 41)
    params = json.dumps(spec, sort_keys=True, allow_nan=False, separators=(",", ":"))
    with cfg.process([str(args.bins / arm), params, "--serve"]) as w:
        h = cfg.require_host_result(cfg.read(w))
        cfg.check_build(h, "cpu", True)
        if (
            h["model_transfer"]
            or not h["build"]["cpu_fast"]
            or not h["build"]["checked_gradients"]
            or os.sched_getaffinity(w.pid) != {args.cpu}
        ):
            raise ValueError("expected one resident CPU worker")
        meta = cfg.replay_metadata(h, spec)
        outputs = []
        result = {}
        warm, timed = ((1, 1), (1, 1)) if cpu is None else ((15, 1201), (99, 4001))
        for counts, pin in ((warm, None), (timed, cpu)):
            data = {}
            for op, n in zip(OPS, counts, strict=True):
                data[op], result[op] = request(w, op, n, pin)
            data["weights"] = cfg.call(w, "verify")
            outputs.append(data)
        problem = h["problem"]
        legal = [problem["legal"][s] for s in problem["live"]]
        for response in outputs:
            if set(response["weights"]) != {"online", "target"} or any(
                len(v) != len(h["weights"]) or not all(map(math.isfinite, v))
                for v in response["weights"].values()
            ):
                raise ValueError("missing weights")
            for op in OPS:
                out = response[op]
                rows = out["values"]
                if list(map(len, rows)) != list(map(len, legal)) or len(
                    out["losses"]
                ) != (35 if op == "train" else 0):
                    raise ValueError("truncated response")
                out["actions"] = [
                    a[row.index(max(row))] for a, row in zip(legal, rows, strict=True)
                ]
                score = cfg.call(w, {"score": rows})
                if set(score) != {"mean", "start", "q_rmse"} or not all(
                    map(math.isfinite, score.values())
                ):
                    raise ValueError("invalid quality")
                out["quality"] = score
            identity = meta | {
                "build": h["build"],
                "outputs": digest(response),
                "states": len(legal),
            }
            if seen.setdefault(case, identity) != identity:
                raise ValueError(f"replay or output changed in {case} for {arm}")
    return result


def record(host, arm, program, case, meta, op, runs):
    items = [r[op] for r in runs]
    pooled = [v for item in items for v in item["times_ns"]]
    n = (
        meta["spec"]["batch"] * meta["spec"]["steps"]
        if op == "train"
        else meta["states"]
    )
    return {
        "host": host,
        "task": case[0],
        "method": case[1],
        "arm": arm,
        "op": op,
        "program": program[:12],
        "replay": meta["replay_sha256"][:12],
        "workload": meta["workload_sha256"][:12],
        "outputs": meta["outputs"][:12],
        "states": meta["states"],
        "slots": "".join(str(r["slot"] + 1) for r in runs),
        "median_ns": " ".join(str(median(x["times_ns"])) for x in items),
        "p95_ns": " ".join(str(p95(x["times_ns"])) for x in items),
        "pooled_ns": median(pooled),
        "per_second": format(n * 1e9 / median(pooled), ".10g"),
        "max_wait": format(max(x["wait_share"] for x in items), ".8g"),
        "peak_kib": max(x["peak_kib"] for x in items),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bins", type=Path)
    p.set_defaults(
        workers=1,
        jax=False,
        engine="burn",
        inference="resident",
        boundary="fit",
        batch=17,
        hidden=31,
        steps=35,
        sync=8,
    )
    args = p.parse_args()
    args.bins = args.bins.resolve(strict=True)
    args.program = args.bins / "old"
    env = cfg.configure(args, cuda=False)
    (args.cpu,) = env["affinity"]
    hashes = {a: cfg.binary_id(args.bins / a) for a in ARMS}
    if len(set(hashes.values())) != 4:
        raise ValueError("need four distinct binaries")
    seen = {}
    groups = {}
    for case, arm in product(CASES, ARMS):
        run(args, case, arm, None, seen)
        groups[case, arm] = []
    for case, order in schedule():
        for position, arm in enumerate(order):
            data = run(args, case, arm, args.cpu, seen)
            groups[case, arm].append(data | {"slot": position})
    if hashes != {a: cfg.binary_id(args.bins / a) for a in ARMS}:
        raise ValueError("executable changed")
    rows = [
        record(env["machine"], arm, hashes[arm], case, seen[case], op, runs)
        for (case, arm), runs in groups.items()
        for op in OPS
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
