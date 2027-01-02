"""Compare two Rust Student builds on the same GPU and training record.

Each ratio divides candidate time by base time across two fresh workers.
"""

import argparse
import json
import os
import random
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python" / "othello_fit"))

import compare_student as driver
from compare_student import check_student as check

NAMES = ("base", "candidate")


def schedule(seed, count):
    if type(seed) is not int or count < 2 or count % 2:
        raise ValueError("expected an integer seed and a positive even pair count")
    order = [list(NAMES if i % 2 == 0 else reversed(NAMES)) for i in range(count)]
    random.Random(seed).shuffle(order)
    return order


def clock_result(arms, order):
    issues, rates = [], []
    for name in order:
        window = arms[name]["clocks"]
        issues.extend(f"{name}.{issue}" for issue in window["issues"])
        # A failed window can contain missing frequencies or no readings at all.
        if window["covered"]:
            rates.extend(s["sm_mhz"] for s in window["samples"])
    spread = None if issues else (max(rates) - min(rates)) / min(rates)
    if spread is not None and spread > driver.MAX_SPREAD:
        issues.append("clock_drift")
    return spread, issues


def mismatch(x, y):
    """Include a first differing f32 index even when only a zero sign differs."""
    bits = struct.Struct("<f").pack
    i = next(i for i, (a, b) in enumerate(zip(x, y, strict=True)) if bits(a) != bits(b))
    error = check._error(x, y, 0, len(x))
    first = {"first_index": i, "base": x[i], "candidate": y[i]}
    return first | {k: error[k] for k in ("max_abs", "max_index", "relative_l2")}


def measure(order, execute, record):
    if len(order) != len(NAMES) or set(order) != set(NAMES):
        raise ValueError("each build must run exactly once per pair")
    arms, images, vectors = {}, {}, {}
    for name in order:
        row, samples, memory, elapsed = execute(name)
        images[name] = memory.pop("_images")
        window = driver.clock_window(samples, row)
        data = {k: row[k] for k in ("first", "losses", "final")}
        data["first_step_loss"] = [row["first_step_loss"]]
        vectors[name] = data
        arms[name] = {
            **{k: v for k, v in row.items() if k not in ("first", "final")},
            "clocks": window,
            "clock_sampling": driver.clock_sampling(window),
            "memory": memory,
            "process_ns": elapsed,
            "f32_sha256": {k: check.f32_digest(v) for k, v in data.items()},
        }
    spread, issues = clock_result(arms, order)
    errors = {
        k: mismatch(v, vectors["candidate"][k])
        for k, v in vectors["base"].items()
        if arms["base"]["f32_sha256"][k] != arms["candidate"]["f32_sha256"][k]
    }
    models = {n: vectors[n] for n in NAMES}
    return {
        "order": order,
        "arms": arms,
        "clock_spread": spread,
        "clock_issues": issues,
        "cuda_files": driver.compare_cuda_files(images["base"], images["candidate"]),
        "bitwise_equal": not errors,
        "mismatches": errors,
        "quality": driver.quality_student.evaluate(record, models),
    }


def summary(pairs, steps):
    # A worker exits before the next starts. Replaying the same capture twice
    # can otherwise inflate the sign test even with a valid shuffled order.
    end = 0
    for pair in pairs:
        for name in pair["order"]:
            arm = pair["arms"][name]
            if arm["start_unix_ns"] < end:
                raise ValueError("overlapping or out-of-order student windows")
            end = arm["end_unix_ns"]
    rows = {n: [p["arms"][n] for p in pairs] for n in NAMES}
    times = {n: [a["times_ns"] for a in rows[n]] for n in NAMES}
    result = {n: driver.summarize(times[n], steps) for n in NAMES}
    result["ratio"] = "candidate/base"
    result["paired"] = driver.compare_blocks(times["candidate"], times["base"])
    driver.apply_holm({"fit": result})
    result["repeatable"] = {}
    for n, group in rows.items():
        ref = group[0]["f32_sha256"]
        result["repeatable"][n] = all(
            a["f32_sha256"] == ref and not a["repeat_loss_max_spread"] for a in group
        )
    checks = {
        "clock_matched": all(not p["clock_issues"] for p in pairs),
        "files_matched": all(p["cuda_files"]["matched"] for p in pairs),
        "bitwise_equal": all(p["bitwise_equal"] for p in pairs),
    }
    passed = all(checks.values()) and all(result["repeatable"].values())
    return {**result, **checks, "diagnostic_only": not passed}


def run(args, path):
    programs = {n: getattr(args, n).resolve(strict=True) for n in NAMES}
    env = os.environ.copy()

    def identity():
        return {n: check.binary_id(p) for n, p in programs.items()}

    ids, digest = identity(), check.binary_id(path)
    record = json.loads(path.read_bytes(), object_pairs_hook=check._unique)
    steps = len(record["policy_batches"])
    if not steps or steps % args.group:
        raise ValueError("group must divide the positive step count")
    expected = {k: record[k] for k in ("width", "blocks", "rate", "epsilon")}
    expected.update(steps=steps, group_steps=args.group, repeats=args.repeats)
    expected.update(warmup_ms=args.warmup_ms, augmentation=record.get("augmentation"))
    expected["separate_values"] = record["source"] != "roots"
    options = (args.group, args.repeats, "--warmup-ms", args.warmup_ms)

    def verify():
        if identity() != ids or check.binary_id(path) != digest:
            raise ValueError("student program or record changed during comparison")

    def execute(name):
        command = [programs[name], "--student-training", path, *map(str, options)]
        raw, samples, memory, elapsed = driver.capture(command, env)
        verify()
        row = driver.read_fit(raw, digest, "rust")
        for k, v in expected.items():
            if row[k] != v:
                raise ValueError(f"{name} differs from the request on {k}")
        return row, samples, memory, elapsed

    order = schedule(args.seed, args.blocks)
    info = {"order": order, "seed": args.seed, "gpu": driver.accelerator(0)}
    info.update(program_sha256=ids, record_sha256=digest)
    info.update(clock_interval_ns=driver.POLL_NS, clock_rule=driver.clock_rule())
    pairs = []
    for names in order:
        verify()
        pairs.append(measure(names, execute, record))
    return {"run": info, "pairs": pairs, "summary": summary(pairs, steps)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*NAMES, "record"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--group", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--warmup-ms", type=int, default=2200)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--seed", type=int, default=48271)
    args = parser.parse_args()
    if min(args.group, args.repeats) < 1 or args.warmup_ms < 0:
        parser.error("expected positive group and repeats and nonnegative warmup")
    if args.blocks < 2 or args.blocks % 2:
        parser.error("use a positive even number of pairs")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "archive.json"
        path.write_bytes(args.record.read_bytes())
        print(json.dumps(run(args, path), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
