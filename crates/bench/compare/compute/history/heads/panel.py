# usage: python3 -BS panel.py --records PATH [--runner BINARY]
"""Run or inspect the six development processes on their specified inputs."""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path

TEST = "dqn::plan::cpu::decision::compute::owner::owner_probe"
NAMES = ("Cliff", "Lake", "Inventory")
ORDER = "CAOFB"
BASE = "fe1c62e0812bc76d771aadb9b154d83b7b3576f0d4e94fb0d4d915ac6178211b"
STAGED = "5b0f8d6830f26e740dea7f0a191bb682d7c6b110174c125d699d0df3cf3de677"
HERE = Path(__file__).resolve().parent


def settings(case):
    n = case % len(NAMES)
    index = case % len(ORDER)
    period = 2 if case < len(NAMES) else 7
    cycle = ORDER[index:] + ORDER[:index]
    return {
        "task": n,
        "seed": 6732301 + n,
        "period": period,
        "model": 0,
        "steps": 336,
        "order": cycle + cycle[::-1],
    }


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def parse(output):
    rows = [
        s.partition("HEADS ")[2].split() for s in output.splitlines() if "HEADS " in s
    ]
    if len(rows) != 11 or rows[0] != ["verified"] or "1 passed; 0 failed" not in output:
        raise ValueError("incomplete or unverified development process")
    return [[arm, *map(int, numbers)] for arm, *numbers in rows[1:]]


def registration():
    lock = HERE / "source.sha256"
    for line in lock.read_text().splitlines():
        key, name = line.split("  ", 1)
        if digest(HERE / name) != key:
            raise ValueError("development source changed")
    return digest(lock)


def run(records, runner):
    import resource

    source = registration()
    binary = runner.resolve(strict=True)
    info = json.loads((binary.parent / "build.json").read_bytes())
    if (
        info["binary"] != digest(binary)
        or info["source"] != BASE
        or digest(binary.parent / "heads.sha256") != STAGED
        or digest(binary.parent / "inputs.sha256") != BASE
        or info["arch"] != platform.machine()
        or info["profile"] != "release"
    ):
        raise ValueError("wrong runner")
    for line in (binary.parent / "heads.sha256").read_text().splitlines():
        key, name = line.split("  ", 1)
        if digest(binary.parent / name) != key:
            raise ValueError("staged source changed")
    cpu = next(
        (
            s.partition(":")[2].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        None,
    )
    if len(os.sched_getaffinity(0)) != 1 or not cpu:
        raise ValueError("use one pinned Linux CPU with a reported model")
    records.mkdir(parents=True, exist_ok=False)
    for case in range(6):
        cfg = settings(case)
        env = (
            os.environ
            | {"RAYON_NUM_THREADS": "1"}
            | {f"HEADS_{k.upper()}": str(v) for k, v in cfg.items()}
        )
        cmd = [binary, "--ignored", "--exact", TEST, "--test-threads=1", "--nocapture"]
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.monotonic_ns()
        outcome = subprocess.run(
            cmd, env=env, check=True, capture_output=True, text=True
        )
        elapsed = time.monotonic_ns() - start
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        used = after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime
        row = {
            "case": case,
            "config": cfg,
            "binary": info["binary"],
            "source": info["source"],
            "staged": STAGED,
            "collector": source,
            "cpu": cpu,
            "arch": platform.machine(),
            "cargo": info["cargo"],
            "rustc": info["rustc"],
            "elapsed_ns": elapsed,
            "cpu_ns": round(used * 1e9),
            "data": parse(outcome.stdout),
        }
        with (records / f"case{case}.json").open("x") as stream:
            stream.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")


def result(case, row):
    cfg = settings(case)
    if row["case"] != case or row["config"] != cfg:
        raise ValueError("condition mismatch")
    clock = row["data"]
    if "".join(r[0] for r in clock) != cfg["order"]:
        raise ValueError("unbalanced order")
    charge = {
        "C": 0,
        "A": 336 // cfg["period"],
        "B": 336 // cfg["period"],
        "F": 336,
        "O": 0,
    }
    for arm, begin, learned, total, count in clock:
        if len(arm) != 1 or not all(
            type(v) is int for v in (begin, learned, total, count)
        ):
            raise ValueError("invalid observation")
        if not (0 < begin < learned < total and count == charge[arm]):
            raise ValueError("missing index, refresh count or nonmonotone clock")
    if (
        sum(r[3] for r in clock) > row["elapsed_ns"]
        or min(row["elapsed_ns"], row["cpu_ns"]) <= 0
    ):
        raise ValueError("bad process cost")

    def ratio(a, b, rows):
        def mean(modes):
            xs = [r[3] for r in rows if r[0] in modes]
            return math.prod(xs) ** (1 / len(xs))

        return mean(a) / mean(b)

    ratios = [ratio(m, "O", clock) for m in ("C", "F", "AB")]
    sham = ratio("A", "B", clock)
    halves = [ratio("AB", "O", rows) for rows in (clock[:5], clock[5:])]

    # Fourth powers avoid rounded decisions on exact threshold cases.
    def power(modes):
        return math.prod(r[3] for r in clock if r[0] in modes) ** (2 // len(modes))

    gain = min(power("AB"), power("F")) * 20**4 >= power("O") * 21**4
    safe = (
        min(power(m) for m in ("C", "F", "AB")) * 11**4 >= power("O") * 10**4
        and max(power("A"), power("B")) * 20**4 <= min(power("A"), power("B")) * 21**4
    )
    return (*ratios, sham, *halves), gain, safe


def review(records):
    if {p.name for p in records.iterdir()} != {f"case{i}.json" for i in range(6)}:
        raise ValueError("unexpected development inventory")
    lock = registration()
    info = set()
    outcomes = []
    for i in range(6):
        row = json.loads((records / f"case{i}.json").read_bytes())
        if (row["source"], row["staged"], row["collector"]) != (BASE, STAGED, lock):
            raise ValueError("unregistered sources")
        info.add(tuple(row[k] for k in ("binary", "cpu", "arch", "cargo", "rustc")))
        outcomes.append(result(i, row))
    if len(info) != 1:
        raise ValueError("mixed builds")
    yield "period\ttask\tcursor\tfresh\tcache\tsham\tfirst\tsecond\tadvantage\tcontrol\tadvance"
    for i, (ratios, gain, safe) in enumerate(outcomes):
        cfg = settings(i)
        start = i - (i % 3)
        group = outcomes[start : start + 3]
        advance = sum(r[1] for r in group) >= 2 and all(r[2] for r in group)
        yield "\t".join(
            (
                str(cfg["period"]),
                NAMES[cfg["task"]],
                *(f"{v:.5f}" for v in ratios),
                *(str(int(x)) for x in (gain, safe, advance)),
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--runner", type=Path)
    args = parser.parse_args()
    if args.runner:
        run(args.records, args.runner)
    print("\n".join(review(args.records)))
