"""Check the paired PPO panels and print signed seed-level contrasts as CSV."""

import argparse
import csv
import json
import math
import sys
from functools import cache
from itertools import combinations_with_replacement, product
from pathlib import Path
from random import Random
from statistics import fmean, median
from struct import Struct

DATA = Path(__file__).resolve().parents[5] / "docs/performance/budget/ppo"
sys.path.insert(0, str(DATA.parent))
from menus.means.oracle import words

PILOT = tuple(65_537 + 104_729 * i for i in range(8))
FOLLOW = tuple(range(12300, 12332))
TASKS = {"dispatch": (512, 4), "reach": (128, 16)}
CALIBRATION = [
    "pairs",
    "candidate",
    "reference",
    "max_reference",
    "beyond_limit",
    "geometric_stops",
    "cut_queries",
    "calibration_batches",
]
COUNTS = [
    "seed",
    "env",
    "samples",
    "updates",
    "adam",
    "tail_samples",
    "tail_adam",
    *CALIBRATION,
    "eval_seed",
    "eval_episodes",
    "eval_steps",
    "hits",
]
TIMES = ["collection_s", "training_s", "calibration_s"]
MEASURES = [
    "seconds",
    *TIMES,
    "mass_one_sum",
    "horizon_sum",
    "mean_return",
]
FIELDS = ["task", "fit", "phase", *COUNTS, *MEASURES, "gap"]


def check(ok, key):
    if not ok:
        raise ValueError(f"protocol mismatch at {key}")


def uniform(rng):
    return min(((next(rng) >> 11) + 0.5) * 2**-53, math.nextafter(1.0, 0.0))


@cache
def optimum(seed):
    # Rebuild the queues from the per-episode reset stream, including rounding durations to f32. Shorter jobs incur the larger multiplicities.
    starts = words(seed)
    f32 = Struct("f")

    def job(rng):
        return f32.unpack(f32.pack(0.1 + 0.9 * uniform(rng)))[0]

    total = 0.0
    for _ in range(512):
        stream = words(next(starts))
        next(stream)  # dynamics
        next(stream)  # actions
        jobs = sorted(job(stream) for _ in range(4))
        total += sum((4 - i) * t for i, t in enumerate(jobs))
    return total / 512


@cache
def reference_bounds(seed):
    # Simulate only the Reach survival coins. Natural termination can shorten each path. Neither policy predictions nor fitted weights enter this check.
    forks = words(seed ^ 0xC411BA7E00000000)
    lengths = []
    for _ in range(80 * 8):
        # Reset stream, three candidate streams, reference action, and dynamics.
        for _ in range(6):
            next(forks)
        survival = words(next(forks))
        length = 1
        while uniform(survival) < 0.96:
            length += 1
        lengths.append(length)
    return sum(lengths), max(lengths), sum(max(n - 24, 0) for n in lengths)


def validate(r):
    check(set(r) == set(FIELDS), "fields")
    task, seed, fit, phase = (r[k] for k in ("task", "seed", "fit", "phase"))
    key = task, seed, fit, phase
    check(all(type(r[k]) is int and r[k] >= 0 for k in COUNTS), key)
    check(all(math.isfinite(r[k]) for k in MEASURES), key)
    check(task in TASKS, key)
    n, horizon = TASKS[task]
    check(r["eval_seed"] == seed ^ 0xE7A1000000000000, key)
    check(r["eval_episodes"] == n and r["hits"] <= n, key)
    if task == "dispatch":
        gap = -r["mean_return"] / optimum(r["eval_seed"]) - 1
        check(r["eval_steps"] == 4 * n and gap >= -1e-12, key)
        check(math.isclose(r["gap"], gap, abs_tol=1e-12), key)
    else:
        check(n <= r["eval_steps"] <= 24 * n and r["gap"] is None, key)

    samples = r["samples"]
    check(r["updates"] == math.ceil(samples / 256), key)
    check(r["tail_samples"] == samples % 256, key)
    check(r["tail_adam"] == 4 * math.ceil((samples % 256) / 64), key)
    check(r["adam"] == 4 * math.ceil(samples / 64), key)
    check(r["env"] == samples + r["candidate"] + r["reference"], key)
    check(min(r["training_s"], r["collection_s"]) > 0, key)
    check(math.isclose(r["seconds"], sum(r[k] for k in TIMES)), key)
    if phase != "plan":
        check(all(r[k] == 0 for k in CALIBRATION), key)
        check(r["calibration_s"] == r["horizon_sum"] == r["mass_one_sum"] == 0, key)
        return
    p = 80 * 128 // horizon
    check(r["pairs"] == p and r["calibration_s"] > 0, key)
    check(p <= r["candidate"] <= p * horizon, key)
    check(1 <= r["max_reference"] <= 1024, key)
    check(p <= r["reference"] <= p * r["max_reference"], key)
    check(r["geometric_stops"] <= p and r["beyond_limit"] < r["reference"], key)
    check(r["cut_queries"] * (horizon - 1) + p <= r["candidate"], key)
    check(r["calibration_batches"] <= 80 * max(horizon + 1, r["max_reference"]), key)
    check(0 <= r["mass_one_sum"] <= 80.000001, key)
    check(79.999999 <= r["horizon_sum"] <= 80.000001 * horizon, key)
    if task == "dispatch":
        check(r["candidate"] == r["reference"] == 10_240, key)
        check(r["calibration_batches"] == 320 and r["max_reference"] == 4, key)
        check(r["geometric_stops"] == r["cut_queries"] == r["beyond_limit"] == 0, key)
    else:
        total, longest, over = reference_bounds(seed)
        check(r["reference"] <= total and r["max_reference"] <= longest, key)
        check(r["beyond_limit"] <= over, key)


def records(path):
    with path.open(encoding="utf-8", newline="") as f:
        if path.suffix == ".csv":
            rows = csv.DictReader(f)
            check(rows.fieldnames == FIELDS, "header")
            for row in rows:
                for k in COUNTS + MEASURES + ["gap"]:
                    row[k] = json.loads(row[k] or "null")
                yield row
        else:
            for line in f:
                row = json.loads(line)
                work = row.pop("work")
                check(row.keys().isdisjoint(work), "overlapping fields")
                if row["seed"] in PILOT:
                    row.setdefault("fit", "state")
                yield row | work


def read(paths):
    runs = {}
    for source in paths:
        for r in records(source):
            validate(r)
            key = r["task"], r["seed"], r["fit"]
            pair = runs.setdefault(key, {})
            check(r["phase"] not in pair, (key, "duplicate"))
            pair[r["phase"]] = r
    expected = set(product(TASKS, PILOT, ("state",)))
    expected.update(product(TASKS, FOLLOW, ("state", "action")))
    check(set(runs) == expected, "panels")
    for key, pair in runs.items():
        check({"plan", "gae", "gae_matched"} <= pair.keys(), key)
        total = pair["plan"]["env"]
        check(pair["plan"]["samples"] == pair["gae"]["env"] == 20_480, key)
        check(pair["gae_matched"]["env"] == total, key)
        check(len(pair) == 3 + bool(total % 256), key)
        if total % 256:
            check(pair.get("gae_pre_tail", {}).get("env") == total - total % 256, key)
    # Identical control trajectories should remain identical across the two reference experiments. Dispatch's extended controls also share a budget.
    for task, seed in product(TASKS, FOLLOW):
        a, b = (runs[task, seed, fit] for fit in ("state", "action"))
        for phase in ("gae", "gae_pre_tail", "gae_matched"):
            if phase in a and phase in b and a[phase]["env"] == b[phase]["env"]:
                for k in ("mean_return", "eval_steps", "hits", "gap"):
                    check(a[phase][k] == b[phase][k], (task, seed, phase, k))
    return runs


@cache
def resamples(n):
    if n == 8:
        # Collapse all 8^8 paired resamples to their 6435 sorted index tuples.
        return [
            (
                s,
                math.factorial(n)
                // math.prod(math.factorial(s.count(i)) for i in range(n)),
            )
            for s in combinations_with_replacement(range(n), n)
        ]
    check(n == 32, "panel size")
    rng = Random(20261227)
    return [(rng.choices(range(n), k=n), 1) for _ in range(16_384)]


def interval(delta):
    samples = resamples(len(delta))
    total = sum(m for _, m in samples)
    means = sorted((fmean(delta[i] for i in ids), m) for ids, m in samples)
    mass = 0
    lo = None
    for x, count in means:
        mass += count
        if lo is None and 40 * mass >= total:
            lo = x
        if 40 * mass >= 39 * total:
            return lo, x
    raise AssertionError("empty resample distribution")


def metric(r):
    if r["task"] == "dispatch":
        return 100 * r["gap"]
    return 100 * r["hits"] / r["eval_episodes"]


def summarize(panel, task, fit, control, left, right):
    sign = -1 if task == "dispatch" else 1
    diff = [sign * (metric(a) - metric(b)) for a, b in zip(left, right, strict=True)]
    returns = [a["mean_return"] - b["mean_return"] for a, b in zip(left, right)]
    lo, hi = interval(diff)
    rlo, rhi = interval(returns)
    return {
        "panel": panel,
        "task": task,
        "fit": fit,
        "control": control,
        "metric": fmean(map(metric, left)),
        "control_metric": fmean(map(metric, right)),
        "gain_pp": fmean(diff),
        "lo_pp": lo,
        "hi_pp": hi,
        "median_pp": median(diff),
        "wins": sum(d > 0 for d in diff),
        "ties": diff.count(0),
        "losses": sum(d < 0 for d in diff),
        "return_delta": fmean(returns),
        "lo_return": rlo,
        "hi_return": rhi,
        "horizon": fmean(r["horizon_sum"] / 80 for r in left),
        "one_step_mass": fmean(r["mass_one_sum"] / 80 for r in left),
        "env": median(r["env"] for r in left),
        "env_ratio": median(a["env"] / b["env"] for a, b in zip(left, right)),
        "calibration_s": median(r["calibration_s"] for r in left),
        "seconds": median(r["seconds"] for r in left),
        "seconds_ratio": median(
            a["seconds"] / b["seconds"] for a, b in zip(left, right)
        ),
    }


def contrasts(runs):
    for task in TASKS:
        for panel, seeds in (("pilot", PILOT), ("follow", FOLLOW)):
            for fit in ("state", "action") if seeds == FOLLOW else ("state",):
                pairs = [runs[task, seed, fit] for seed in seeds]
                plans = [p["plan"] for p in pairs]
                for phase in ("gae", "gae_matched", "gae_pre_tail"):
                    if not any(phase in p for p in pairs):
                        continue
                    controls = [p.get(phase, p["gae_matched"]) for p in pairs]
                    yield summarize(panel, task, fit, phase, plans, controls)
                if fit == "action":
                    controls = [runs[task, seed, "state"]["plan"] for seed in seeds]
                    yield summarize(panel, task, fit, "state", plans, controls)


def write(f, keys, rows):
    writer = csv.DictWriter(f, keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument(
        "--archive", type=Path, help="write a new validated per-seed CSV"
    )
    args = parser.parse_args()
    runs = read(args.paths or [DATA / "cases.csv"])
    if args.archive:
        with args.archive.open("x", encoding="utf-8", newline="") as f:
            write(f, FIELDS, (r for k in sorted(runs) for r in runs[k].values()))
    rows = list(contrasts(runs))
    write(sys.stdout, rows[0].keys(), rows)


if __name__ == "__main__":
    main()
