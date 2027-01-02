"""Schedule and check forward and reverse fit times for each training seed."""
# usage: python3 -BS timing.py prepare|run|check ROOT DIRECTORY --worker FILE [--other DIRECTORY]

import argparse
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median

from effects import require
from seal import verify

# isort: split
from jobs import Stream, data, inputs, key, save, sha

NAMES = [
    "scheduled",
    "roots",
    "labels",
    "forward",
    "backward",
    "updates",
    "wide",
    "credit",
    "saturated",
]


def trials(rows, material):
    by_seed = defaultdict(list)
    for job in rows:
        if job[1] not in {"Power", "Prior"}:
            by_seed[job[-1]].append(job)
    seeds = list(by_seed)
    require(
        len(seeds) == 8 and all(len(v) == 52 for v in by_seed.values()), "timing grid"
    )
    rng = Stream(int.from_bytes(material[:8], "big"))
    yield from ((-1, job) for job in by_seed[seeds[0]])
    for n, s in enumerate(2 * seeds):
        work = by_seed[s].copy()
        for k in range(51, 0, -1):
            j = rng.rank(k + 1)
            work[j], work[k] = work[k], work[j]
        for batch in [work, reversed(work)]:
            for job in batch:
                yield n, job


def commands(jobs):
    return inputs([(index, *job[1:]) for index, (_, job) in enumerate(jobs)])


def read(path):
    with path.open() as f:
        for j, line in enumerate(f):
            r = list(map(int, line.split()))
            require(len(r) == 11 and r[0] == j and min(r) >= 0, "timing log")
            yield r[1:-1], r[-1]


def per_method(base, where, jobs):
    reference = list(read(base / "fit/cost"))
    stats = defaultdict(lambda: defaultdict(list))
    fixed = {}
    drift = set()
    for k, ((n, job), (counts, ns)) in enumerate(
        zip(jobs, read(where / "cost"), strict=True)
    ):
        j, name, t, _, _ = job
        require(ns > 0, "nonpositive time")
        model = sha(where / "models" / f"{k}.bin")
        pair = (counts, model)
        if j in fixed:
            require(pair == fixed[j], ("repetition", j))
        else:
            fixed[j] = pair
            if pair != (reference[j][0], sha(base / "fit/models" / f"{j}.bin")):
                drift.add(j)
        if n >= 0:
            stats[t, name][n].append(ns)
    times = {}
    for method, values in stats.items():
        require(
            set(values) == set(range(16)) and all(len(v) == 2 for v in values.values()),
            method,
        )
        times[method] = [math.sqrt(a * b) / 1e6 for a, b in values.values()]
    return times, sorted(drift)


def report(base, where, jobs, locks):
    require((where / "jobs").read_bytes() == commands(jobs), "schedule changed")
    times, drift = per_method(base, where, jobs)
    ratios = {}
    for temp in (1, 2):
        best, _, _, same = locks[str(temp)]
        for a, b in [("Mean4", "Mean"), (best, same), (best, "Dense4")]:
            q = sorted(
                x / y for x, y in zip(times[temp, a], times[temp, b], strict=True)
            )
            passed = median(q) <= 0.9 and q[14] < 1 and sum(x > 1.1 for x in q) <= 1
            ratios[f"{temp} {a}/{b}"] = [
                q[1],
                median(q),
                q[14],
                q[-1],
                sum(x > 1.1 for x in q),
                passed,
            ]
    return {
        "models_changed": drift,
        "milliseconds": {f"{t} {n}": v for (t, n), v in times.items()},
        "contrasts": ratios,
    }


def run(base, worker, where, mode, other):
    rows, locks = verify(base, worker)
    ordered = list(trials(rows, key("cost", base / "cost.seed")))
    shared, _ = data(base / "games", "fit")
    if mode != "check":
        where.mkdir(parents=True)
        packet = commands(ordered)
        (where / "jobs").write_bytes(packet)
        if mode == "prepare":
            print("commands", len(ordered), sha(where / "jobs"))
            return
        models = where / "models"
        models.mkdir()
        with (where / "cost").open("xb") as log:
            subprocess.run(
                [worker, "train", models, *shared], input=packet, stdout=log, check=True
            )
    reports = [report(base, where, ordered, locks)]
    if other is not None:
        reports.append(report(base, other, ordered, locks))
    for r in reports:
        print("changed", len(r["models_changed"]))
        for k, values in r["contrasts"].items():
            print(k, *values)
    if mode == "check":
        save(where / ("both.json" if other is not None else "report.json"), reports)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("prepare", "run", "check"))
    cli.add_argument("root", type=Path)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--worker", type=Path, required=True)
    cli.add_argument("--other", type=Path)
    opt = cli.parse_args()
    run(opt.root, opt.worker, opt.directory, opt.mode, opt.other)
