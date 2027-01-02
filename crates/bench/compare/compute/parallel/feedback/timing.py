"""Prepare and check the warm CPU timing comparison."""
# usage: python3 -BS timing.py prepare PANELS KEY DIRECTORY | review JOBS RECORDS OUTPUT

import argparse
import hashlib
import statistics
from collections import defaultdict
from pathlib import Path

from review import export
from schedule import AIRFOIL, CASES, HEADER, STEPS, WIDTH, check, rates, seed

METHODS = (
    "budget",
    "pairs",
    "feedback",
    "inverse",
    "logfit",
    "quota",
    "quota-fit",
    "full",
    "full-fit",
    "hajek",
    "winner",
    "fill",
)
SEED_SHA256 = "70228b6bef9dbc320ab04a5640101b57b4467d123396c56723b19d59acc1e6bf"
N = 24


def prepare(root, keyfile, out):
    raw = bytes.fromhex(keyfile.read_text())
    check(hashlib.sha256(raw).hexdigest() == SEED_SHA256, "wrong timing keys")
    chosen = rates(root, "a")
    out.mkdir(parents=True)
    with (out / "jobs").open("x") as stream:
        for task in CASES:
            for i in range(-1, N):
                k = seed(raw, "time", task, i)
                order = sorted(
                    METHODS, key=lambda m: hashlib.sha256(f"{k}/{m}".encode()).digest()
                )
                methods = [f"{m}@{chosen[task, m][0]}" for m in order + order[::-1]]
                print("fit", 2, k, task, "prior@0", *methods, file=stream)
    (out / "airfoil.sha256").write_text(AIRFOIL + "  airfoil_self_noise.dat\n")


def paired(lines, job):
    kind, panel, world, case, *options = job.split()
    check(kind == "fit" and panel == "2", "wrong job")
    result = defaultdict(list)
    for choice in options:
        name, rate = choice.split("@")
        elapsed = 0
        for step in STEPS:
            row = dict(zip(HEADER["fit"].split(), next(lines).split(), strict=True))
            check(
                (row["panel"], row["seed"], row["task"], row["method"])
                == (panel, world, case, name),
                "timing identity",
            )
            check(
                int(row["step"]) == step and float(row["rate"]) == float(rate),
                "checkpoint",
            )
            t = int(row.pop("ns"))
            check(t >= elapsed and t > 0, "timer")
            elapsed = t
            result[name, step].append((row, t))
    data = {}
    for (name, step), trials in result.items():
        check(len(trials) == (1 if name == "prior" else 2), "repetitions")
        row, t = trials[0]
        check(row == trials[-1][0], "paired answers")
        data[name, step] = (
            float(row["kl"]),
            int(row["paid"]),
            int(row["unique"]),
            (t + trials[-1][1]) / 2,
        )
    check(len(data) == (len(METHODS) + 1) * len(STEPS), "missing method")
    return case, data


def summary(jobs, records):
    lines = iter(records)
    measures = defaultdict(list)
    for j, job in enumerate(jobs):
        case, data = paired(lines, job)
        check(case == CASES[j // (N + 1)], "case order")
        if j % (N + 1) == 0:
            continue
        prior = data["prior", 512][0]
        ref = data["full-fit", 512][0]
        goal = ref + 0.05 * max(0, prior - ref) + 1e-8
        for name in METHODS:

            def add(metric, value, case=case, name=name):
                measures[case, name, metric].append(value)

            _, cost, unique, time = data[name, 512]
            add("paid", cost)
            add("unique", unique)
            add("ms", time * 1e-6)
            add("first_us", data[name, 1][-1] * 1e-3)
            add("ratio_budget", time / data["budget", 512][-1])
            if cost < 512 * WIDTH[case]:
                for dense in ("full", "full-fit"):
                    add(
                        f"break_{dense}",
                        (time - data[dense, 512][-1]) / (512 * WIDTH[case] - cost),
                    )
            success = [
                data[name, step] for step in STEPS if data[name, step][0] <= goal
            ]
            add("reached", int(bool(success)))
            if success:
                add("cost_to_goal", success[0][1])
                add("ms_to_goal", success[0][-1] * 1e-6)
            for model in (1, 2) if case == "airfoil" else (1,):
                for charge in (0, 1000, 100000):
                    for budget in (10, 100):
                        loss = prior
                        for step in STEPS:
                            trial = data[name, step]
                            if trial[-1] + charge * trial[model] <= budget * 10**6:
                                loss = trial[0]
                        add(f"kl_{model}_{charge}_{budget}", loss)
    check(next(lines, None) is None and j + 1 == (N + 1) * len(CASES), "record count")
    return measures


def review(jobs, records, out):
    with jobs.open() as tasks, records.open() as lines:
        values = summary(tasks, lines)
    rows = []
    for (case, name, measure), v in sorted(values.items()):
        check(len(v) == N or measure.endswith("_to_goal"), "number of worlds")
        qs = statistics.quantiles(v, n=20, method="inclusive") if len(v) > 1 else v
        rows.append(
            (
                case,
                name,
                measure,
                len(v),
                statistics.fmean(v),
                statistics.median(v),
                qs[0],
                qs[-1],
            )
        )
    out.mkdir()
    export(out, "costs", "task method metric count mean median p05 p95", rows)
    print(len(CASES) * N, "paired timing worlds verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "review"))
    parser.add_argument("paths", type=Path, nargs=3)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else review)(*args.paths)
