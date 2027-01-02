"""Reconstruct samples, policies, timings, and development choices independently."""

import gzip
import hashlib
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import sample_minimum as run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(1, str(HERE.parent / "lag"))
import design_lag as lag
import evidence as audit
from design_lag import BUDGETS, TABLES, TASKS, e, require


def verify_manifest(folder, name):
    lines = (folder / name).read_text().splitlines()
    require(lines, "empty manifest")
    paths = []
    for line in lines:
        expected, key = line.split("  ", 1)
        require(run.digest(folder / key) == expected, f"changed {key}")
        paths.append(key)
    return sorted(paths)


def source():
    for name in ("source.sha256", "rust.sha256"):
        for line in (HERE / name).read_text().splitlines():
            expected, key = line.split("  ", 1)
            require(run.digest(ROOT / key) == expected, f"changed {key}")


def opening(panel, seen, folder=HERE):
    hashes = dict(
        line.split() for line in (HERE / "seeds.sha256").read_text().splitlines()
    )
    require(tuple(hashes) == tuple(run.SIZES), "panels")
    file = folder / f"{panel}.seeds"
    require(run.digest(file) == hashes[panel], "seed commitment")
    bases = json.loads(file.read_bytes())
    require(set(bases) == set(TASKS), "tasks")
    for values in bases.values():
        require(len(values) == 4 + (panel == "development"), "stream count")
        for b in values:
            require(
                type(b) is int
                and b % 4096 == 0
                and 2**55 <= b < 2**61
                and b not in seen,
                "stream",
            )
            seen.add(b)
    return bases


def label(kind, o, f):
    if kind == "M":
        return max(map(min, o, f))
    if kind == "D":
        return f[o.index(max(o))]
    require(kind in "SQ" and o == f, "frozen only")
    return max(f)


def forecast(w, xs, pred):
    ref = list(audit.forecast(w, xs))
    err = max(abs(a - b) for a, b in zip(ref, pred, strict=True))
    require(err < 1e-5, "forecast")
    for i, (a, b) in enumerate(
        zip(e.panel.policy(ref), e.panel.policy(pred), strict=True)
    ):
        if a != b:
            require(
                abs(pred[i * 3 + a] - pred[i * 3 + b]) <= 2 * err, "forecast choice"
            )
    return err


def witnesses(arm, xs, task, data):
    key = arm["key"]
    h = int(key[1:])
    dates = sorted(set().union(*map(audit.dates, BUDGETS)))
    require([t for t, _ in arm["trace"]] == dates, "readout dates")
    model = {t: audit.floats(bits, 227) for t, bits in arm["trace"]}
    require(
        [t for t, _ in arm["targets"]]
        == [1, 2, 7, 8, 14, 15, 28, 29, 100, 101, 335, 336, 337, 672],
        "probe dates",
    )
    a = data["visible"][0]
    _, r, b = e.laws(task, xs)[a]
    for t, (reward, online, target, y) in arm["targets"]:
        o, f = audit.floats(online, 3), audit.floats(target, 3)
        observed, actual = audit.floats([reward, y], 2)
        require(
            observed == audit.f32(r + b * (data["outcomes"][t - 1] & 1)), "probe reward"
        )
        if (t - 1) % h == 0:
            require(o == f, "hard copy")
        expected = observed + audit.f32(audit.f32(0.95) * label(key[0], o, f))
        require(actual == audit.f32(expected), "backup")
    errors = []
    for n, (last, mean, *_) in zip(BUDGETS, arm["windows"], strict=True):
        columns = zip(*(model[t] for t in audit.dates(n)), strict=True)
        average = tuple(audit.feedback(row) for row in columns)
        for weights, bits in ((model[n], last), (average, mean)):
            errors.append(forecast(weights, xs, audit.floats(bits, 18 * len(xs))))
    return max(errors)


def check(row, args, clocks, stage):
    require(row["args"] == args and [a["key"] for a in row["arms"]] == args[7:], "job")
    seeds = list(map(int, args[:4]))
    task = args[4]
    blind = args[5] == "test"
    witness = args[6] == "1"
    xs = tuple(sorted((0.0, 0.25, 0.75, 1.0, (0.125, 0.875)[seeds[2] % 2])))
    coords = xs + (e.MIDPOINTS if blind else ())
    data = row["data"]
    width = 6 * len(coords)
    require(
        len(data["plans"]) == 2
        and all(
            len(plans) == 3 and all(len(p) == width for p in plans)
            for plans in data["plans"]
        ),
        "plans",
    )
    for gap in range(1 + blind):
        region = slice(30, None) if gap else slice(0, 30)
        sample = data | {
            "plans": [[p[region] for p in plans] for plans in data["plans"]]
        }
        request = {"seeds": seeds, "blind": bool(gap), "witness": witness}
        audit.replay(task, xs, request, sample)
    errors = []
    for arm in row["arms"]:
        h = int(arm["key"][1:])
        if witness:
            errors.append(witnesses(arm, coords, task, data))
        else:
            require(not arm["trace"] and not arm["targets"], "unexpected witness")
        for n, (l, u, loss, copies) in zip(BUDGETS, arm["windows"], strict=True):
            require(copies == n // h and audit.floats([loss], 1)[0] >= 0, "update")
            for bits in (l, u):
                audit.floats(bits, 3 * width)
    shared, individual = row.pop("ns")

    def clock(kind, pair):
        for n, seq in zip(BUDGETS, pair, strict=True):
            require(
                len(seq) == (10 if kind == "shared" else 5)
                and all(type(t) is int and t > 0 for t in seq),
                "clock",
            )
            clocks[stage, task, kind, n].append(seq)
        width = 2 if kind == "shared" else 5
        require(
            all(a <= b for a, b in zip(pair[0][:width], pair[1][:width], strict=True)),
            "cumulative",
        )

    clock("shared", [[a, b, *times] for a, b, times in shared])
    for key, ns in zip(args[7:], individual, strict=True):
        clock(key, ns)
    return xs, max(errors, default=0.0)


def candidates(row, j):
    for arm in row["arms"]:
        for k, read in enumerate("LU"):
            scores = audit.floats(
                arm["windows"][j][k], 3 * len(row["data"]["plans"][j][0])
            )
            yield arm["key"] + read, (e.panel.policy(scores), scores)
    for name, policy in zip(TABLES, row["data"]["plans"][j], strict=True):
        yield name, (bytes(policy), None)


def panel(records, name, seeds, choices, clocks, hashes, stats):
    path = records / f"{name}.jsonl.gz"
    meta = json.loads((records / f"{name}.json").read_bytes())
    require(
        run.digest(path) == meta["file"]
        and meta["machine"] == "x86_64"
        and 0 < meta["workers"] <= meta["cpus"]
        and len(bytes.fromhex(meta["worker"])) == 32
        and all(
            math.isfinite(meta[k]) and meta[k] > 0
            for k in ("wall_ns", "user_s", "system_s")
        ),
        "receipt",
    )
    digest = hashlib.sha256()
    keys = {t: [a[:-1] for a in c[:3]] for t, c in choices.items()}
    high = 0.0
    with gzip.open(path, "rb") as f:
        for line, args in zip(f, run.jobs(name, seeds, keys), strict=True):
            row = json.loads(line)
            xs, err = check(row, args, clocks, name)
            high = max(err, high)
            digest.update(run.encode(row))
            yield row, xs
    hashes.append(f"{digest.hexdigest()}  {name}\n")
    stats.append([name, high])


def tune(rows, seeds):
    results = defaultdict(lambda: defaultdict(list))
    for row, xs in rows:
        task = row["args"][4]
        seed = seeds[task][4] + int(row["args"][6])
        table = list(lag.balanced(task, xs, seed))
        for j in (0, 1):
            policies = dict(candidates(row, j))
            values = lag.estimate(table, (a for a, _ in policies.values()))
            for key, r in zip(policies, values, strict=True):
                results[task][key].append(r)
    choices = {}
    scores = [("task", "candidate", "return")]
    for task in TASKS:
        require(
            all(len(v) == 2 * run.SIZES["development"] for v in results[task].values()),
            "development count",
        )
        means = {k: st.fmean(v) for k, v in results[task].items()}
        scores.extend((task, k, means[k]) for k in sorted(means))
        options = [
            [a + s for a in run.ARMS if a[0] in ("S", rule) for s in "LU"]
            for rule in "QDM"
        ]
        choices[task] = [lag.choose(means, group) for group in [*options, TABLES]]
    lock = [("task", "Q", "D", "M", "P"), *((t, *choices[t]) for t in TASKS)]
    return choices, lag.text(scores), lag.text(lock)
