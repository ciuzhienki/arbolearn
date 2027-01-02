"""Strict reader for paired tapes. Fail closed on missing rows or unexpected requests."""

import gzip
import math
import re

import audit
from design import (
    ARMS,
    CELLS,
    HERE,
    PHASES,
    TARGETS,
    N,
    build,
    gate,
    require,
    reveal,
    roles,
    selection,
    trials,
    verify,
)


def paths(phase):
    return [
        phase + ".attempt",
        phase + ".seeds",
        *(f"{phase}-{i}.tsv.gz" for i in range(N)),
    ]


def read(path, seeds, jobs, full):
    with gzip.open(path, "rt") as f:
        env, tape, *rows = [line.rstrip("\n").split("\t") for line in f]
    require(
        len(env) == 13
        and env[0] == "host"
        and env[1] == build.digest((HERE / "lock.sha256").read_bytes()),
        "source fingerprint",
    )
    require(
        re.fullmatch("[0-9a-f]{64}", env[2])
        and env[3].startswith("cargo ")
        and env[4].startswith("rustc "),
        "worker metadata",
    )
    require(
        env[5] == "Linux" and env[6] and env[7] and env[8] == "1", "worker environment"
    )
    runtime = list(map(int, env[9:]))
    require(min(runtime) >= 0 and runtime[0] > 0 and runtime[3] > 0, "worker costs")
    starts, data = audit.inputs(tape, seeds)
    raw = iter(rows)
    scores, costs, spec, calls, failed = {}, {}, {}, {}, {}
    checked = 0
    free = {}
    for job in jobs:
        arm, idx, mask = job.split(":")
        fit = (arm, int(idx))
        line = next(raw, None)
        require(
            line is not None and len(line) >= 3 and line[1] == job,
            "missing ordered fit",
        )
        if line[0] == "fail":
            require(len(line) == 3 and int(line[2]) > 0, "failure metadata")
            failed[fit] = int(line[2])
            continue
        require(line[0] == "fit" and len(line) == 7, "unknown fit row")
        core, uniform, ema, fork = map(int, line[2:6])
        loss = float(line[6])
        require(
            math.isfinite(loss) and loss >= 0 and core > 0 and fork > 0,
            "fit loss or clock",
        )
        require(
            uniform >= 0
            and ema >= 0
            and (uniform > 0) == ("M" in mask and arm != "Y")
            and (ema > 0) == ("E" in mask),
            "average clocks",
        )
        cost = sum(data[2:]) + core + fork
        for r in mask:
            free[(*fit, r)] = cost
            costs[(*fit, r)] = cost + {"L": 0, "M": uniform, "E": ema}[r]
        scoring = 0
        for cell in CELLS:
            for r in mask:
                row = next(raw, None)
                require(
                    row is not None and len(row) == 6 and row[:3] == ["read", cell, r],
                    "missing readout",
                )
                elapsed = int(row[3])
                require(elapsed > 0, "evaluation clock")
                scoring += elapsed
                ordinary, protected, count = audit.score(
                    starts, cell == "shift", row[5], row[4], full
                )
                checked += count
                for target, score in zip(TARGETS, [ordinary, protected], strict=True):
                    scores[(*fit, r), cell, target] = score
                episodes = row[5].split(",")
                calls[fit, cell, r] = (sum(map(len, episodes)), elapsed)
        spec[fit] = (core, uniform, ema, fork, scoring, loss)
    require(next(raw, None) is None, "extra records")
    require(len(jobs) == len(spec) + len(failed), "duplicate fit")
    return {
        "scores": scores,
        "cost": costs,
        "free": free,
        "failed": failed,
        "spec": spec,
        "calls": calls,
        "checked": checked,
        "inputs": data,
        "host": env[1:9],
        "runtime": runtime,
        "steps": seeds[1] * 2 - 401,
        "clocks": seeds[:2],
    }


def phase_records(folder, phase, selected, seen, full):
    stamp, lock, worker = (
        (folder / (phase + ".attempt")).read_text().strip().split("\t")
    )
    require(
        int(stamp) > 0 and lock == build.digest((HERE / "lock.sha256").read_bytes()),
        "invalid attempt",
    )
    keys = roles(reveal(folder, phase), phase, seen)
    records = [
        read(folder / f"{phase}-{i}.tsv.gz", seeds, trials(selected, seeds[-1]), full)
        for i, seeds in enumerate(keys)
    ]
    require(
        all(r["host"][1] == worker and not r["failed"] for r in records),
        "failed attempt",
    )
    if selected is None:
        selected = selection(records)
    result = gate(records, selected, phase)
    return records, selected, result


def panels(folder, full=False):
    verify()
    seen = set()
    results = {}
    selected = None
    expected = set()
    for phase in PHASES:
        expected.update(paths(phase))
        records, selected, test = phase_records(folder, phase, selected, seen, full)
        results[phase] = (records, selected, test)
        if test["status"] != "pass":
            break
    require(
        {p.name for p in folder.iterdir()} == expected, "unexpected archive members"
    )
    hosts = {
        tuple(record["host"])
        for records, _, _ in results.values()
        for record in records
    }
    require(len(hosts) == 1, "inconsistent worker or environment")
    require(len(seen) == N * 7 * len(results), "stream count")
    require(not selected or set(selected) == set(ARMS) | {"Average"}, "partial choices")
    return results
