"""Validate the worker output against the requested order, timings and stream identity."""

import gzip
import hashlib
import json
import math
import resource
import struct
import subprocess
from dataclasses import dataclass, field
from time import perf_counter_ns

from checks import audit
from schedule import FIRST, PLANS, STOPS, UM, command, dates, replay, require, schedule


@dataclass
class Fit:
    init: int
    clocks: dict = field(default_factory=dict)
    pred: dict = field(default_factory=dict)
    inference: dict = field(default_factory=dict)


@dataclass
class History:
    checksum: int
    sampling: list
    shuffle: list
    charge: dict = field(default_factory=dict)
    planner: dict = field(default_factory=dict)
    init: dict = field(default_factory=dict)
    fits: dict = field(default_factory=dict)
    split: dict = field(default_factory=dict)
    labels: list = field(default_factory=list)


def read(lines, order, windows, fingerprint):
    def get(*expected):
        words = next(lines)
        require(
            words[: len(expected)] == list(map(str, expected)), f"expected {expected}"
        )
        return words[len(expected) :]

    def values(word):
        packed = bytes.fromhex(word)
        fingerprint.update(packed)
        scores = struct.unpack(">162d", packed)
        require(all(map(math.isfinite, scores)), "forecasts")
        return scores

    check, *clocks = map(int, get("T"))
    require(len(clocks) == 768 and min(clocks) > 0, "sampling clocks")
    row = History(check, clocks[:384], clocks[384:])
    fingerprint.update(struct.pack("<Q", check))
    for t in PLANS:
        count, solve, query, data = get("P", t)
        row.charge[t] = int(count), int(solve), int(query)
        require(min(row.charge[t]) >= 0 and int(count) > 0, "planner time")
        row.planner[t] = values(data)
    for design, codes in order.items():
        (init,) = get("D", design)
        row.init[design] = int(init)
        require(int(init) >= 0, "init time")
        history = row.fits[design] = {}
        stops = dates(design, windows)
        track = range(6, 769, 6) if design == "main" else stops
        for code in codes:
            (init,) = get("M", code)
            model = history[code] = Fit(int(init))
            require(model.init >= 0, "state initialization")
            last = (0, 0, 0, 0.0, 0)
            for t in track:
                if code == UM and design == "main" and t in STOPS:
                    ns, *words = get("V", t)
                    record = tuple(map(float, words))
                    require(
                        len(record) == 6
                        and all(map(math.isfinite, record))
                        and min(record) >= 0
                        and int(ns) > 0,
                        "gradient probe",
                    )
                    fingerprint.update(struct.pack("<6d", *record))
                    row.split[t] = int(ns), record
                update, mean, zero, peak, denied = get("C", t)
                current = (int(update), int(mean), int(zero), float(peak), int(denied))
                require(
                    all(x >= y for x, y in zip(current, last))
                    and int(update) > last[0]
                    and int(mean) > last[1],
                    "training clock",
                )
                require(
                    math.isfinite(current[3])
                    and current[4] <= current[2]
                    and (code == 1 or current[4] == 0)
                    and current[2] <= t * (6 if design == "small" else 1),
                    "step data",
                )
                fingerprint.update(struct.pack("<QdQ", *current[2:]))
                model.clocks[t] = last = current
                if t in stops:
                    for readout in "LM" if code == UM or code >= FIRST else "M":
                        export, infer, score = get("Q", t, readout)
                        require(
                            int(infer) > 0
                            and int(export) >= 0
                            and (readout != "L" or int(export) == 0),
                            "inference",
                        )
                        model.inference[t, readout] = int(export), int(infer)
                        model.pred[t, readout] = values(score)
    return row


def durations(row):
    total = [
        sum(row.sampling),
        sum(row.shuffle),
        sum(row.init.values()),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
    total[6] = sum(v[0] for v in row.split.values())
    total[7] = row.charge[768][0] + sum(v[1] + v[2] for v in row.charge.values())
    for design, history in row.fits.items():
        for model in history.values():
            updates, mean, *_ = model.clocks[768]
            total[3] += model.init + updates
            total[4] += mean
            total[5] += sum(a + b for a, b in model.inference.values())
            total[8] += 1
            total[9] += 768 * (6 if design == "small" else 1)
    return total


def child():
    stats = resource.getrusage(resource.RUSAGE_CHILDREN)
    return stats.ru_utime + stats.ru_stime, stats.ru_maxrss


def collect(key, keys, choices, worker, folder, stats):
    panel, task = key
    name = f"{panel}-{task}"
    path = folder / f"{name}.txt.gz"
    clock = folder / f"{name}.json"
    picks, windows = choices
    batch = command(task, keys, picks, windows)
    if worker:
        prev, _ = child()
        start = perf_counter_ns()
        job = subprocess.run([worker], input=batch, check=False, stdout=subprocess.PIPE)
        wall = perf_counter_ns() - start
        cpu, peak = child()
        if job.returncode:
            with (folder / f"{name}.partial").open("xb") as out:
                out.write(job.stdout)
            job.check_returncode()
        with path.open("xb") as out:
            out.write(gzip.compress(job.stdout, compresslevel=2, mtime=0))
        del job

    label_ns = 0
    rows = []
    digest = hashlib.sha256(batch)
    raw = gzip.decompress(path.read_bytes())
    lines = iter(line.split() for line in raw.decode("ascii").splitlines())
    start = perf_counter_ns()
    for i, stream in enumerate(keys):
        row = read(lines, schedule(i, task, picks), windows, digest)
        frames, cost = replay(task, stream, row, i == 0)
        label_ns += cost
        if i == 0:
            stats["witness"].extend(audit(panel, task, stream[0], frames, row, picks))
        rows.append(row)
    verify_ns = perf_counter_ns() - start
    require(next(lines, None) is None, "trailing records")
    costs = [sum(col) for col in zip(*(durations(r) for r in rows))]
    if worker:
        with clock.open("x") as out:
            print(json.dumps([wall, cpu - prev, peak, label_ns, verify_ns]), file=out)
    wall, cpu, peak, label_ns, verify_ns = json.loads(clock.read_bytes())
    require(wall >= sum(costs[:8]) and min(cpu, peak) > 0, "worker time")
    require(
        verify_ns >= label_ns and (label_ns == 0) == (panel == "screen"),
        "selection labels",
    )
    n = len(rows)
    stats["resources"].append(
        (
            panel,
            task,
            n,
            n * 69120,
            0 if picks else n * 8640,
            *costs,
            wall,
            cpu,
            peak,
            label_ns,
            verify_ns,
        )
    )
    return rows, f"{digest.hexdigest()}  {name}\n"
