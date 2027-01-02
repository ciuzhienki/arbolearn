"""Pick a common service configuration using only synthetic dense requests."""

import argparse
import json
import os
import shutil
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock

from engine import Engine, tuner
from positions import MODEL, checksum, encode, expect

PANEL = ((), (0,), (0, 360), (0, 360, 1))
GRID = ((16, 16), (32, 32), (64, 32), (64, 64), (128, 64))
ORDER = GRID + GRID[::-1]
REPEATS = (1, 64, 128, 64, 128, 64, 128)


def choices(records):
    totals = {point: [] for point in GRID}
    for record, point in zip(records, ORDER, strict=True):
        expect(tuple(record["point"]) == point, "calibration order")
        times = record["times"]
        expect(len(times) == len(REPEATS) and all(t > 0 for t in times), "timers")
        rows = (1 + sum(REPEATS)) * 2 * len(PANEL)
        expect(
            record["rows"] == rows and 0 < record["batches"] <= rows, "calibration work"
        )
        totals[point].append(sum(times[1:]))
    return {p: median(t) for p, t in totals.items()}


def choose(records):
    times = choices(records)
    return min(times, key=lambda p: (times[p], p))


def profile(binary, model, work):
    cfg = work / "calibration.json"
    expect(not cfg.exists(), "calibration already recorded")
    expect(
        len(os.sched_getaffinity(0)) == 3 and os.nice(0) == 15, "affinity or priority"
    )
    if not any((work / "data/opencltuning").glob("*.txt")):
        with Engine(binary, model, work, threads=16, batch=16, warm=True) as warm:
            warm.ask(PANEL, policy=False, timeout=480)
    code = checksum(binary)
    tuned = tuner(work)
    ref = None
    records = []
    for threads, batch in ORDER:
        with Engine(binary, model, work, threads=threads, batch=batch) as engine:
            values = engine.ask(PANEL, policy=False)
            if ref is None:
                ref = values
            expect(values == ref, "changed warm score")
            times = []
            for repeats in REPEATS:
                start = clock()
                ans = engine.ask(PANEL * repeats, policy=False)
                times.append(clock() - start)
                expect(ans == ref * repeats, "calibration score drift")
        records.append({"point": [threads, batch], "times": times, **engine.stats})
        print(threads, batch, sum(times[1:]) / 1e9, engine.stats, flush=True)
    expect(
        tuner(work) == tuned and checksum(binary) == code, "calibration inputs changed"
    )
    data = {
        "binary": code,
        "model": MODEL,
        "tuner": tuned,
        "gpu": engine.gpu,
        "samples": records,
        "chosen": choose(records),
        "scores": [x for x, _ in ref],
    }
    cfg.write_bytes(encode(data))
    print("Fastest dense configuration", data["chosen"])


def setup(work, binary):
    data = json.loads((work / "calibration.json").read_bytes())
    expect(
        checksum(binary) == data["binary"]
        and data["model"] == MODEL
        and data["tuner"] == tuner(work),
        "calibration identity",
    )
    expect(choose(data["samples"]) == tuple(data["chosen"]), "calibration selection")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--binary", default=shutil.which("katago"))
    args = parser.parse_args()
    expect(args.binary, "missing KataGo")
    args.work.mkdir(parents=True, exist_ok=True)
    profile(args.binary, args.model, args.work)
