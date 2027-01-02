"""Sampling, choices and cost definitions shared by data collection and review."""

import itertools
import json
import math
import statistics as st
import struct
import sys
from pathlib import Path
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import oracle
from records import digest, require

sys.path.pop(0)

TASKS = ("dispatch", "reserve")
SIZES = {"development": 12, "screen": 24}
STOPS = (48, 192)
MASK = (1 << 64) - 1
INC = 0x9E3779B97F4A7C15
BATCH = 90
RATES = (0.004, 0.008, 0.016, 0.032)
TABLES = {
    "selection": "task loss period rate read value best best_loss best_last matched",
    "decision": "scope controls passed advance",
    "windows": "task stop budget_ns s u a",
    "calibration": "task fraction adam",
    "screen": "task control early late mean se ratio both_severe any_severe worst useful safe passed",
    "policies": "task basis stop method steps region samples value regret hits agreement gap_error",
    "contrasts": "task basis stop method control n mean se losses severe worst",
    "costs": "task basis stop method steps draws draw_ns fit_ns average_ns total_ns infer54_ns",
    "signals": "panel task method steps observations nonpositive zeros tiny min_positive eta50 eta95 eta_max move_max shrink_mean shrink50 shrink95",
    "resources": "panel task histories draws extra_draws fits updates queries sample_ns shared_ns fit_ns mean_ns inference_ns label_ns count_ns solve_ns worker_ns child_s high_water_kib verify_ns selection_ns",
    "witness": "panel task method max_score_error max_signal_error steps rises largest_rise",
}
TIMED = {"windows", "resources", "costs"}


def manifest(folder, files):
    return "".join(f"{digest(folder / name)}  {name}\n" for name in files)


def opening():
    paths = [p + ".seeds" for p in SIZES]
    require(manifest(HERE, paths) == (HERE / "seeds.sha256").read_text(), "seed hash")
    spans = []
    keys = {}
    inverse = pow(INC, -1, 2**64)
    for panel, size in SIZES.items():
        rows = json.loads((HERE / f"{panel}.seeds").read_bytes())
        require(tuple(rows) == TASKS, "tasks")
        for task, entries in rows.items():
            require(len(entries) == size, "history count")
            for entry in entries:
                require(len(entry) == 3 + (panel == "development"), "key count")
                for seed, n in zip(entry, [227, 192 * BATCH, 192 * BATCH, 96 * BATCH]):
                    require(type(seed) is int and 0 <= seed <= MASK, "key range")
                    # SplitMix inputs are seed + INC * counter in the ring of u64.
                    start = ((seed * inverse) + 1) & MASK
                    spans.append((start, start + n))
            keys[panel, task] = entries
    spans.sort()
    require(spans[-1][1] <= 2**64 + spans[0][0], "wrapping collision")
    require(all(a[1] <= b[0] for a, b in itertools.pairwise(spans)), "stream collision")
    return keys


def draw(seed, i):
    z = (seed + INC * (i + 1)) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return ((z ^ (z >> 31)) >> 11) / (1 << 53)


def offer(task, row, action):
    p, mean = oracle.law(task, row, action)
    stage = (row // 2) % 3
    x, good = (row // 6) / 4, row % 2
    a = action
    if task == "dispatch":
        pays = [
            (1 + 0.15 * stage) * y - 0.08 * a * a - 0.06 * a - 0.08 * (1 - good)
            for y in range(2)
        ]
    else:
        pays = [
            (0.14 + 0.055 * x) * a
            - 0.03 * a * (a - 1)
            + 0.38 * good
            - (1 - y) * (0.25 + 0.25 * stage)
            for y in range(2)
        ]
    require(abs((1 - p) * pays[0] + p * pays[1] - mean) < 1e-12, "law consistency")
    return p, pays


def table(rows, interpolate):
    if not interpolate:
        return rows
    following = []
    for i in range(24):
        following.append(
            [
                tuple((x + y) * 0.5 for x, y in zip(a, b))
                for a, b in zip(rows[i], rows[i + 6])
            ]
        )
    return rows + following


def solve(rows, policy=None):
    values = [0.0] * len(rows)
    qs = [0.0] * (3 * len(rows))
    for row in reversed(range(len(rows))):
        j = row // 2 * 2 + 2
        for a, (r, p) in enumerate(rows[row]):
            future = 0.0
            if row % 6 < 4:
                future = 0.95 * ((1 - p) * values[j] + p * values[j + 1])
            qs[3 * row + a] = r + future
        if policy is None:
            values[row] = max(qs[3 * row : 3 * row + 3])
        else:
            v = policy[3 * row : 3 * row + 3]
            values[row] = qs[3 * row + v.index(max(v))]
    return math.fsum(values) / len(values), qs


def observations(task, seeds, fingerprint, witness):
    offers = [offer(task, k // 3, k % 3) for k in range(BATCH)]
    frames, count, reward = [], [0] * BATCH, [0.0] * BATCH
    clocks, planner = [0, 0, 0], {}
    check = 0
    for update in range(1, 193):
        halves = []
        for seed in seeds[1:3]:
            half = []
            for k, (p, pays) in enumerate(offers):
                y = int(draw(seed, (update - 1) * 90 + k) < p)
                r = pays[y]
                state = k // 3
                j = (state // 2 + 1) * 2 + y if state % 6 < 4 else 31
                bits = int.from_bytes(struct.pack(">d", r), "big")
                check = ((check * 0x100000001B3 + bits) * 0x100000001B3 + j) & MASK
                half.append((r, y))
            halves.append(half)
        if witness:
            frames.append(halves)
        start = perf_counter_ns()
        for half in halves:
            for k, (r, y) in enumerate(half):
                count[k] += y
                reward[k] += r
        clocks[1] += perf_counter_ns() - start
        if update in STOPS:
            start = perf_counter_ns()
            planner[update] = solve(table(aggregate(reward, count, 2 * update), True))[
                1
            ]
            clocks[2] += perf_counter_ns() - start
    require(check == fingerprint, "observation checksum")
    labels = None
    if len(seeds) == 4:
        start = perf_counter_ns()
        n, rewards = [0] * 90, [0.0] * 90
        for i in range(96):
            for k, (p, pays) in enumerate(offers):
                y = int(draw(seeds[3], 90 * i + k) < p)
                n[k] += y
                rewards[k] += pays[y]
        labels = aggregate(rewards, n, 96)
        clocks[0] = perf_counter_ns() - start
    return frames, planner, labels, clocks


def aggregate(rewards, count, n):
    return [
        [(rewards[k] / n, count[k] / n) for k in range(i, i + 3)]
        for i in range(0, 90, 3)
    ]


def specifics(key):
    code, read = key
    return (
        "square" if code < 10 else "huber",
        1 if (code - 2) % 8 < 4 else 14,
        RATES[(code - 2) % 4],
        read,
    )


def choose(scores):
    def best(pred):
        items = sorted(k for k in scores if pred(*k))
        maximum = max(scores[k] for k in items)
        return next(k for k in items if scores[k] >= maximum - 1e-10)

    return {
        "S": (0, "L"),
        "U": (1, "L"),
        "SM": (0, "M"),
        "UM": (1, "M"),
        "A": best(lambda c, r: True),
        "square": best(lambda c, r: c < 10),
        "huber": best(lambda c, r: c >= 10),
        "last": best(lambda c, r: r == "L"),
        "matched": best(lambda c, r: c < 6 and r == "L"),
        "square4": (2, "L"),
        "huber4": (10, "L"),
        "F": (18, "L"),
    }


def split_ratio(row):
    d, g2, c, _, _ = row
    return max(0.0, d) / g2 if g2 and c else 0.0


def fraction(rows):
    return st.fmean(split_ratio(x) for r in rows for x in r.report[0])


def order(index, methods):
    codes = list(range(18)) if not methods else sorted({k for k, r in methods.values()})
    shift = index % len(codes)
    return codes[shift:] + codes[:shift]


def training(row, step, key):
    i = step // 12
    code, read = key
    init, times, means = row.clocks[code]
    draws = sum(row.draw[:i])
    update = row.initial + init + sum(times[:i])
    mean = sum(means[:i]) if read == "M" else 0
    return draws, update, mean, draws + update + mean


def match(rows, stop, methods):
    def median(method, t):
        return st.median(training(row, t, methods[method])[-1] for row in rows)

    keys = "SUA"
    cap = min(median(k, stop) for k in keys)
    dates = [
        max((t for t in range(12, stop + 1, 12) if median(k, t) <= cap), default=0)
        for k in keys
    ]
    return cap, *dates
