"""Replay the paid traces, then reconstruct all pool masks independently."""

import csv
import hashlib
import lzma
import math
import subprocess
from collections import defaultdict
from fractions import Fraction
from typing import NamedTuple

from bridge import (
    BANDS,
    FIXED,
    THRESHOLDS,
    checker,
    forward,
    prefix_row,
    require,
    scores,
    take,
)

CAPS = (96, 96, 144, 192)
SLOTS = ("first", "extra", "native144", "native192")
COSTS = "panel group stage tasks calibration probes accepted discarded lost_goals lost_falls starts failures setup_ns schedule_ns collect_ns primitive_ns suffix_ns score_ns csv_sha256"
PREFIX = "panel band roots pilot_commands shared_commands nonprefix first_difference_min first_difference_max"


class Task(NamedTuple):
    draw: int
    band: int
    hazard: float
    counts: list
    views: list

    def guard(self, slot, t):
        h, n = self.counts[slot]
        return self.views[slot]["Interrupt" if not n or h * 64 > n * t else "Suffix"]


class Pool(NamedTuple):
    tasks: list
    plans: dict


def assign(t, counts):
    require(len(counts) == 6 and t in THRESHOLDS, "scheduler inputs")
    score = [
        Fraction((64 * h - n * t) ** 2, n * t * (64 - t)) if n else Fraction(-1)
        for h, n in counts
    ]
    best = sorted(range(6), key=score.__getitem__)[:3]
    stop = [j for j in best if score[j] <= 1]
    return sum(2**j for j in best), sum(2**j for j in stop), 7, 2 ** len(stop) - 1


def first(seed):
    """First word of xoshiro256++ from the task or shuffle index."""
    mask = 2**64 - 1

    def word(i):
        x = (seed + i * 0x9E3779B97F4A7C15) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return x ^ (x >> 31)

    r = (word(1) + word(4)) & mask
    return (((r << 23) | (r >> 41)) + word(1)) & mask


def law(seed, draw, b):
    u = min(((first(seed ^ draw) >> 11) + 0.5) / 2**53, 1 - 2**-53)
    if b == 5:
        if u < 0.018 / 0.118:
            return 0.002 + math.sqrt(0.118 * 0.018 * u)
        return 0.12 - math.sqrt(0.118 * 0.10 * (1 - u))
    low, high = {2: (0.002, 0.02), 3: (0.12, 0.45), 4: (0.02, 0.12)}[b]
    return low + u * (high - low)


def routed(src, h, oracle, checks):
    for raw in src:
        h.update(raw)
        if raw.startswith((b"case,", b"policy,")):
            oracle.write(raw)
        if not raw.startswith((b"pool,", b"plan,", b"policy,L")):
            checks.write(raw)
        yield raw.decode("ascii")


def crosscheck(a, b, summary):
    for x, y in zip(a, b, strict=True):
        n = len(x) // 4
        shared = 0
        while (
            shared < n
            and x[4 * shared : 4 * shared + 4] == y[4 * shared : 4 * shared + 4]
        ):
            shared += 1
        summary[0] += 1
        summary[1] += n
        summary[2] += shared
        if n != shared:
            summary[3] += 1
            summary[4] = min(summary[4], shared + 1)
            summary[5] = max(summary[5], shared + 1)


def task(rows, seed, id_, transfer, choice, spent, prefix):
    b = 5 if transfer else 2 + (id_ % 16) // 2
    hazard = law(seed, id_, b)
    setup = None
    original = None
    counts = []
    views = []
    cutoffs = (
        THRESHOLDS
        if choice is None
        else sorted(
            {4, 8, *(choice[k] for k in ("Quota", "Rotation", "Early", "Fixed"))}
        )
    )
    for i, cap in enumerate(CAPS):
        *_, p, fee, bits = take(rows, "case", id_, b, cap)
        require(
            abs(hazard - float(p)) < 1e-14 and int(fee) == (0 if i == 1 else 432),
            "wrong law or fee",
        )
        _, current = take(rows, "setup")
        require(current and setup in (None, current), "changed calibration")
        setup = current
        tokens = take(rows, "calls", 75)[2:]
        require(len(tokens) == 18, "root count")
        total = 0
        for s, token in enumerate(tokens):
            fields, _ = prefix_row(token, b, s, cap, "75")
            total += fields[5]
            require(
                len(token.partition("|")[2]) == 4 * (fields[0] + fields[2]),
                "missing command",
            )
            for j, k in enumerate((1, 3, 4, 13, 14)):
                spent[i][j] += fields[k]
        if i == 0:
            original = [tok.partition("|")[2] for tok in tokens]
        if i == 3:
            crosscheck(original, [tok.partition("|")[2] for tok in tokens], prefix[b])
        *_, traces = take(rows, "evidence", 75)
        paths = traces.removesuffix("/").split("/") if traces else []
        failed = sum(x.endswith("1") for x in paths)
        require(len(paths) == total, "missing complete skills")
        spent[i][5] += total
        spent[i][6] += failed
        if i == 1:
            failed += counts[0][0]
            total += counts[0][1]
        counts.append((failed, total))
        expected = "".join(
            str(int(not total or 64 * failed > total * t)) for t in cutoffs
        )
        require(bits == expected, "wrong interruption decision")
        values = {}
        actions = {}
        durations = range(7) if choice is None else (choice["Length"],)
        names = (*FIXED, *(f"L{x}" for x in durations)) if cap == 144 else FIXED
        for name in names:
            r = take(rows, "policy", name)
            values[name] = scores(r, b)[:6]
            actions[name] = r[2]
            if name.startswith("L"):
                limit = 3 * int(name[1])
                target = "".join(
                    "1" if a == "3" and 18 - s > limit else a
                    for s, a in enumerate(actions["Suffix"])
                )
                require(target == r[2], "length control")
        views.append(values)
    return Task(id_, b, float(p), counts, views)


def pool(rows, seed, index, transfer, choice, spent, prefix):
    counts = [tuple(map(int, x.split(":"))) for x in take(rows, "pool", index)[2:]]
    require(
        len(counts) == 6 and all(0 <= a <= b <= 96 * 18 for a, b in counts),
        "pilot counts",
    )
    plans = {}
    thresholds = THRESHOLDS if choice is None else (choice["Quota"],)
    for t in thresholds:
        plan = tuple(map(int, take(rows, "plan", t)[2:]))
        require(plan == assign(t, counts), "wrong plan")
        plans[t] = plan
    order = sorted(
        range(16 * index, 16 * index + 6), key=lambda j: first(seed ^ (j + 8))
    )
    tasks = [task(rows, seed, j, transfer, choice, spent, prefix) for j in order]
    require(counts == [x.counts[0] for x in tasks], "non-pilot evidence")
    return Pool(tasks, plans)


def replay(folder, work, seeds, panels, choice=None):
    n = 6 * sum(a + b for a, b in panels.values())
    evidence = {}
    ledger = []
    overlaps = []
    with (
        forward(True, n * (23 if choice is None else 17)) as oracle,
        subprocess.Popen([checker(work), str(16 * n)], stdin=subprocess.PIPE) as child,
    ):
        try:
            for name, (regular, shift) in panels.items():
                h = hashlib.sha256()
                prefix = defaultdict(lambda: [0, 0, 0, 0, 10**6, 0])
                timings = iter((folder / f"{name}.time.tsv").read_text().splitlines())
                with lzma.open(folder / f"{name}.csv.xz") as src:
                    rows = csv.reader(routed(src, h, oracle, child.stdin))
                    for group, start, size in (
                        ("main", 0, regular),
                        ("transfer", regular, shift),
                    ):
                        if not size:
                            continue
                        spent = [[0] * 7 for _ in CAPS]
                        evidence[name, group] = [
                            pool(
                                rows,
                                seeds[name],
                                j,
                                group == "transfer",
                                choice,
                                spent,
                                prefix,
                            )
                            for j in range(start, start + size)
                        ]
                        for i, cap in enumerate(CAPS):
                            key, slot, *amounts = next(timings).split()
                            times = list(map(int, amounts))
                            require(key == group and int(slot) == i, "clock slot")
                            require(
                                len(times) == 6
                                and min(times[2:]) > 0
                                and all(
                                    (n > 0 if i == 0 else n == 0) for n in times[:2]
                                ),
                                "clock reading",
                            )
                            require(sum(spent[i][:3]) == 6 * size * 18 * cap, "budget")
                            ledger.append(
                                [
                                    name,
                                    group,
                                    SLOTS[i],
                                    size * 6,
                                    432 * size * 6 if not i else 0,
                                    *spent[i],
                                    *times,
                                ]
                            )
                    require(
                        next(rows, None) is None and next(timings, None) is None,
                        "extra records",
                    )
                for r in ledger:
                    if r[0] == name:
                        r.append(h.hexdigest())
                overlaps.extend(
                    (name, BANDS[b], *v[:4], *(v[4:] if v[3] else ("NA", "NA")))
                    for b, v in sorted(prefix.items())
                )
        finally:
            child.stdin.close()
        require(child.wait() == 0, "fit reconstruction failed")
    return evidence, ledger, overlaps
