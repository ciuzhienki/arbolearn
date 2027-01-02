"""Reconstruct requests, determinant choices, and linear coefficients independently."""

import gzip
import hashlib
import json
import math
import struct
import sys
from collections import Counter
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction
from functools import cache
from pathlib import Path

import worker

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent / "first"
sys.path.insert(1, str(FIRST))
from world import EPS, POSITIONS, Process, collect, law, process, require

# isort: split
import review as ref

ROWS = struct.Struct("<BH32s288d")


def det(matrix):
    """Fraction-free elimination on positive-definite integer matrices."""
    data = [r[:] for r in matrix]
    prev = 1
    for i in range(5):
        pivot = data[i][i]
        require(pivot > 0, "singular design")
        for j in range(i + 1, 6):
            for k in range(i + 1, 6):
                data[j][k] = (data[j][k] * pivot - data[j][i] * data[i][k]) // prev
        prev = pivot
    return data[-1][-1]


@cache
def features(layout):
    return [ref.feature(layout[i // 6], i) for i in range(30)]


def rank_one(matrix, z):
    return [
        [v + z[i] * z[j] for j, v in enumerate(row)] for i, row in enumerate(matrix)
    ]


def audit_design(layout, plan):
    order, stats = plan
    require(len(order) == 180, "schedule size")
    reward = live = [[16 * int(i == j) for i in range(6)] for j in range(6)]
    vectors = [[int(4 * x) for x in z] for z in features(layout)]
    for chosen in order:
        baseline = det(live)

        def criterion(i, reward=reward, live=live, baseline=baseline):
            z = vectors[i]
            return det(rank_one(reward, z)) * (
                det(rank_one(live, z)) if i % 6 < 4 else baseline
            )

        require(chosen == max(range(30), key=criterion), "different determinant choice")
        reward = rank_one(reward, vectors[chosen])
        if chosen % 6 < 4:
            live = rank_one(live, vectors[chosen])
    require(
        stats == [180, sum(k % 6 < 4 for k in order), det(reward), det(live)],
        "update accounting",
    )


@cache
def env(task):
    if task != "series":
        return process(task, "source")
    m = Process("throughput", "source")
    for j, row in enumerate(m.cells):
        t, s = divmod(j % 6, 2)
        for a in range(3):
            p, (lo, hi) = law("throughput", POSITIONS[j // 6], t, s, a)
            row[a] = float((lo + (hi - lo) * p * p) / 100), float(p * p)
    m.opt, m.actions = m.values("max")
    m.random, _ = m.values("random")
    m.top = m.mean(m.opt)
    m.uniform = m.mean(m.random)
    m.gap = m.top - m.uniform
    require(m.gap > 0, "no decision gap")
    return m


def allocations(prefix, order):
    schedules = [[] for _ in range(8)]
    for j in range(30):
        iid = collect.Source(prefix, "action/" + str(j))
        perm = collect.Source(prefix, "perm/" + str(j))
        actions = [iid.below(3) for _ in range(24)]
        groups = [perm.order(3) for _ in range(6)]
        for i, stop in enumerate((3, 4, 18, 24)):
            schedules[i].extend(actions[:stop].count(a) for a in range(3))
        for i, k in enumerate((1, 6)):
            bag = Counter(a for group in groups[:k] for a in group)
            require(
                set(bag) == {0, 1, 2} and set(bag.values()) == {k},
                "permutation coverage",
            )
            schedules[4 + i].extend(bag[a] for a in range(3))
            schedules[6 + i].extend([order[: 30 * k].count(j)] * 3)
    return schedules


def replay(root, task, index, plans, record):
    marker, used, expected, *_ = ROWS.unpack(record)
    prefix = f"design/1/{root}/{task}/{index}/"
    layout = tuple(
        sorted([0, 2, 6, 8, 1 + 6 * collect.Source(prefix, "layout").below(2)])
    )
    require(marker == layout[2], "layout")
    budgets = allocations(prefix, plans[layout])
    sizes = [max(item) for item in zip(*budgets, strict=True)]
    require(used == sum(sizes), "coupled calls")
    bank = []
    for k, n in enumerate(sizes):
        j, a = divmod(k, 3)
        t, s = divmod(j % 6, 2)
        p, (low, high) = law(
            "throughput" if task == "series" else task,
            Fraction(layout[j // 6], 8),
            t,
            s,
            a,
        )
        if task == "series":
            p = p**2
        rng = collect.Source(prefix, f"draw/{j}/{a}")
        y = bytes(rng.below(p.denominator) < p.numerator for _ in range(n))
        bank.append((low, high, y))
    logs = []
    digest = hashlib.sha256()
    for sizes, calls in zip(
        budgets, (90, 120, 540, 720, 90, 540, 90, 540), strict=True
    ):
        require(sum(sizes) == calls, "charged budget")
        entries = []
        for k, (n, (low, high, y)) in enumerate(zip(sizes, bank, strict=True)):
            ones = y[:n].count(1)
            cell = n, (n - ones) * low + ones * high, ones if k % 18 < 12 else 0
            digest.update(struct.pack("<BhB", *cell))
            entries.append(cell)
        logs.append(entries)
    require(digest.digest() == expected, "paired observations")
    return layout, logs, used


@cache
def gram(layout, weights):
    design = features(layout)
    ids = [i for i, n in enumerate(weights) if n]
    matrix = [
        [
            D(j == k) + sum(weights[i] * design[i][j] * design[i][k] for i in ids)
            for j in range(6)
        ]
        for k in range(6)
    ]
    inv, _ = ref.inverse(matrix)
    require(inv is not None, "singular shifted system")
    return inv


def coefficients(layout, log):
    z = features(layout)
    for live in (0, 1):
        for a in range(3):
            rows = log[a::3]
            weights = tuple(
                c[0] if not live or j % 6 < 4 else 0 for j, c in enumerate(rows)
            )
            rhs = [
                sum(
                    (
                        z[j][k] * row[1 + live]
                        for j, row in enumerate(rows)
                        if weights[j]
                    ),
                    D(0),
                )
                / (1 if live else 100)
                for k in range(6)
            ]
            yield ref.multiply(gram(layout, weights), rhs)


@cache
def inputs():
    return [ref.feature(D(x.numerator) / 2, i) for x in POSITIONS for i in range(6)]


def forecast(weights, decimal):
    if decimal:
        m = [ref.multiply(inputs(), w) for w in weights]
        discount = ref.DISCOUNT
    else:
        m = [
            [
                math.fsum(a * b for a, b in zip(w, row, strict=True))
                for row in float_inputs()
            ]
            for w in weights
        ]
        discount = 0.95
    scores = [[0] * 3 for _ in range(48)]
    for i in reversed(range(48)):
        for a in range(3):
            q = m[a][i]
            if i % 6 < 4:
                j = i - i % 2 + 2
                p = min(1, max(0, m[3 + a][i]))
                q += discount * ((1 - p) * max(scores[j]) + p * max(scores[j + 1]))
            scores[i][a] = q
    return scores


@cache
def float_inputs():
    return [[float(x) for x in row] for row in inputs()]


def assess(layout, logs, record, task):
    weights = ROWS.unpack(record)[3:]
    peak = 0.0
    result = []
    for k, log in enumerate(logs):
        beta = list(coefficients(layout, log))
        actual = [weights[i : i + 6] for i in range(36 * k, 36 * k + 36, 6)]
        require(all(math.isfinite(x) for w in actual for x in w), "coefficients")
        gap = max(
            abs(float(x) - y)
            for r, s in zip(beta, actual, strict=True)
            for x, y in zip(r, s, strict=True)
        )
        native = forecast(actual, False)
        check = forecast(beta, True)
        gap = max(
            gap,
            max(
                abs(float(x) - y)
                for r, s in zip(check, native, strict=True)
                for x, y in zip(r, s, strict=True)
            ),
        )
        policy = [
            next(a for a, q in enumerate(row) if max(row) - q <= EPS) for row in native
        ]
        require(gap <= 1e-8 and ref.decision(check) == policy, "policy mismatch")
        peak = max(peak, gap)
        support = sum(n > 0 for n, _, _ in log)
        states = sum(any(c[0] for c in log[j : j + 3]) for j in range(0, 90, 3))
        result.append((*env(task).evaluate(policy), support, states))
    return result, peak


def group(job):
    root, label, task, data, plans = job
    require(len(data) == worker.COUNT * ROWS.size, "block size")
    observations = []
    calls = 0
    maximum = 0.0
    with localcontext() as ctx:
        ctx.prec = 44
        for i in range(worker.COUNT):
            record = data[i * ROWS.size : (i + 1) * ROWS.size]
            layout, logs, used = replay(root, task, i, plans, record)
            calls += used
            row, peak = assess(layout, logs, record, task)
            maximum = max(maximum, peak)
            observations.append(row)
    return label, task, observations, calls, maximum


def packets(folder):
    ref.verify_manifest(HERE / "lock.sha256", HERE)
    ref.verify_manifest(HERE / "source.sha256", HERE)
    ref.verify_manifest(HERE / "commitment.sha256", HERE)
    require(
        sorted(p.name for p in folder.iterdir()) == ["fits.gz", "run.json"],
        "record set",
    )
    info = json.loads((folder / "run.json").read_bytes())
    roots = [(HERE / f"{k}.seed").read_bytes() for k in "AB"]
    require(
        [worker.sha(x) for x in roots] == info["seeds"] and roots[0] != roots[1],
        "root identity",
    )
    require(info["worker"] == collect.digest(HERE / "worker.py"), "wrong worker")
    require(
        len(info["processes"]) == 8
        and 0 < info["workers"] <= 8
        and info["elapsed_ns"] > info["design_ns"] > 0,
        "run clock",
    )
    plans = {}
    for layout, entry in zip(worker.LAYOUTS, info["plans"], strict=True):
        audit_design(layout, entry)
        plans[layout] = entry[0]
    require(collect.digest(folder / "fits.gz") == info["packed"], "packed checksum")
    data = gzip.decompress((folder / "fits.gz").read_bytes())
    size = worker.COUNT * ROWS.size
    require(
        worker.sha(data) == info["observations"] and len(data) == 8 * size,
        "measurements",
    )
    jobs = []
    for b, root in enumerate(roots):
        for task in ("recovery", "throughput", "buffer", "series"):
            i = len(jobs)
            label = "AB"[b]
            block = data[i * size : (i + 1) * size]
            mark, name, elapsed, cpu, digest, check_ns = info["processes"][i]
            require(
                (mark, name) == (label, task)
                and min(elapsed, cpu) > check_ns > 0
                and digest == worker.sha(block),
                "block seal",
            )
            jobs.append((root.decode().strip(), label, task, block, plans))
    return info, jobs
