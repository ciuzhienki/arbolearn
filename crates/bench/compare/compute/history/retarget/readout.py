"""Validate observed sufficient statistics and reconstruct selected network scores."""

import gzip
import itertools
import math
import struct
import subprocess
from functools import cache

from targets import BUDGETS, CELL, jobs, oracle, require

NORMAL = struct.Struct("<90H")
WEIGHTS = struct.Struct("<227d")
ROW = struct.Struct("<3f")


def draw(seed, i):
    mod = 2**64
    x = (seed + (i + 1) * 0x9E3779B97F4A7C15) % mod
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) % mod
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) % mod
    return ((x ^ (x >> 31)) >> 11) / 2**53


def orders(seed):
    def shuffle(n, base):
        seq = list(range(n))
        for offset in range(n - 1):
            k = n - 1 - offset
            other = int(draw(seed, base + offset) * (k + 1))
            seq[k], seq[other] = seq[other], seq[k]
        return seq

    matrix = [None] * 30
    for row in range(6):
        anchors = shuffle(5, 6 * row)
        actions = shuffle(3, 6 * row + 4)
        for j, x in enumerate(anchors):
            at = j % 3
            matrix[6 * x + row] = tuple(actions[at:] + actions[:at])
    return tuple(matrix)


@cache
def probabilities(task):
    return tuple(oracle.law(task, k // 3, k % 3)[0] for k in range(90))


def count(inputs, counter):
    payload = b"".join(
        struct.pack("<Q90d", j.seeds[0], *probabilities(j.task)) for j in inputs
    )
    return NORMAL.iter_unpack(subprocess.check_output([counter], input=payload))


def rewards(task, row):
    t = row // 2 % 3
    return {
        "dispatch": 1 + 0.15 * t,
        "reserve": 0.25 + 0.25 * t,
        "service": 0.6 + 0.4 * oracle.CONTEXTS[row // 6] / 16,
    }[task]


def data(job, raw, success):
    previous = [0] * 90
    for t in BUDGETS:
        records = []
        for k, (hits, p) in enumerate(
            zip(next(success), probabilities(job.task), strict=True)
        ):
            r, h = CELL.unpack(raw.read(CELL.size))
            require(0 <= hits - previous[k] <= 336, "non-nested count")
            if job.index == 0:
                require(
                    hits == sum(draw(job.seeds[0], i * 90 + k) < p for i in range(t)),
                    "independent event count",
                )
            previous[k] = hits
            row, a = divmod(k, 3)
            reward = oracle.law(job.task, row, a)[1]
            expected = t * reward + (hits - t * p) * rewards(job.task, row)
            require(
                h == (hits if row % 6 < 4 else 0) and abs(r - expected) < 1e-8,
                "empirical label",
            )
            records.append((r / t, h / t))
        yield t, records


def mean(models, rule):
    suffix = models[-(2, 3, 5, 7)[rule - 3] :] if rule >= 3 else models
    params = list(suffix[0])
    for j, model in enumerate(suffix[1:], 2):
        alpha = {1: 0.25, 2: 0.5}.get(rule, 1 / j)
        params = [x + alpha * (y - x) for x, y in zip(params, model, strict=True)]
    return params


def infer(model, n):
    out = []
    for k in range(n):
        x = 2 * oracle.CONTEXTS[k // 6] / 16 - 1
        t = k // 2 % 3 - 1
        s = 2 * (k % 2) - 1
        h = [
            max(
                0.0,
                model[96 + j] + x * model[j] + t * model[32 + j] + s * model[64 + j],
            )
            for j in range(32)
        ]
        for a in range(3):
            z = model[224 + a]
            for j, val in enumerate(h):
                z += model[128 + 32 * a + j] * val
            out.append(z)
    return struct.pack(f"<{3 * n}f", *out)


def greedy(raw):
    return bytes(row.index(max(row)) for row in ROW.iter_unpack(raw))


def outputs(job, raw, clock):
    preds = {}
    fit = {}
    costs = {}
    sample = next(clock)
    for v, loss, t, rules in job.reads():
        trained = next(clock)
        if (v, loss) in fit:
            require(trained > fit[v, loss], "non-increasing clock")
        fit[v, loss] = trained
        local = {}
        for a in rules:
            key = v, t, loss, a
            costs[key] = (trained, next(clock), next(clock))
            local[a] = raw.read(job.rows * (1 if a == 7 else ROW.size))
            if a == 7:
                require(
                    len(local[a]) == job.rows and max(local[a]) < 3, "invalid actions"
                )
                preds[key] = local[a]
            else:
                q = struct.unpack(f"<{3 * job.rows}f", local[a])
                require(all(map(math.isfinite, q)), "invalid Q")
                preds[key] = q
        if job.index == 0:
            models = [WEIGHTS.unpack(raw.read(WEIGHTS.size)) for _ in range(9)]
            require(
                all(map(math.isfinite, itertools.chain.from_iterable(models))),
                "witness weights",
            )
            for a in rules:
                packed = infer(mean(models, a % 7), job.rows)
                require(
                    local[a] == (greedy(packed) if a == 7 else packed), "witness scores"
                )
    return preds, (sample, costs)


def read(folder, panel, root, controls, counter):
    entries = list(jobs(panel, root, controls))
    counts = count(entries, counter)
    with (
        gzip.open(folder / f"{panel}.bin.gz", "rb") as raw,
        gzip.open(folder / f"{panel}.time.gz", "rb") as timing,
    ):
        for job in entries:
            packet = job.packet()
            require(raw.read(len(packet)) == packet, "incorrect worker packet")
            order = orders(job.seeds[-1])
            require(
                raw.read(90) == bytes(itertools.chain.from_iterable(order)),
                "wrong action mask",
            )
            observed = dict(data(job, raw, counts))
            n = 1 + sum(1 + 2 * len(rules) for *_, rules in job.reads())
            times = struct.unpack(f"<{n}Q", timing.read(8 * n))
            require(all(t > 0 for t in times), "clock sample")
            clock = iter(times)
            pred, cost = outputs(job, raw, clock)
            require(next(clock, None) is None, "extra time")
            yield job, order, observed, pred, cost
        require(
            not raw.read(1) and not timing.read(1) and next(counts, None) is None,
            "trailing record",
        )
