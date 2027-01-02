"""Verify every sampled aggregate and reconstruct witnesses for the paired study."""

import gzip
import itertools
import math
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import worlds as w
from build import build
from worlds import CUTS, MASKS, e, m, require

BLOCK = struct.Struct("<2Q90d")
HITS = struct.Struct("<90H")
STEP = struct.Struct("<H")


def supported(orders, visible):
    return tuple(a in row[:visible] for row in orders for a in range(3))


def counts(jobs):
    """Probe packets use five groups of 18 thresholds for 28 passes through 90 slots."""
    data = bytearray()
    for job in jobs:
        training, *probes = job.labels()
        for laws in probes:
            data.extend(BLOCK.pack(job.seeds[7], 2, *([v[0] for v in laws] * 5)))
        for seed in (job.seeds[3], job.seeds[5]):
            for visible in MASKS:
                mask = supported(m.orders(job.seeds[2]), visible)
                limits = (
                    row[0] if keep else 0.0
                    for row, keep in zip(training, mask, strict=True)
                )
                data.extend(BLOCK.pack(seed, visible, *limits))
    with tempfile.TemporaryDirectory() as tmp:
        counter = Path(tmp) / "count"
        build(counter, counts=True)
        stream = HITS.iter_unpack(subprocess.check_output([counter], input=data))
    for job in jobs:
        for _ in range(5):
            trials = next(stream)
            yield tuple(sum(trials[k::18]) for k in range(18))
        for _ in range(4 * len(CUTS)):
            yield next(stream)
    require(next(stream, None) is None, "unexpected counter packet")


def cells(raw, law, seed, mask, n, hits, direct):
    table = []
    for k, ((prob, offset, bonus), keep, count) in enumerate(
        zip(law, mask, hits, strict=True)
    ):
        total = n if keep else 0
        if direct:
            expected = sum(
                e.data.draw(seed, i) < prob
                for i in range(k, len(law) * total, len(law))
            )
            require(count == expected, "independent count")
        reward, h, observed = e.records.numbers(raw, m.CELL)
        require(
            observed == total
            and count == h <= observed
            and abs(reward - observed * offset - h * bonus) < 1e-8,
            "wrong observation",
        )
        table.append((reward, h if k % 18 < 12 else 0, observed))
    return table


def prediction(model, xs):
    actions = bytearray()
    triple = struct.Struct("<3f")
    for x, t, s in itertools.product(xs, (-1, 0, 1), (-1, 1)):
        hidden = [
            max(
                0.0,
                model[96 + i]
                + (2 * x - 1) * model[i]
                + t * model[i + 32]
                + s * model[i + 64],
            )
            for i in range(32)
        ]
        q = []
        for a in range(3):
            v = model[224 + a]
            for j, y in enumerate(hidden):
                v += y * model[128 + 32 * a + j]
            q.append(v)
        rounded = triple.unpack(triple.pack(*q))
        require(all(map(math.isfinite, rounded)), "invalid scores")
        actions.append(rounded.index(max(rounded)))
    return bytes(actions)


def witness(raw, job, anchor, center, gap):
    models = [e.records.numbers(raw, e.data.MODEL) for _ in range(9)]
    weights, *_ = e.data.audit.coefficients([(0.0,) * 90] * 9)
    xs = job.xs + ((0.5, 0.375, 0.625) if center else ()) + (e.MIDPOINTS if gap else ())
    for j, name in enumerate((*w.RULES, "F")):
        if j == 7:
            model = models[-1]
        else:
            active = [
                model for model, wt in zip(models, weights[name], strict=True) if wt
            ]
            model = list(active[0])
            for i, src in enumerate(active[1:], 2):
                f = {"ema25": 0.25, "ema50": 0.5}.get(name, 1 / i)
                model = [a + f * (b - a) for a, b in zip(model, src, strict=True)]
            direct = e.data.audit.mix(models, weights[name])
            require(
                max(abs(a - b) for a, b in zip(model, direct, strict=True)) < 1e-12,
                "average reconstruction",
            )
        observed = anchor[j] + (center[j] if center else b"") + (gap[j] if gap else b"")
        require(prediction(model, xs) == observed, "checkpoint witness")
    return models


@dataclass
class Fit:
    table: list
    anchor: tuple
    probes: tuple
    gap: tuple


def read_job(job, raw, samples):
    require(raw.read(w.HEAD.size) == job.header(), "wrong seed packet")
    orders = m.orders(job.seeds[2])
    require(
        raw.read(90) == bytes(itertools.chain.from_iterable(orders)),
        "wrong action orders",
    )
    laws, *tests = job.labels()
    check = job.index == 0
    probes = [
        cells(raw, test, job.seeds[7], [True] * 18, 140, next(samples), check)
        for test in tests
    ]
    if job.family in w.OLD:
        require(probes[1] == probes[2] and probes[3] == probes[4], "old laws")
    fits = {}
    for main in (True, False):
        for visible in MASKS:
            mask = supported(orders, visible)
            snapshots = {}
            for t in CUTS:
                require(e.records.numbers(raw, STEP) == (t,), "read endpoint")
                observations = cells(
                    raw,
                    laws,
                    job.seeds[3 if main else 5],
                    mask,
                    t // visible,
                    next(samples),
                    check,
                )
                anchor = tuple(m.d.listed(raw, 30, 3) for _ in range(8))
                extra = tuple(m.d.listed(raw, 18, 3) for _ in range(8)) if main else ()
                gap = (
                    tuple(m.d.listed(raw, 96, 3) for _ in range(8))
                    if main and job.gap
                    else ()
                )
                if check:
                    models = witness(raw, job, anchor, extra, gap)
                    for j, model in enumerate(models):
                        require(
                            snapshots.setdefault(t - 224 + 28 * j, model) == model,
                            "copy overlap",
                        )
                fits[main, visible, t] = Fit(observations, anchor, extra, gap)
    return probes, fits


def read(folder, name, root, n=None):
    jobs = list(w.jobs(name, root, n))
    samples = counts(jobs)
    with gzip.open(folder / f"{name}.bin.gz") as raw:
        for job in jobs:
            yield job, *read_job(job, raw, samples)
        require(not raw.read(1) and next(samples, None) is None, "record tail")
