"""Decode the source-only experiment and replay every calibration transition."""

import gzip
import hashlib
import itertools
import math
import statistics as st
import struct
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(1, str(BASE / "shrink"))
import data
from data import BUDGETS, audit, digest, manifest, oracle, records, require

SOURCES = ("dispatch", "reserve")
PANELS = {"development": 128, "validation": 128, "a": 1024, "b": 1024}
BLIND = ("a", "b")
FILES = tuple(f"{p}.bin.gz" for p in PANELS) + ("selected.tsv", "environment.json")
TIMINGS = ("training", "sampling", "ranking", "extension", "prediction_and_record")
CODE = (
    "average.rs",
    "learn.rs",
    "loss.rs",
    "task.rs",
    "audit.py",
    "oracle.py",
    "records.py",
    "seeds.tsv",
    "commitment.sha256",
    "shrink/seeds.tsv",
    "shrink/commitment.sha256",
    "shrink/data.py",
    "shrink/stats.py",
    "transfer/protocol.md",
    "transfer/commitment.sha256",
    "transfer/worker.rs",
    "transfer/tests.rs",
    "transfer/panel.py",
    "transfer/values.py",
    "transfer/collect.py",
    "transfer/review.py",
    "transfer/test_review.py",
)
PACK = struct.Struct("<16Q")
CANDIDATES = ("uniform", "fixed", "single")
GRID = records.FIXED + records.SINGLES
DRAWS = struct.Struct("<7d")


def fingerprint():
    check = HERE / "source.sha256"
    require(check.read_text() == manifest(BASE, CODE), "changed source or protocol")
    return digest(check)


@dataclass(frozen=True)
class Job:
    source: str
    index: int
    panel: str
    seeds: tuple

    @property
    def rows(self):
        return 54 if self.panel in BLIND else 30

    @property
    def witness(self):
        return self.index == 0

    def parameters(self, selected):
        return tuple(i for t in BUDGETS for i in selected.get((self.source, t), (0, 0)))

    def args(self, selected):
        phase = {"development": "dev", "validation": "validation"}.get(
            self.panel, "blind"
        )
        return [
            self.source,
            phase,
            "audit" if self.witness else "run",
            *map(str, self.parameters(selected)),
        ]

    def header(self, selected):
        return (
            b"XFR\x01"
            + bytes(
                [
                    SOURCES.index(self.source),
                    self.rows,
                    self.witness,
                    self.panel == "development",
                    *self.parameters(selected),
                ]
            )
            + PACK.pack(*self.seeds)
        )


def jobs(panel, root):
    roles = [
        "replay",
        "initial",
        *(f"calibration/{t}/{i}" for t in BUDGETS for i in range(7)),
    ]
    for task, index in itertools.product(SOURCES, range(PANELS[panel])):
        prefix = f"transfer/{root}/{panel}/{task}/{index}/"
        seeds = tuple(
            int.from_bytes(
                hashlib.sha256((prefix + role).encode("ascii")).digest()[:8], "little"
            )
            for role in roles
        )
        yield Job(task, index, panel, seeds)


def roots(path):
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "seed commitment",
    )
    pairs = [line.split("\t") for line in path.read_text().splitlines()]
    require(
        [p for p, _ in pairs] == list(PANELS)
        and len({v for _, v in pairs}) == 4
        and all(len(bytes.fromhex(v)) == 16 for _, v in pairs),
        "invalid panels",
    )
    prior = set()
    for study in (records, data):
        previous = study.roots(study.HERE / "seeds.tsv")
        for p, root in previous.items():
            for job in study.jobs(p, root):
                prior.update((job.initial, job.replay))
    streams = [s for p, root in pairs for job in jobs(p, root) for s in job.seeds]
    require(
        len(streams) == len(set(streams)) and prior.isdisjoint(streams), "reused stream"
    )
    return dict(pairs)


def choose(values):
    best = max(values)
    return next(i for i, v in enumerate(values) if best - v <= oracle.EPS)


@cache
def laws(source):
    rows = []
    for r, a in itertools.product(range(30), range(3)):
        stage = r // 2 % 3
        p, mean = oracle.law(source, r, a)
        bonus = 1 + 0.15 * stage if source == "dispatch" else 0.25 + 0.25 * stage
        rows.append((p, mean - p * bonus, bonus, r // 2 * 2 + 2 if stage < 2 else None))
    return rows


def calibration(source, seeds):
    batches = []
    for seed in seeds:
        table = []
        for i, (p, base, bonus, start) in enumerate(laws(source)):
            y = data.draw(seed, i) < p
            table.append((base + y * bonus, None if start is None else start + y))
        batches.append(table)
    return batches


def replay(batches, policy):
    result = []
    for batch in batches:
        # Follow each path explicitly. The Rust worker instead computes one value per state.
        total = 0.0
        for r in range(30):
            discount = 1.0
            while r is not None:
                reward, r = batch[r * 3 + policy[r]]
                total += discount * reward
                discount *= oracle.GAMMA
        result.append(total / 30)
    return result


def witness(job, models, names, forecasts):
    direct = [audit.project(m, job.rows) for m in models]
    weights, *_ = audit.coefficients(direct)
    for name, q in zip(names, forecasts, strict=True):
        if name in records.SINGLES:
            expected = direct[records.SINGLES.index(name)]
        else:
            expected = audit.project(audit.mix(models, weights[name]), job.rows)
        require(
            all(
                math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-8)
                for a, b in zip(q, expected, strict=True)
            ),
            "prediction mismatch",
        )
        require(policy(q) == policy(expected), "decision mismatch")


def policy(q):
    return bytes(oracle.best(*q[i : i + 3])[0] for i in range(0, len(q), 3))


@dataclass(frozen=True)
class Fit:
    job: Job
    budget: int
    actions: tuple
    samples: tuple
    selected: int
    extra: bytes | None


def read_one(file, job, j, selected):
    budget = BUDGETS[j]
    if job.panel == "development":
        names = GRID
    else:
        c, f = selected[job.source, budget]
        names = ("uniform", records.FIXED[1 + f], records.SINGLES[c])
    batches = calibration(job.source, job.seeds[2 + 7 * j : 9 + 7 * j])
    layout = struct.Struct(f"<{job.rows * 3}f")
    forecasts = []
    actions = []
    samples = []
    replay_means = []
    for _ in names:
        scores = records.numbers(file, layout)
        forecasts.append(scores)
        actions.append(policy(scores))
        recorded = records.numbers(file, DRAWS)
        expected = replay(batches, actions[-1])
        require(
            all(abs(a - b) < 1e-12 for a, b in zip(expected, recorded, strict=True)),
            "source sample mismatch",
        )
        samples.append(recorded)
        replay_means.append(st.fmean(expected))
    index = choose(replay_means)
    require(index == choose([st.fmean(v) for v in samples]), "replayed source choice")
    require(file.read(1) == bytes([index]), "source selection mismatch")
    if job.witness:
        models = [records.numbers(file, data.MODEL) for _ in range(9)]
        witness(job, models, names, forecasts)
    extra = None
    if job.panel != "development":
        scores = records.numbers(file, layout)
        extra = policy(scores)
        if job.witness:
            models = [records.numbers(file, data.MODEL) for _ in range(9)]
            witness(job, models, ("uniform",), (scores,))
    return Fit(job, budget, tuple(actions), tuple(samples), index, extra)


def read(folder, panel, root, selected):
    with gzip.open(folder / f"{panel}.bin.gz", "rb") as file:
        for job in jobs(panel, root):
            header = job.header(selected)
            require(file.read(len(header)) == header, "job mismatch")
            for j in range(len(BUDGETS)):
                yield read_one(file, job, j, selected)
        require(not file.read(1), "unexpected trailing data")
