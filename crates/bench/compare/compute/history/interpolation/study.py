"""Frozen inputs, observed transitions, and calibrated candidate policies."""

import csv
import gzip
import hashlib
import itertools
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import screen
from screen import BASE, FIXED, HERE, data, digest, manifest, oracle, records, require

sys.path.insert(1, str(BASE / "transfer"))
import panel

PANELS = ("a", "b")
FILES = ("a.bin.gz", "b.bin.gz", "environment.json")
FILES_USED = (
    *screen.INPUTS,
    "interpolation/screen.sha256",
    "interpolation/screen.tsv",
    "shrink/seeds.tsv",
    "shrink/commitment.sha256",
    "shrink/stats.py",
    "transfer/panel.py",
    "transfer/seeds.tsv",
    "transfer/commitment.sha256",
    *(
        f"interpolation/{n}"
        for n in (
            "commitment.sha256",
            "worker.rs",
            "replay.rs",
            "study.py",
            "train.py",
            "verify.py",
            "test_verify.py",
        )
    ),
)
PACK = struct.Struct("<4sQQBBBB")
CELL = struct.Struct("<dH")
Q = struct.Struct("<90d")
INSIDE = struct.Struct("<72f")
TIMERS = (
    "sample",
    "train",
    "build",
    "choice",
    "plan",
    "table",
    "select",
    *(f"average_{x}" for x in FIXED),
    *(f"infer_{x}" for x in FIXED),
)


def fingerprint():
    check = HERE / "source.sha256"
    require(check.read_text() == manifest(BASE, FILES_USED), "changed study source")
    return digest(check)


def controls():
    with (HERE / "screen.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    require(
        screen.passes([(int(r["both"]), int(r["exchange"])) for r in rows]),
        "failed screen",
    )
    return {(r["task"], int(r["budget"])): FIXED.index(r["fixed"]) for r in rows}


def jobs(name, root):
    for task, index in itertools.product(panel.SOURCES, range(1024)):
        prefix = f"interpolation/{root}/{name}/{task}/{index}/"
        seeds = [
            int.from_bytes(hashlib.sha256((prefix + r).encode()).digest()[:8], "little")
            for r in ("replay", "initial")
        ]
        yield records.Job(task, index, *seeds, 54)


def roots(path):
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "wrong seeds",
    )
    pairs = [r.split("\t") for r in path.read_text().splitlines()]
    require(
        tuple(p for p, _ in pairs) == PANELS
        and len({v for _, v in pairs}) == 2
        and all(len(bytes.fromhex(v)) == 16 for _, v in pairs),
        "panel roots",
    )
    seen = set()
    for study in (records, data, panel):
        for p, v in study.roots(study.HERE / "seeds.tsv").items():
            for j in study.jobs(p, v):
                seen.update(j.seeds if study == panel else (j.replay, j.initial))
    for p, v in pairs:
        for j in jobs(p, v):
            for seed in (j.replay, j.initial):
                require(seed not in seen, "duplicate stream")
                seen.add(seed)
    return dict(pairs)


def indices(job, choices):
    return tuple(choices[job.task, t] for t in records.BUDGETS)


def header(job, choices):
    return PACK.pack(
        b"INT\x02",
        job.replay,
        job.initial,
        panel.SOURCES.index(job.task),
        *indices(job, choices),
        job.pair == 0,
    )


def replay(streams):
    """Rebuild the empirical table on every fit. Count draws in bulk when Rust is available."""
    if not shutil.which("rustc"):
        for job in streams:
            for t in records.BUDGETS:
                yield screen.simulate(job.task, job.replay, t)
        return
    probs = {k: Q.pack(*(x[0] for x in panel.laws(k))) for k in panel.SOURCES}
    block = b"".join(j.replay.to_bytes(8, "little") + probs[j.task] for j in streams)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp).resolve() / "replay"
        subprocess.run(
            ["rustc", "--edition=2024", "-O", "replay.rs", "-o", exe],
            cwd=HERE,
            check=True,
        )
        raw = subprocess.check_output([exe], input=block)
    records_by_fit = struct.iter_unpack("<90H", raw)
    for job in streams:
        laws = panel.laws(job.task)
        for t in records.BUDGETS:
            table = [
                (base + bonus * h / t, h / t if following is not None else 0.0)
                for h, (_, base, bonus, following) in zip(
                    next(records_by_fit), laws, strict=True
                )
            ]
            if job.pair == 0:
                check_samples(table, screen.simulate(job.task, job.replay, t))
            yield table
    require(next(records_by_fit, None) is None, "extra replay counts")


def check_samples(expected, table):
    require(
        all(
            abs(x - y) < 1e-12 and a == b
            for (x, a), (y, b) in zip(expected, table, strict=True)
        ),
        "wrong training samples",
    )


def decode(raw, job, t, anchor, expected):
    cells = [records.numbers(raw, CELL) for _ in range(90)]
    require(
        all(0 <= k <= t and (i % 18 < 12 or k == 0) for i, (_, k) in enumerate(cells)),
        "successor counts",
    )
    table = [(r / t, k / t) for r, k in cells]
    check_samples(expected, table)
    choice = raw.read(1)
    _, q = screen.solve(table)
    recorded = records.numbers(raw, Q)
    require(
        max(abs(a - b) for a, b in zip(q, recorded, strict=True)) < 1e-12,
        "empirical values",
    )
    midpoints = screen.interpolate(recorded)
    require(raw.read(24) == panel.policy(midpoints), "midpoint decisions")
    actions = []
    estimates = []
    scores = []
    for _ in FIXED:
        policy = raw.read(30)
        require(len(policy) == 30 and max(policy) < 3, "invalid policy")
        actions.append(policy)
        value, _ = screen.solve(table, policy)
        estimates.append(value)
        require(
            abs(value - records.numbers(raw, struct.Struct("<d"))[0]) < 1e-12,
            "estimated return",
        )
        scores.append(records.numbers(raw, INSIDE))
    selected = screen.choose(estimates, anchor)
    require(choice == bytes([selected]), "selection mismatch")
    if job.pair == 0:
        models = [records.numbers(raw, data.MODEL) for _ in range(9)]
        weights, *_ = data.audit.coefficients(
            [data.audit.project(w, 30) for w in models]
        )
        for key, a, y in zip(FIXED, actions, scores, strict=True):
            z = data.audit.project(data.audit.mix(models, weights[key]), 54)
            require(
                panel.policy(z) == a + panel.policy(y)
                and all(
                    math.isclose(v, w, rel_tol=1e-6, abs_tol=1e-8)
                    for v, w in zip(y, z[90:], strict=True)
                ),
                "direct average",
            )
    rows = oracle.table(job.task, "inside")
    reports = [oracle.score((0.0,) * 90 + v, rows) for v in (*scores, midpoints)]
    return selected, reports


def observations(folder, seeds, choices):
    tables = replay([j for p in PANELS for j in jobs(p, seeds[p])])
    for p in PANELS:
        with gzip.open(folder / f"{p}.bin.gz", "rb") as raw:
            for job in jobs(p, seeds[p]):
                require(raw.read(PACK.size) == header(job, choices), "job header")
                for t in records.BUDGETS:
                    key = (job.task, t)
                    yield key, decode(raw, job, t, choices[key], next(tables))
            require(raw.read(1) == b"", "unexpected data")
    require(next(tables, None) is None, "extra training tables")
