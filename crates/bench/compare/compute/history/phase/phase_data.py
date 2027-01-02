"""Define the paired fits and independently reconstruct their policies and scores."""

import gzip
import hashlib
import itertools
import statistics
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "holdout"))
import confirm
import design as d
import stats
from design import BUDGETS, FIXED, TASKS, digest, e, manifest, require
from screen import collect

__all__ = ["collect", "confirm", "stats"]

PANELS = {"development": 128, "validation": 64, "a": 1024, "b": 1024}
BLIND = ("a", "b")
SLOTS = ("NR", "NM", "NA", "TR", "TM", "TA")
TIMERS = (
    "x",
    "v",
    "train",
    "build_x",
    "build_v",
    "buffer",
    "build_sub",
    "rank_v",
    "rank_x",
    "copy",
    "extension",
    "merge",
    "rank_both",
    "plan",
    "regress",
    "local",
    "quadratic",
    "rank_sub",
    "rank_late",
    *(
        f"{g}_{name}"
        for g in SLOTS
        for name in (*e.TIMERS[9:16], "probe", *e.TIMERS[16:])
    ),
    "avg_S",
    "infer_S",
    "avg_TR",
    "infer_TR",
    "avg_early",
    "infer_early",
    "avg_matched",
    "infer_matched",
    "infer_H",
    "infer_reuse",
    "infer_late",
)
TIMING = struct.Struct(f"<{2 * len(TIMERS)}Q")
GRID = struct.Struct("<9H")
FILES = (
    *(f"{p}.{suffix}.gz" for p in PANELS for suffix in ("bin", "time")),
    "selected.tsv",
    "environment.json",
)
SOURCES = (
    "learn.rs",
    "loss.rs",
    "average.rs",
    "task.rs",
    "collect.py",
    "records.py",
    "oracle.py",
    "audit.py",
    "review.py",
    "shrink/data.py",
    "shrink/stats.py",
    "transfer/panel.py",
    "interpolation/screen.py",
    "interpolation/study.py",
    "interpolation/verify.py",
    "regions/task.rs",
    "regions/experiment.py",
    "regions/results.py",
    "holdout/worker.rs",
    "holdout/recount.rs",
    "holdout/design.py",
    "holdout/confirm.py",
    *(
        folder + name
        for folder in (
            "",
            "shrink/",
            "transfer/",
            "interpolation/",
            "regions/",
            "holdout/",
        )
        for name in ("seeds.tsv", "commitment.sha256")
    ),
    *(
        f"phase/{file}"
        for file in (
            "protocol.md",
            "seeds.tsv",
            "commitment.sha256",
            "build.py",
            "worker.rs",
            "phase_data.py",
            "collect_phase.py",
            "effects.py",
            "ledger.py",
            "check.py",
            "test_phase.py",
        )
    ),
)


def fingerprint():
    path = HERE / "source.sha256"
    require(path.read_text() == manifest(BASE, SOURCES), "source drift")
    return digest(path)


def jobs(name, root):
    for task, i in itertools.product(TASKS, range(PANELS[name])):
        prefix = f"phase/{root}/{name}/{task}/{i}/"
        seeds = tuple(
            int.from_bytes(
                hashlib.sha256((prefix + role).encode()).digest()[:8], "little"
            )
            for role in ("training", "reserved", "initial", "layout")
        )
        x, _, init, layout = seeds
        yield d.Job(e.Job(task, i, name in BLIND, (x, init, layout)), seeds)


def header(job, controls):
    return d.HEAD.pack(b"PHS\x01", *job.args(controls))


def roots():
    path = HERE / "seeds.tsv"
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "seed commitment",
    )
    pairs = [line.split("\t") for line in path.read_text().splitlines()]
    require(
        [n for n, _ in pairs] == list(PANELS)
        and len({r for _, r in pairs}) == 4
        and all(len(bytes.fromhex(r)) == 16 and len(r) == 32 for _, r in pairs),
        "invalid roots",
    )
    seen = set()
    for old in (e.records, e.data, e.panel, e.study, e, d):
        for name, root in old.roots(old.HERE / "seeds.tsv").items():
            require(all(root != r for _, r in pairs), "reused root")
            for job in old.jobs(name, root):
                seen.update(
                    job.seeds if old in (e.panel, e, d) else (job.replay, job.initial)
                )
    for name, root in pairs:
        for job in jobs(name, root):
            require(
                len(set(job.seeds)) == 4 and seen.isdisjoint(job.seeds),
                "reused fit stream",
            )
            seen.update(job.seeds)
    return dict(pairs)


def schedules(t):
    """Specify the two nonuniform paths directly in units of seven updates."""
    require(t in BUDGETS, "budget")
    scale = t // 336
    mixed = (
        (0, 3, 10, 13, 16, 19, 22, 29, 32)
        if scale == 1
        else (0, 6, 16, 26, 32, 38, 48, 58, 64)
    )
    by_grid = {}
    for key in SLOTS:
        end = t if key[0] == "T" else 3 * t // 4
        deltas = {
            "A": range(0, 33 * scale, 4 * scale),
            "R": range(0, 25 * scale, 3 * scale),
            "M": mixed,
        }[key[1]]
        by_grid[key] = tuple(end - 7 * (deltas[-1] - u) for u in deltas)
    return by_grid


def inspect_rank(raw, policies, sums, count, fixed):
    sample = [(r / count, n / count) for r, n in sums]
    estimates = tuple(e.screen.solve(sample, p)[0] for p in policies)
    chosen, *reported = e.records.numbers(raw, d.RANK)
    require(
        max(abs(u - v) for u, v in zip(reported, estimates, strict=True)) < 1e-12,
        "rank estimates",
    )
    require(chosen == e.screen.choose(estimates, fixed), "selection")
    return chosen, estimates


@dataclass(frozen=True)
class Record:
    task: str
    index: int
    t: int
    truth: dict
    estimates: tuple
    choices: tuple
    policies: dict
    tables: tuple


def decode(raw, job, t, fixed, samples):
    observed = {}
    policies = {}
    for name, expected in schedules(t).items():
        require(e.records.numbers(raw, GRID) == expected, "checkpoint schedule")
        observed[name], policies[name], _ = d.actions(raw, job)
    laws = e.laws(job.task, job.support)
    exact = [(r + p * b, p if i % 18 < 12 else 0.0) for i, (p, r, b) in enumerate(laws)]
    truth = {
        key: tuple(e.screen.solve(exact, p)[0] for p in observed[key]) for key in SLOTS
    }
    n = 3 * t // 4
    x = d.read_samples(raw, laws, n, next(samples))
    sub = d.read_samples(raw, laws, t - n, next(samples))
    v = d.read_samples(raw, laws, t - n, next(samples))
    pool = [(a + b, j + k) for (a, j), (b, k) in zip(x, v, strict=True)]
    choices, estimates = zip(
        inspect_rank(raw, observed["NR"], v, t - n, fixed[0]),
        inspect_rank(raw, observed["NR"], x, n, fixed[0]),
        inspect_rank(raw, observed["TA"], pool, t, fixed[1]),
        inspect_rank(raw, observed["NR"], sub, t - n, fixed[0]),
        inspect_rank(raw, observed["TA"], v, t - n, fixed[1]),
        strict=True,
    )
    tables = ()
    if job.blind:
        q = e.screen.solve([(r / t, h / t) for r, h in pool])[1]
        tables = tuple(d.interpolate(raw, q, job.support))
    return Record(job.task, job.index, t, truth, estimates, choices, policies, tables)


def read(folder, panel, root, controls):
    batch = list(jobs(panel, root))
    samples = d.counts(batch)
    with gzip.open(folder / f"{panel}.bin.gz", "rb") as raw:
        for job in batch:
            require(raw.read(d.HEAD.size) == header(job, controls), "fit header")
            for t in BUDGETS:
                yield decode(
                    raw, job.fit, t, controls.get((job.fit.task, t), (0, 0)), samples
                )
        require(not raw.read(1) and next(samples, None) is None, "extra fits")


def tune(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.task, row.t].append(row)
    controls = {}
    table = [("task", "budget", "grid", *FIXED)]
    for key, batch in groups.items():
        choices = []
        for g in SLOTS:
            means = tuple(
                statistics.fmean(col)
                for col in zip(*(r.truth[g] for r in batch), strict=True)
            )
            choices.append(e.panel.choose(means))
            table.append((*key, g, *means))
        controls[key] = tuple(choices)
    return controls, e.data.text(table)


def lock(controls):
    return e.data.text(
        [
            ("task", "budget", *SLOTS),
            *((*k, *(FIXED[i] for i in choices)) for k, choices in controls.items()),
        ]
    )


def anchors(controls):
    return {k: (v[0], v[-1]) for k, v in controls.items()}
