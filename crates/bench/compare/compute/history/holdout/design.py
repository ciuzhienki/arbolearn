"""Pair training and validation streams and check every ranking against the frozen regional study."""

import gzip
import hashlib
import itertools
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(1, str(BASE / "regions"))
import experiment as e
from experiment import FIXED, PANELS, TASKS, digest, manifest, require

SOURCES = (
    *e.SOURCES,
    "regions/seeds.tsv",
    "regions/source.sha256",
    "regions/contrasts.tsv",
    *(
        f"holdout/{f}"
        for f in (
            "protocol.md",
            "worker.rs",
            "recount.rs",
            "design.py",
            "run.py",
            "confirm.py",
            "test_holdout.py",
            "commitment.sha256",
        )
    ),
)
BUDGETS = e.records.BUDGETS
HEAD = struct.Struct("<4s11Q")
RANK = struct.Struct("<B7d")
METHODS = ("holdout", "matched", "reuse", "full_reuse")
TIMERS = (
    "x",
    "v",
    "train",
    "build_x",
    "build_v",
    "build_subset",
    "copy",
    "extension",
    "merge",
    "holdout",
    "matched",
    "reuse",
    "full_reuse",
    "plan",
    "regress",
    "local",
    "quadratic",
    *(
        f"{end}_{k}"
        for end in ("reduced", "full")
        for k in (*e.TIMERS[9:16], "probe", *e.TIMERS[16:])
    ),
    *(f"chosen_{k}" for k in METHODS),
)


def source():
    path = HERE / "source.sha256"
    require(manifest(BASE, SOURCES) == path.read_text(), "source drift")
    return digest(path)


@dataclass(frozen=True)
class Job:
    fit: e.Job
    seeds: tuple

    def args(self, controls):
        fixed = (a for t in BUDGETS for a in controls.get((self.fit.task, t), (0, 0)))
        return (
            *self.seeds,
            TASKS.index(self.fit.task),
            int(self.fit.blind),
            int(self.fit.index == 0),
            *fixed,
        )

    def header(self, controls):
        return HEAD.pack(b"HLD\x01", *self.args(controls))


def jobs(name, root):
    for task, i in itertools.product(TASKS, range(PANELS[name])):
        prefix = f"holdout/{root}/{name}/{task}/{i}/"
        seeds = tuple(
            int.from_bytes(hashlib.sha256((prefix + r).encode()).digest()[:8], "little")
            for r in ("training", "reserved", "initial", "layout")
        )
        x, _, init, layout = seeds
        yield Job(e.Job(task, i, name in e.study.PANELS, (x, init, layout)), seeds)


def roots(path):
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "wrong seeds",
    )
    pairs = [line.split("\t") for line in path.read_text().splitlines()]
    require(
        [p for p, _ in pairs] == list(PANELS)
        and len({r for _, r in pairs}) == 4
        and all(len(bytes.fromhex(r)) == 16 for _, r in pairs),
        "invalid seed roots",
    )
    seen = set()
    for old in (e.records, e.data, e.panel, e.study, e):
        for p, r in old.roots(old.HERE / "seeds.tsv").items():
            require(all(s != r for _, s in pairs), "repeated seed root")
            for j in old.jobs(p, r):
                seen.update(j.seeds if old in (e.panel, e) else (j.replay, j.initial))
    for p, r in pairs:
        for job in jobs(p, r):
            require(
                seen.isdisjoint(job.seeds) and len(set(job.seeds)) == 4,
                "seed collision",
            )
            seen.update(job.seeds)
    return dict(pairs)


def counts(batch):
    bulk = None
    if shutil.which("rustc"):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp).resolve() / "recount"
            subprocess.run(
                ["rustc", "--edition=2024", "-O", "recount.rs", "-o", exe],
                cwd=HERE,
                check=True,
            )
            data = b"".join(
                struct.pack(
                    "<2Q90d",
                    *j.seeds[:2],
                    *(p for p, _, _ in e.laws(j.fit.task, j.fit.support)),
                )
                for j in batch
            )
            bulk = struct.iter_unpack(
                "<90H", subprocess.check_output([exe], input=data)
            )
    for job in batch:
        for t in BUDGETS:
            x, v = job.seeds[:2]
            for seed, n, start, stride in (
                (x, 3 * t // 4, 0, 1),
                (x, 3 * t // 4, 2, 3),
                (v, t // 4, 0, 1),
            ):
                if bulk is None or job.fit.index == 0:
                    direct = tuple(
                        sum(
                            e.data.draw(seed, 90 * i + k) < p
                            for i in range(start, n, stride)
                        )
                        for k, (p, _, _) in enumerate(
                            e.laws(job.fit.task, job.fit.support)
                        )
                    )
                    require(bulk is None or next(bulk) == direct, "draw count mismatch")
                    yield direct
                else:
                    yield next(bulk)
    require(bulk is None or next(bulk, None) is None, "extra draw counts")


def listed(raw, n, limit):
    row = raw.read(n)
    require(len(row) == n and max(row) < limit, "invalid action or tie count")
    return row


def actions(raw, job):
    policies = tuple(listed(raw, 30, 3) for _ in FIXED)
    ties = listed(raw, 7, 31)
    test = tuple(listed(raw, 96, 3) for _ in FIXED) if job.blind else ()
    test_ties = listed(raw, 7, 97) if job.blind else bytes(7)
    if job.index == 0:
        predictions = [e.records.numbers(raw, e.NEURAL) for _ in test]
        for q, p, n in zip(predictions, test, test_ties if test else (), strict=True):
            require(e.panel.policy(q) == p and e.tie_count(q) == n, "test decisions")
        e.witness(raw, job, policies, ties, predictions)
    return policies, test, (ties, test_ties)


def read_samples(raw, laws, n, hits):
    data = [e.records.numbers(raw, e.study.CELL) for _ in range(90)]
    for i, ((reward, k), (_, base, diff), h) in enumerate(
        zip(data, laws, hits, strict=True)
    ):
        require(
            k == (h if i % 18 < 12 else 0)
            and abs(reward / n - base - diff * h / n) < 1e-12,
            "wrong training or reserved observations",
        )
    return data


def interpolate(raw, q, xs):
    output = []
    for weights in e.regressors(xs):
        expected = tuple(
            sum(a * q[18 * k + j] for k, a in enumerate(row))
            for row in weights
            for j in range(18)
        )
        policy = listed(raw, 96, 3)
        require(e.panel.policy(expected) == policy, "table action mismatch")
        output.append(policy)
    return output


@dataclass
class Record:
    job: e.Job
    t: int
    choices: list
    estimates: list
    truth: list
    test: tuple
    ties: tuple
    tables: list


def decode(raw, job, t, fixed, samples):
    policies, test, ties = zip(actions(raw, job), actions(raw, job), strict=True)
    laws = e.laws(job.task, job.support)
    n, v = 3 * t // 4, t // 4
    x, subset, hold = (read_samples(raw, laws, k, next(samples)) for k in (n, v, v))
    pool = [(r + s, a + b) for (r, a), (s, b) in zip(x, hold, strict=True)]
    exact = [(r + p * b, p if i % 18 < 12 else 0.0) for i, (p, r, b) in enumerate(laws)]
    truth = [[e.screen.solve(exact, p)[0] for p in group] for group in policies]
    choices = []
    estimates = []
    for i, (sums, size) in enumerate(((hold, v), (subset, v), (x, n), (pool, t))):
        table = [(r / size, h / size) for r, h in sums]
        index, *claimed = e.records.numbers(raw, RANK)
        values = [e.screen.solve(table, p)[0] for p in policies[i == 3]]
        require(
            max(abs(u - w) for u, w in zip(claimed, values, strict=True)) < 1e-12,
            "wrong rank estimate",
        )
        require(index == e.screen.choose(values, fixed[i == 3]), "wrong winner")
        choices.append(index)
        estimates.append(values)
    tables = (
        interpolate(raw, e.screen.solve(table)[1], job.support) if job.blind else []
    )
    return Record(job, t, choices, estimates, truth, test, ties, tables)


def read(folder, name, root, controls):
    batch = list(jobs(name, root))
    samples = counts(batch)
    with gzip.open(folder / f"{name}.bin.gz", "rb") as raw:
        for j in batch:
            require(raw.read(HEAD.size) == j.header(controls), "job mismatch")
            for t in BUDGETS:
                yield decode(
                    raw, j.fit, t, controls.get((j.fit.task, t), (0, 0)), samples
                )
        require(not raw.read(1) and next(samples, None) is None, "extra data")


def develop(folder, root):
    groups = defaultdict(list)
    for row in read(folder, "development", root, {}):
        groups[row.job.task, row.t].append(row.truth)
    output = [("task", "budget", "fit", *FIXED)]
    controls = {}
    for key, batch in groups.items():
        chosen = []
        for label, rows in zip(
            ("reduced", "full"), zip(*batch, strict=True), strict=True
        ):
            means = tuple(statistics.fmean(col) for col in zip(*rows, strict=True))
            output.append((*key, label, *means))
            chosen.append(e.panel.choose(means))
        controls[key] = tuple(chosen)
    return controls, e.data.text(output)


def lock(controls):
    return e.data.text(
        [
            ("task", "budget", "reduced", "full"),
            *((*k, FIXED[n], FIXED[t]) for k, (n, t) in controls.items()),
        ]
    )
