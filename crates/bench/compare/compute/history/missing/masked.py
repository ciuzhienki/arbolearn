"""Bind every fitted job to its physical mask and reproduce the observations."""

import gzip
import hashlib
import io
import itertools
import math
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(1, str(BASE / "holdout"))
import confirm as prior
import design as d
from design import BUDGETS, FIXED, PANELS, TASKS, digest, e, manifest, require

evaluate_gap = prior.evaluate
BLIND = e.study.PANELS
FILES = e.FILES
TABLES = ("local", "quadratic", "pooled")
RULES = (*FIXED, "final", *TABLES)
ROLES = ("replay", "initial", "layout", "mask", "anchor", "gap", "labels")
PRESENTATIONS = ("ordered", "shuffled")
VISIBLE = (3, 2, 1)
SEED = struct.Struct("<4s12Q")
CELL = struct.Struct("<dHH")
TIMERS = (
    "sample",
    "accumulate",
    "train",
    "complete",
    "pool",
    "share",
    "plan",
    "quadratic",
    "pooled",
    "probe",
    "final_anchor",
    "table_anchor",
    "select",
    "shared",
    *(f"average_{r}" for r in FIXED),
    *(f"infer_{r}" for r in RULES),
    "chosen_select",
    "chosen_shared",
)
SOURCES = (
    "learn.rs",
    "average.rs",
    "task.rs",
    "loss.rs",
    "collect.py",
    "records.py",
    "review.py",
    "audit.py",
    "oracle.py",
    "shrink/data.py",
    "shrink/stats.py",
    "transfer/panel.py",
    "interpolation/screen.py",
    "interpolation/study.py",
    "interpolation/verify.py",
    "interpolation/replay.rs",
    "regions/task.rs",
    "regions/experiment.py",
    "regions/results.py",
    "regions/protocol.md",
    "holdout/protocol.md",
    "holdout/design.py",
    "holdout/confirm.py",
    *(
        part + name
        for part in (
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
        f"missing/{name}"
        for name in (
            "protocol.md",
            "commitment.sha256",
            "sampling.rs",
            "planning.rs",
            "worker.rs",
            "count.rs",
            "masked.py",
            "run.py",
            "check.py",
            "test_missing.py",
        )
    ),
)


def source():
    path = HERE / "source.sha256"
    require(manifest(BASE, SOURCES) == path.read_text(), "changed input or protocol")
    return digest(path)


def bases(panel, root):
    for task, i in itertools.product(TASKS, range(PANELS[panel])):
        prefix = f"missing/{root}/{panel}/{task}/{i}/"
        seeds = tuple(
            int.from_bytes(hashlib.sha256((prefix + k).encode()).digest()[:8], "little")
            for k in ROLES
        )
        yield e.Job(task, i, panel in BLIND, seeds[:3]), seeds


def roots(path):
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "wrong seed commitment",
    )
    pairs = [line.split("\t") for line in path.read_text().splitlines()]
    require(
        [p for p, _ in pairs] == list(PANELS)
        and len({r for _, r in pairs}) == 4
        and all(len(bytes.fromhex(r)) == 16 for _, r in pairs),
        "bad seed roots",
    )
    used = set()
    for old in (e.records, e.data, e.panel, e.study, e, d):
        for p, r in old.roots(old.HERE / "seeds.tsv").items():
            require(all(a != r for _, a in pairs), "historical seed root")
            for j in old.jobs(p, r):
                used.update(j.seeds if hasattr(j, "seeds") else (j.replay, j.initial))
    for p, r in pairs:
        for _, s in bases(p, r):
            require(len(set(s)) == len(ROLES) and used.isdisjoint(s), "repeated stream")
            used.update(s)
    return dict(pairs)


def shuffle(n, seed, start=0):
    values = list(range(n))
    for k in range(n - 1):
        i = n - k - 1
        j = math.floor(e.data.draw(seed, k + start) * (i + 1))
        values[i], values[j] = values[j], values[i]
    return tuple(values)


@lru_cache(maxsize=128)
def orders(seed):
    order = [None] * 30
    for j in range(6):
        actions = shuffle(3, seed, 6 * j + 4)
        anchors = shuffle(5, seed, 6 * j)
        for physical in range(5):
            i = anchors.index(physical) % 3
            order[6 * physical + j] = actions[i:] + actions[:i]
    return tuple(order)


@dataclass(frozen=True)
class Job:
    fit: e.Job
    seeds: tuple
    visible: int
    view: str

    def key(self, t):
        return self.fit.task, self.view, self.visible, t

    def group(self):
        return f"{self.fit.task}_{self.view}_{self.visible}"

    @property
    def anchors(self):
        return shuffle(5, self.seeds[4]) if self.view == "shuffled" else tuple(range(5))

    @property
    def gap(self):
        return (
            shuffle(16, self.seeds[5]) if self.view == "shuffled" else tuple(range(16))
        )

    def args(self, fixed):
        return (
            *self.seeds[:5],
            TASKS.index(self.fit.task),
            self.visible,
            PRESENTATIONS.index(self.view),
            int(self.fit.blind),
            int(self.fit.index == 0),
            *(fixed.get(self.key(t), (0, 0))[0] for t in BUDGETS),
        )

    def header(self, fixed):
        return SEED.pack(b"MSK\x01", *self.args(fixed))

    def supported(self):
        return tuple(
            k in slot[: self.visible]
            for slot in orders(self.seeds[3])
            for k in range(3)
        )


def jobs(name, root):
    for fit, seeds in bases(name, root):
        for m, view in itertools.product(VISIBLE, PRESENTATIONS):
            yield Job(fit, seeds, m, view)


def counts(batch):
    # Coordinate permutations only change which rows carry these observations.
    unique = [j for j in batch if j.view == "ordered"]
    bulk = None
    if shutil.which("rustc"):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp).resolve() / "count"
            subprocess.run(
                ["rustc", "--edition=2024", "-O", "count.rs", "-o", exe],
                cwd=HERE,
                check=True,
            )
            data = b"".join(
                struct.pack(
                    "<2Q90d",
                    j.seeds[0],
                    j.visible,
                    *(
                        p if on else 0.0
                        for (p, _, _), on in zip(
                            e.laws(j.fit.task, j.fit.support),
                            j.supported(),
                            strict=True,
                        )
                    ),
                )
                for j in unique
            )
            bulk = struct.iter_unpack(
                "<90H", subprocess.check_output([exe], input=data)
            )
    for job in unique:
        result = []
        for t in BUDGETS:
            if bulk is None or job.fit.index == 0:
                direct = tuple(
                    sum(
                        e.data.draw(job.seeds[0], i) < p
                        for i in range(k, 90 * (t // job.visible), 90)
                    )
                    if on
                    else 0
                    for k, ((p, _, _), on) in enumerate(
                        zip(
                            e.laws(job.fit.task, job.fit.support),
                            job.supported(),
                            strict=True,
                        )
                    )
                )
                require(bulk is None or next(bulk) == direct, "count mismatch")
                result.append(direct)
            else:
                result.append(next(bulk))
        for _ in PRESENTATIONS:
            yield from result
    require(bulk is None or next(bulk, None) is None, "extra counts")


def reindex(seq, mapping, n):
    return [seq[n * x + i] for x in mapping for i in range(n)]


def read_cells(raw, job, t, hits):
    laws = e.laws(job.fit.task, job.fit.support)
    visible = job.supported()
    observed = []
    for k in reindex(range(90), job.anchors, 18):
        r, z, n = e.records.numbers(raw, CELL)
        _, a, b = laws[k]
        require(
            n == (t // job.visible if visible[k] else 0)
            and z == (hits[k] if k % 18 < 12 else 0)
            and (abs((r - a * n - b * hits[k]) / n) < 1e-12 if n else r == z == 0),
            "wrong observations or hidden label",
        )
        observed.append((r, z, n))
    return observed


def complete(xs, raw):
    sums = [[0.0, 0, 0] for _ in range(18)]
    donors = [[] for _ in range(18)]
    for k, (r, h, n) in enumerate(raw):
        if n:
            row = sums[k % 18]
            row[0] += r
            row[1] += h
            row[2] += n
            donors[k % 18].append((xs[k // 18], r / n, h / n))
    pool = [(r / n, h / n) for r, h, n in sums]
    local, shared = [], []
    for k, (r, h, n) in enumerate(raw):
        if n:
            local.append((r / n, h / n))
            shared.append((r / n, h / n))
            continue
        x = xs[k // 18]
        points = donors[k % 18]
        lo = max((p for p in points if p[0] < x), default=points[0])
        hi = min((p for p in points if p[0] > x), default=points[-1])
        w = 0.0 if lo == hi else (x - lo[0]) / (hi[0] - lo[0])
        local.append(((1 - w) * lo[1] + w * hi[1], (1 - w) * lo[2] + w * hi[2]))
        shared.append(pool[k % 18])
    return local, shared, pool


def coefficients(xs, q):
    def dot(a, b):
        total = 0.0
        for x, y in zip(a, b, strict=True):
            total += x * y
        return total

    mean = dot(xs, [1.0] * 5) / 5
    square = [x * x for x in xs]
    second = dot(square, [1.0] * 5) / 5
    u = [x - mean for x in xs]
    slope = dot(u, square) / dot(u, u)
    w = [x * x - second - slope * (x - mean) for x in xs]
    for j in range(18):
        y = q[j::18]
        a = dot(w, y) / dot(w, w)
        b = dot(u, y) / dot(u, u) - slope * a
        yield dot(y, [1.0] * 5) / 5 - mean * b - second * a, b, a


def table_actions(xs, local, pool, blind, witness):
    q = e.screen.solve(local)[1]
    pooled = e.screen.solve(pool * 5)[1]
    coeff = list(coefficients(xs, q))

    def poly(grid):
        return [c + x * (b + a * x) for x in grid for c, b, a in coeff]

    policies = (e.panel.policy(q), e.panel.policy(poly(xs)), e.panel.policy(pooled))
    if not blind:
        return policies, ()
    left = xs.index(0.25) * 18
    qs = [
        (1 - w) * q[k] + w * q[k + 18]
        for x in e.MIDPOINTS
        for w in (2.0 * (x - 0.25),)
        for k in range(left, left + 18)
    ]
    quad = poly(e.MIDPOINTS)
    if witness:
        for values, weights in zip((qs, quad), e.regressors(xs), strict=True):
            e.check_regression(values, weights, q)
    return policies, (
        e.panel.policy(qs),
        e.panel.policy(quad),
        e.panel.policy(pooled[:18] * 16),
    )


def witness(raw, fit, train, ties, query, test_ties):
    preds = [e.records.numbers(raw, e.NEURAL) for _ in query]
    for q, a, n in zip(preds, query, test_ties, strict=True):
        require(e.panel.policy(q) == a and e.tie_count(q) == n, "neural witness")
    z = raw.read(9 * e.data.MODEL.size)
    e.witness(io.BytesIO(z), fit, train[:7], ties[:7], preds[:7])
    e.witness(
        io.BytesIO(z[-e.data.MODEL.size :] * 9),
        fit,
        train[7:] * 7,
        ties[7:] * 7,
        preds[7:] * 7,
    )


@dataclass
class Record:
    job: Job
    t: int
    train: tuple
    query: tuple
    winners: tuple
    estimates: tuple
    ties: tuple


def decode(raw, job, t, fixed, hits):
    local, shared, pool = complete(job.fit.support, read_cells(raw, job, t, hits))
    seen, gap = table_actions(
        job.fit.support, local, pool, job.fit.blind, job.fit.index == 0
    )
    train = tuple(d.listed(raw, 30, 3) for _ in range(8))
    ties = d.listed(raw, 8, 31)
    require(
        tuple(d.listed(raw, 30, 3) for _ in TABLES) == seen,
        "table decisions at anchors",
    )
    winners, estimates, packed = [], [], []
    for model in (local, shared):
        winner, *claimed = e.records.numbers(raw, d.RANK)
        packed.append(d.RANK.pack(winner, *claimed))
        scores = [e.screen.solve(model, p)[0] for p in train[:7]]
        require(
            max(abs(a - b) for a, b in zip(claimed, scores, strict=True)) < 1e-12
            and e.screen.choose(scores, fixed) == winner,
            "incorrect selection",
        )
        winners.append(winner)
        estimates.append(scores)
    if job.visible == 3:
        require(
            estimates[0] == estimates[1] and packed[0] == packed[1],
            "complete observation disagreement",
        )
    query, test_ties = (), b""
    if job.fit.blind:
        policies = tuple(d.listed(raw, 96, 3) for _ in RULES)
        query = policies[:8]
        test_ties = d.listed(raw, 8, 97)
        require(policies[8:] == gap, "table decisions in gap")
    if job.fit.index == 0:
        witness(raw, job.fit, train, ties, query, test_ties)
    return Record(
        job,
        t,
        train + seen,
        query + gap,
        tuple(winners),
        tuple(estimates),
        (ties, test_ties),
    )


def read(folder, name, root, controls):
    batch = list(jobs(name, root))
    samples = counts(batch)
    with gzip.open(folder / f"{name}.bin.gz", "rb") as raw:
        for j in batch:
            require(raw.read(SEED.size) == j.header(controls), "record mismatch")
            expected = bytes(
                itertools.chain.from_iterable(reindex(orders(j.seeds[3]), j.anchors, 6))
            )
            require(
                raw.read(5) == bytes(j.anchors) and raw.read(90) == expected,
                "layout mismatch",
            )
            for t in BUDGETS:
                yield decode(
                    raw, j, t, controls.get(j.key(t), (0, 0))[0], next(samples)
                )
        require(not raw.read(1) and next(samples, None) is None, "trailing data")


KEY = ("task", "view", "visible", "updates")


def develop(folder, root):
    # Score all families on the same independent panel of observed coordinates.
    jobs = [
        e.Job(f.task, f.index, False, (s[6], s[1], s[2]))
        for f, s in bases("development", root)
    ]
    labels = {}
    counts = e.counts(jobs)
    for fit in jobs:
        next(counts)
        hits = next(counts)
        labels[fit.task, fit.index] = [
            (a + b * h / 672, h / 672 if k % 18 < 12 else 0.0)
            for k, ((_, a, b), h) in enumerate(
                zip(e.laws(fit.task, fit.support), hits, strict=True)
            )
        ]
    require(next(counts, None) is None, "extra tuning outcomes")
    groups = defaultdict(list)
    for row in read(folder, "development", root, {}):
        fit = row.job.fit
        table = reindex(labels[fit.task, fit.index], row.job.anchors, 18)
        groups[row.job.key(row.t)].append(
            [e.screen.solve(table, p)[0] for p in row.train]
        )
    out = [(*KEY, *RULES)]
    fixed = {}
    for k, rows in groups.items():
        means = tuple(statistics.fmean(col) for col in zip(*rows, strict=True))
        out.append((*k, *means))
        fixed[k] = (e.panel.choose(means[:7]), e.panel.choose(means[8:]))
    return fixed, e.data.text(out)


def lock(fixed):
    return e.data.text(
        [
            (*KEY, "fixed", "table"),
            *((*k, FIXED[a], TABLES[b]) for k, (a, b) in fixed.items()),
        ]
    )
