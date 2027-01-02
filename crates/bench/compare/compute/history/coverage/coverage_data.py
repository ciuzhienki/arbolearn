"""Connect the paired coverage paths to the frozen sampler and numerical audits."""

import gzip
import hashlib
import io
import itertools
import math
import statistics
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "missing"))
import masked as m

sys.path.insert(1, str(BASE / "phase"))
import phase_data as prior
from masked import (
    BLIND,
    BUDGETS,
    FIXED,
    PANELS,
    TABLES,
    TASKS,
    digest,
    e,
    manifest,
    require,
)

sys.path.insert(0, str(HERE))
collect = prior.collect
text = e.data.text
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
    "interpolation/replay.rs",
    "regions/task.rs",
    "regions/experiment.py",
    "regions/results.py",
    "holdout/design.py",
    "holdout/confirm.py",
    "phase/phase_data.py",
    "missing/worker.rs",
    "missing/count.rs",
    "missing/masked.py",
    "missing/planning.rs",
    "missing/sampling.rs",
    *(
        folder + name
        for folder in (
            "",
            "shrink/",
            "transfer/",
            "interpolation/",
            "regions/",
            "holdout/",
            "phase/",
            "missing/",
            "coverage/",
        )
        for name in ("seeds.tsv", "commitment.sha256")
    ),
    *(
        f"coverage/{name}"
        for name in (
            "protocol.md",
            "build.py",
            "worker.rs",
            "coverage_data.py",
            "collect_coverage.py",
            "effects.py",
            "costs.py",
            "audit_coverage.py",
            "test_coverage.py",
        )
    ),
)
FILES = prior.FILES
ROLES = ("replay", "initial", "layout", "mask", "labels", "side")
GATES = ("all", "seen")
NAMES = (*FIXED, "F", "W")
VISIBLE = (3, 2, 1)
PATHS = ("C3", "C2", "R2", "C1", "R1")
CUTS = (112, 168, 224, 336, 672)
HEAD = struct.Struct("<4s8Q")
META = struct.Struct("<HHII")
TIMING = struct.Struct("<661Q")
TABLE_TIMERS = (
    "build",
    "complete",
    "merge",
    "plan",
    "quadratic",
    "pool",
    "train",
    *("infer_" + a for a in TABLES),
)
NET_TIMERS = (
    "fit",
    "ring",
    "fork",
    "recent",
    *("average_" + k for k in FIXED),
    "train",
    *("infer_" + k for k in NAMES),
)
KEY = ("task", "budget", "path", "target")


def fingerprint():
    file = HERE / "source.sha256"
    require(manifest(BASE, SOURCES) == file.read_text(), "source or protocol drift")
    return digest(file)


@dataclass(frozen=True)
class Job:
    fit: e.Job
    seeds: tuple

    def mask(self, visible):
        return m.Job(self.fit, self.seeds, visible, "ordered")

    def args(self):
        return (
            *self.seeds[:4],
            TASKS.index(self.fit.task),
            int(self.fit.blind),
            int(self.fit.index == 0),
            self.seeds[-1] & 1,
        )

    def header(self):
        return HEAD.pack(b"COV\x01", *self.args())


def jobs(name, root):
    for task, i in itertools.product(TASKS, range(PANELS[name])):
        base = f"coverage/{root}/{name}/{task}/{i}/"
        seeds = tuple(
            int.from_bytes(
                hashlib.sha256((base + role).encode()).digest()[:8], "little"
            )
            for role in ROLES
        )
        yield Job(e.Job(task, i, name in BLIND, seeds[:3]), seeds)


def roots():
    path = HERE / "seeds.tsv"
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "wrong seed commitment",
    )
    pairs = [s.split("\t") for s in path.read_text().splitlines()]
    require(
        [n for n, _ in pairs] == list(PANELS)
        and len({s for _, s in pairs}) == 4
        and all(len(bytes.fromhex(s)) == 16 and len(s) == 32 for _, s in pairs),
        "wrong seed layout",
    )
    known = set()
    for old in (e.records, e.data, e.panel, e.study, e, m.d, m, prior):
        earlier = old.roots() if old == prior else old.roots(old.HERE / "seeds.tsv")
        for name, root in earlier.items():
            require(all(seed != root for _, seed in pairs), "old root")
            if old == m:
                for _, seeds in m.bases(name, root):
                    known.update(seeds)
            else:
                for item in old.jobs(name, root):
                    known.update(
                        item.seeds
                        if hasattr(item, "seeds")
                        else (item.replay, item.initial)
                    )
    for name, root in pairs:
        for job in jobs(name, root):
            require(
                len(set(job.seeds)) == len(ROLES) and known.isdisjoint(job.seeds),
                "reused stream",
            )
            known.update(job.seeds)
    return dict(pairs)


def table_order():
    for v in VISIBLE:
        for t in BUDGETS:
            for kind in ("C",) if v == 3 else ("C", "R"):
                yield t, kind + str(v)


def network_order():
    for v in VISIBLE:
        for mode in GATES[:1] if v == 3 else GATES:
            for t in BUDGETS:
                for kind in ("C",) if v == 3 else ("C", "R", "L"):
                    yield t, kind + str(v), mode


def length(path, t):
    n = int(path[1]) * t // 3
    return (n if path[0] == "L" else t, t if path[0] == "C" else n)


def check_network(model, job, predictions, policy, ties):
    q = []
    xs = job.fit.support + (e.MIDPOINTS if job.fit.blind else ())
    for x, t, s in itertools.product(xs, (-1, 0, 1), (-1, 1)):
        hidden = [
            max(
                0.0,
                model[96 + i]
                + (2 * x - 1) * model[i]
                + t * model[32 + i]
                + s * model[64 + i],
            )
            for i in range(32)
        ]
        for a in range(3):
            value = model[224 + a]
            for i, h in enumerate(hidden):
                value += h * model[128 + a * 32 + i]
            q.append(value)
    packed = struct.Struct(f"<{len(q)}f")
    q = packed.unpack(packed.pack(*q))
    require(
        e.panel.policy(q[:90]) == policy
        and e.tie_count(q[:90]) == ties
        and tuple(q[90:]) == predictions,
        "reconstructed final or four-copy policy",
    )


def witness(raw, job, t, train, ties, gap, test_ties):
    preds = [e.records.numbers(raw, e.NEURAL) for _ in gap]
    for q, action, n in zip(preds, gap, test_ties, strict=True):
        require(e.panel.policy(q) == action and e.tie_count(q) == n, "gap predictions")
    models = []
    if len(train) == 9:
        chunk = raw.read(9 * e.data.MODEL.size)
        models = list(e.data.MODEL.iter_unpack(chunk))
        e.witness(io.BytesIO(chunk), job.fit, train[:7], ties[:7], preds[:7])
    last = [e.records.numbers(raw, e.data.MODEL) for _ in range(4)]
    if models:
        require(
            (models[-4:] == last if t == 336 else models[-2:] == last[1::2]),
            "checkpoint overlap",
        )
    average = list(last[0])
    for k, model in enumerate(last[1:], 2):
        average = [a + (1 / k) * (b - a) for a, b in zip(average, model, strict=True)]
    require(
        max(
            abs(v - math.fsum(col) / 4)
            for v, col in zip(average, zip(*last, strict=True), strict=True)
        )
        < 1e-12,
        "recent average",
    )
    for idx, model in ((-2, last[-1]), (-1, average)):
        check_network(model, job, preds[idx] if preds else (), train[idx], ties[idx])


@dataclass(frozen=True)
class Row:
    task: str
    index: int
    t: int
    side: int
    train: dict
    gap: dict
    outside: dict


def read_job(raw, job, samples):
    require(raw.read(HEAD.size) == job.header(), "wrong training job")
    ordered = bytes(itertools.chain.from_iterable(m.orders(job.seeds[3])))
    require(raw.read(90) == ordered, "wrong action orders")
    rows = {
        t: Row(job.fit.task, job.fit.index, t, job.seeds[-1] & 1, {}, {}, {})
        for t in BUDGETS
    }
    counts = {}
    for v in VISIBLE:
        # The independent counter repeats its result for the two coordinate presentations.
        for t in BUDGETS:
            counts[t, v] = next(samples)
        for t in BUDGETS:
            require(next(samples) == counts[t, v], "counter presentation mismatch")
    for t, path in table_order():
        v = int(path[1])
        mask = job.mask(v)
        hits = (
            counts[t, v]
            if path[0] == "C"
            else tuple(
                h if on else 0
                for h, on in zip(counts[t, 3], mask.supported(), strict=True)
            )
        )
        cells = m.read_cells(raw, mask, length(path, t)[1], hits)
        local, _, pool = m.complete(job.fit.support, cells)
        anchors, queries = m.table_actions(
            job.fit.support, local, pool, job.fit.blind, job.fit.index == 0
        )
        for group, expected in ((rows[t].train, anchors), (rows[t].gap, queries)):
            for key, action in zip(TABLES if expected else (), expected, strict=True):
                require(m.d.listed(raw, len(action), 3) == action, "wrong table action")
                group[path, key] = action
    for t, path, mode in network_order():
        row = rows[t]
        step, n, queries, outside = e.records.numbers(raw, META)
        require(
            (step, n) == length(path, t)
            and queries == 20 * step
            and outside <= queries
            and (path != "C3" or not outside),
            "update or mask count",
        )
        row.outside[path, mode] = outside
        names = NAMES[-2:] if path.startswith("L") else NAMES
        train = tuple(m.d.listed(raw, 30, 3) for _ in names)
        ties = m.d.listed(raw, len(names), 31)
        gap = test_ties = ()
        if job.fit.blind:
            gap = tuple(m.d.listed(raw, 96, 3) for _ in names)
            test_ties = m.d.listed(raw, len(names), 97)
        if job.fit.index == 0:
            witness(raw, job, t, train, ties, gap, test_ties)
        for group, policies in ((row.train, train), (row.gap, gap)):
            for key, action in zip(names if policies else (), policies, strict=True):
                group[path, mode, key] = action
    yield from rows.values()


def read(folder, panel, root):
    batch = list(jobs(panel, root))
    samples = m.counts([j.mask(v) for j in batch for v in VISIBLE])
    with gzip.open(folder / f"{panel}.bin.gz", "rb") as raw:
        for job in batch:
            yield from read_job(raw, job, samples)
        require(not raw.read(1) and next(samples, None) is None, "extra records")


def tune(folder, root):
    label_jobs = [
        e.Job(j.fit.task, j.fit.index, False, (j.seeds[4], j.seeds[1], j.seeds[2]))
        for j in jobs("development", root)
    ]
    samples = e.counts(label_jobs)
    labels = {}
    for fit in label_jobs:
        next(samples)
        hits = next(samples)
        labels[fit.task, fit.index] = [
            (b + d * h / 672, h / 672 if k % 18 < 12 else 0.0)
            for k, ((_, b, d), h) in enumerate(
                zip(e.laws(fit.task, fit.support), hits, strict=True)
            )
        ]
    require(next(samples, None) is None, "development counts")
    sums = defaultdict(list)
    for row in read(folder, "development", root):
        table = labels[row.task, row.index]
        for path, mode in row.outside:
            if path.startswith("L"):
                continue
            values = [e.screen.solve(table, row.train[path, mode, r])[0] for r in FIXED]
            sums[row.task, row.t, path, mode].append(values)
    controls = {}
    table = [(*KEY, *FIXED)]
    for key, batch in sums.items():
        require(len(batch) == PANELS["development"], "development fits")
        means = tuple(statistics.fmean(col) for col in zip(*batch, strict=True))
        table.append((*key, *means))
        controls[key] = FIXED[e.panel.choose(means)]
    return controls, text(table)


def lock(controls):
    return text(
        [
            (*KEY, "K", "retuned"),
            *(
                (*key, controls[key[0], key[1], "C" + key[2][1], "all"], v)
                for key, v in controls.items()
            ),
        ]
    )
