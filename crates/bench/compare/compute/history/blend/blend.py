"""Commit inputs and reconstruct masks, samples, and conditional choices."""

import gzip
import hashlib
import itertools
import math
import shutil
import statistics as st
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(1, str(BASE / "missing"))
import masked as m
from masked import BUDGETS, FIXED, TABLES, TASKS, digest, e, manifest, require

PANELS = {"d1": 64, "d2": 64, "validation": 32, "a": 1024, "b": 1024}
DEV = ("d1", "d2")
BLIND = ("a", "b")
VIEWS = ("one", "one_shuffle", "two", "two_shuffle", "transfer")
ROLES = (
    "replay",
    "initial",
    "layout",
    "mask",
    "anchor",
    "query",
    "support",
    "distortion",
    "labels",
)
POLICIES = ("adaptive", "fixed", "coverage", "neural", "table", "pooled", "interior")
CANDIDATES = (
    *((None, t, 0.0) for t in range(3)),
    *((n, None, 1.0) for n in range(7)),
    *((n, t, w / 8) for n, t, w in itertools.product(range(7), range(3), range(1, 8))),
)
FILES = (
    *(f"{p}.bin.gz" for p in PANELS),
    "probes.bin",
    "selected.tsv",
    "environment.json",
)
SOURCES = (
    *(p for p in m.SOURCES if not p.startswith("missing/")),
    "missing/seeds.tsv",
    "missing/commitment.sha256",
    "missing/masked.py",
    "missing/planning.rs",
    "missing/protocol.md",
    "missing/contrasts.tsv",
    "missing/matrix.tsv",
    *(
        f"blend/{f}"
        for f in (
            "protocol.md",
            "commitment.sha256",
            "worker.rs",
            "sampling.rs",
            "mix.rs",
            "count.rs",
            "blend.py",
            "gate.py",
            "fit.py",
            "check.py",
            "test_blend.py",
        )
    ),
)
TIMERS = (
    "sample",
    "aggregate",
    "train",
    *(f"average_{r}" for r in FIXED),
    "completion",
    "pool",
    "local_plan",
    "regress",
    "pool_plan",
    "coverage",
    "quality",
    "route",
    *(f"infer_{r}" for r in FIXED + TABLES),
    *(f"mix_{r}" for r in POLICIES),
    *(f"deploy_{r}" for r in POLICIES),
)
OUTSIDE = (1 / 16, 15 / 16)
PAIR = struct.Struct("<dd")
LABEL = struct.Struct("<36H")
CELL = struct.Struct("<dH")
NAMES = ("task", "view", "updates")


def source():
    file = HERE / "source.sha256"
    require(file.read_text() == manifest(BASE, SOURCES), "source drift")
    return digest(file)


def bases(panel, root):
    for task, i in itertools.product(TASKS, range(PANELS[panel])):
        base = f"blend/{root}/{panel}/{task}/{i}/"
        seeds = tuple(
            int.from_bytes(hashlib.sha256((base + r).encode()).digest()[:8], "little")
            for r in ROLES
        )
        yield e.Job(task, i, panel in BLIND, seeds[:3]), seeds


def roots(path):
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "seed drift",
    )
    pairs = [row.split("\t") for row in path.read_text().splitlines()]
    require(
        [k for k, _ in pairs] == list(PANELS)
        and len({r for _, r in pairs}) == len(PANELS)
        and all(len(bytes.fromhex(r)) == 16 for _, r in pairs),
        "seed roots",
    )
    seen = set()
    for old in (e.records, e.data, e.panel, e.study, e, m.d, m):
        previous = old.HERE / "seeds.tsv"
        require(
            (old.HERE / "commitment.sha256").read_text()
            == f"{digest(previous)}  seeds.tsv\n",
            "older seed drift",
        )
        for row in previous.read_text().splitlines():
            name, root = row.split("\t")
            require(all(seed != root for _, seed in pairs), "repeated root")
            if old is m:
                for _, numbers in old.bases(name, root):
                    seen.update(numbers)
            else:
                for job in old.jobs(name, root):
                    seen.update(
                        job.seeds
                        if hasattr(job, "seeds")
                        else (job.replay, job.initial)
                    )
    for name, root in pairs:
        for _, seeds in bases(name, root):
            require(len(set(seeds)) == 9 and seen.isdisjoint(seeds), "stream reuse")
            seen.update(seeds)
    return dict(pairs)


def mapping(xs, q, seed):
    return tuple(
        sorted(range(len(xs)), key=lambda j: (1 - q) * xs[j] + q * e.data.draw(seed, j))
    )


@dataclass(frozen=True)
class Job:
    fit: e.Job
    seeds: tuple
    view: str
    development: bool

    @property
    def distortion(self):
        v = VIEWS.index(self.view)
        return e.data.draw(self.seeds[7], 0) if v == 4 else v % 2

    @property
    def anchors(self):
        return mapping(self.fit.support, self.distortion, self.seeds[4])

    @property
    def grid(self):
        return e.MIDPOINTS if self.fit.blind else OUTSIDE

    @property
    def query(self):
        return mapping(self.grid, self.distortion, self.seeds[5])

    @property
    def visible(self):
        if self.view != "transfer":
            return (1 + VIEWS.index(self.view) // 2,) * 30
        seed = self.seeds[6]
        p = e.data.draw(seed, 0)
        return tuple(1 + int(e.data.draw(seed, i + 1) < p) for i in range(30))

    def limits(self):
        return tuple(
            672 // n if a in order[:n] else 0
            for n, order in zip(self.visible, m.orders(self.seeds[3]), strict=True)
            for a in range(3)
        )

    def group(self):
        return f"{self.fit.task}_{self.view}"

    def args(self, rules):
        plan = (
            ()
            if self.development
            else tuple(k for t in BUDGETS for k in rules[self.fit.task, t])
        )
        return (
            *self.seeds[:5],
            *self.seeds[6:8],
            TASKS.index(self.fit.task),
            VIEWS.index(self.view),
            0 if self.development else 2 if self.fit.blind else 1,
            int(self.fit.index == 0),
            *plan,
        )

    def header(self, rules):
        args = self.args(rules)
        order = m.reindex(m.orders(self.seeds[3]), self.anchors, 6)
        return (
            struct.pack(f"<4s{len(args)}Q", b"BLN\x01", *args)
            + bytes(self.anchors)
            + bytes(m.reindex(self.visible, self.anchors, 6))
            + bytes(itertools.chain.from_iterable(order))
        )


def jobs(name, root):
    for fit, seeds in bases(name, root):
        for view in VIEWS if fit.blind else VIEWS[:-1]:
            yield Job(fit, seeds, view, name in DEV)


def recount(requests):
    stream = None
    if shutil.which("rustc"):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp).resolve() / "count"
            subprocess.run(
                ["rustc", "--edition=2024", "-O", "count.rs", "-o", exe],
                cwd=HERE,
                check=True,
            )
            payload = bytearray()
            for seed, laws, limits, _ in requests:
                payload.extend(struct.pack("<QH", seed, len(limits)))
                for (p, _, _), n in zip(laws, limits, strict=True):
                    payload.extend(CELL.pack(p, n))
            width = len(requests[0][2])
            stream = struct.iter_unpack(
                f"<{width}H", subprocess.check_output([exe], input=payload)
            )
    for seed, laws, limits, audit in requests:
        for t in BUDGETS:
            if stream is None or audit:
                hits = tuple(
                    sum(
                        e.data.draw(seed, j * len(laws) + i) < p
                        for j in range(n * t // 672)
                    )
                    for i, ((p, _, _), n) in enumerate(zip(laws, limits, strict=True))
                )
                require(stream is None or next(stream) == hits, "sample replay")
                yield hits
            else:
                yield next(stream)
    require(stream is None or next(stream, None) is None, "extra sample counts")


def probes(name, root):
    require(name not in BLIND, "no blind labels")
    requests = [
        (seeds[-1], e.laws(fit.task, OUTSIDE), (672,) * 36, fit.index == 0)
        for fit, seeds in bases(name, root)
    ]
    data = recount(requests)
    for (fit, _), (_seed, laws, _limits, _audit) in zip(
        bases(name, root), requests, strict=True
    ):
        next(data)
        hits = next(data)
        table = [
            (a + b * h / 672, h / 672 if i % 18 < 12 else 0.0)
            for i, ((_, a, b), h) in enumerate(zip(laws, hits, strict=True))
        ]
        yield fit.task, fit.index, LABEL.pack(*hits), table
    require(next(data, None) is None, "excess probe records")


def raw_table(raw, job, t, hits):
    limits = job.limits()
    laws = e.laws(job.fit.task, job.fit.support)
    data = []
    for i in m.reindex(range(90), job.anchors, 18):
        r, k, n = e.records.numbers(raw, m.CELL)
        _, base, bonus = laws[i]
        require(
            n == limits[i] * t // 672
            and k == (hits[i] if i % 18 < 12 else 0)
            and (
                abs((r - base * n - bonus * hits[i]) / n) < 1e-12 if n else r == k == 0
            ),
            "wrong observation or unsupported label",
        )
        data.append((r, k, n))
    return data


def quality(xs, data):
    reward = []
    successor = []
    for j in range(18):
        observed = [
            (x, r / n, k / n) for x, (r, k, n) in zip(xs, data[j::18], strict=True) if n
        ]
        for (x, r, p), (y, s, q) in itertools.combinations(observed, 2):
            reward.append((y - x, (r - s) ** 2))
            if j < 12:
                successor.append((y - x, (p - q) ** 2))

    def correlation(items):
        x, y = zip(*items, strict=True)
        for values in (x, y):
            center = st.fmean(values)
            limit = 1e-12 * max(1.0, abs(center))
            if math.fsum((z - center) ** 2 for z in values) <= len(values) * limit**2:
                return 0.0
        return st.correlation(x, y)

    return (correlation(reward) + correlation(successor)) / 2


def predictions(job, data):
    xs = job.fit.support
    local, _, pool = m.complete(xs, data)
    q = e.screen.solve(local)[1]
    global_q = e.screen.solve(pool * 5)[1]
    coefficients = list(m.coefficients(xs, q))
    linear = []
    poly = []
    for x in job.grid:
        k = next(i for i, z in enumerate(xs) if z > x)
        w = (x - xs[k - 1]) / (xs[k] - xs[k - 1])
        linear.extend(
            (1 - w) * q[j - 18] + w * q[j] for j in range(k * 18, (k + 1) * 18)
        )
        poly.extend(c + x * (b + a * x) for c, b, a in coefficients)
    if job.fit.blind and job.fit.index == 0:
        for scores, weights in zip([linear, poly], e.regressors(xs), strict=True):
            e.check_regression(scores, weights, q)
    return linear, poly, global_q[:18] * len(job.grid)


def route(control, coverage, score):
    neural, table, fixed, left, right, kind, bits, lo, hi, interior = control
    cut = struct.unpack("<d", bits.to_bytes(8, "little"))[0]
    require(math.isfinite(cut) and 0 <= kind <= 2, "wrong threshold")
    first = lo if kind == 0 or (coverage if kind == 1 else score) <= cut else hi
    return (
        first,
        fixed,
        left if coverage <= 1.5 else right,
        neural,
        table,
        2,
        interior,
    )


def policy(candidate, neural, tables):
    n, t, w = CANDIDATES[candidate]
    if w == 0:
        return e.panel.policy(tables[t])
    if w == 1:
        return e.panel.policy(neural[n])
    return e.panel.policy(
        [(1 - w) * a + w * b for a, b in zip(tables[t], neural[n], strict=True)]
    )


def witness(raw, grid, neural, layout):
    history = [e.records.numbers(raw, e.data.MODEL) for _ in range(9)]
    weights, *_ = e.data.audit.coefficients([(0.0,) * 90] * 9)
    for j, name in enumerate(FIXED):
        source = [v for v, k in zip(history, weights[name], strict=True) if k]
        model = list(source[0])
        for i, row in enumerate(source[1:], 2):
            w = {"ema25": 0.25, "ema50": 0.5}.get(name, 1 / i)
            model = [a + w * (b - a) for a, b in zip(model, row, strict=True)]
        direct = e.data.audit.mix(history, weights[name])
        require(
            max(abs(a - b) for a, b in zip(direct, model, strict=True)) < 1e-12,
            "average drift",
        )
        pred = []
        for x, t, s in itertools.product(grid, (-1.0, 0.0, 1.0), (-1.0, 1.0)):
            relu = [
                max(
                    0.0,
                    model[96 + i]
                    + (2 * x - 1) * model[i]
                    + t * model[i + 32]
                    + s * model[i + 64],
                )
                for i in range(32)
            ]
            for action in range(3):
                value = model[224 + action]
                for i, h in enumerate(relu):
                    value += h * model[128 + action * 32 + i]
                pred.append(value)
        require(
            layout.pack(*pred) == layout.pack(*neural[j]), "neural prediction drift"
        )


@dataclass
class Record:
    job: Job
    t: int
    coverage: float
    quality: float
    choices: tuple
    policies: tuple


def decode(raw, job, t, control, hits):
    data = raw_table(raw, job, t, hits)
    coverage, score = e.records.numbers(raw, PAIR)
    require(
        coverage == sum(job.visible) / 30
        and abs(quality(job.fit.support, data) - score) < 1e-10,
        "wrong routing feature",
    )
    choices = ()
    full = job.development or job.fit.index == 0
    if not job.development:
        choices = route(control, coverage, score)
        require(raw.read(7) == bytes(choices), "wrong route")
    active = set(range(7)) if full else {CANDIDATES[k][0] for k in choices} - {None}
    require(raw.read(1) == bytes([sum(1 << k for k in active)]), "neural mask")
    width = 18 * len(job.grid)
    layout = struct.Struct(f"<{width}f")
    neural = {k: e.records.numbers(raw, layout) for k in sorted(active)}
    tables = predictions(job, data)
    if full:
        table_row = struct.Struct(f"<{width}d")
        for expected in tables:
            actual = e.records.numbers(raw, table_row)
            require(actual == tuple(expected), "table predictions")
    if job.development:
        policies = tuple(policy(k, neural, tables) for k in range(len(CANDIDATES)))
    else:
        policies = tuple(policy(k, neural, tables) for k in choices)
        require(
            raw.read(7 * width // 3) == b"".join(policies), "wrong blended decision"
        )
    if job.fit.index == 0:
        witness(raw, job.grid, neural, layout)
    return Record(job, t, coverage, score, choices, policies)


def read(folder, name, root, controls):
    batch = list(jobs(name, root))
    requests = [
        (j.seeds[0], e.laws(j.fit.task, j.fit.support), j.limits(), j.fit.index == 0)
        for j in batch
    ]
    counts = recount(requests)
    with gzip.open(folder / f"{name}.bin.gz", "rb") as raw:
        for job in batch:
            head = job.header(controls)
            require(
                raw.read(len(head)) == head, "record seed, support, or layout mismatch"
            )
            for t in BUDGETS:
                yield decode(raw, job, t, controls.get((job.fit.task, t)), next(counts))
        require(not raw.read(1) and next(counts, None) is None, "trailing records")
