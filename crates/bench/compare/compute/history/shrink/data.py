"""Versioned endpoint parameters, evidence sufficient statistics, and independent replay checks."""

import csv
import gzip
import hashlib
import itertools
import math
import statistics
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(1, str(BASE))
import audit
import oracle
import records
from records import BUDGETS, PARAMS, TASKS, Job, digest, manifest, numbers, require

PANELS = {"development": 128, "validation": 128, "a": 2048, "b": 2048}
BLIND = ("a", "b")
FILES = tuple(f"{p}.bin.gz" for p in PANELS) + ("selected.tsv", "environment.json")
SOURCES = (
    "average.rs",
    "learn.rs",
    "loss.rs",
    "task.rs",
    "audit.py",
    "oracle.py",
    "records.py",
    "selected.tsv",
    "seeds.tsv",
    "commitment.sha256",
    "protocol.md",
    "shrink/protocol.md",
    "shrink/commitment.sha256",
    "shrink/worker.rs",
    "shrink/tests.rs",
    "shrink/data.py",
    "shrink/collect.py",
    "shrink/stats.py",
    "shrink/review.py",
    "shrink/test_review.py",
)
MODEL = struct.Struct(f"<{PARAMS}d")
PROBE = struct.Struct("<90f")
PAIR = struct.Struct("<2d")


def source():
    check = HERE / "source.sha256"
    require(
        check.read_text() == manifest(BASE, SOURCES),
        "changed history source or protocol",
    )
    return digest(check)


def fixed():
    with (BASE / "selected.tsv").open() as f:
        rules = {
            (row["task"], int(row["updates"])): row["fixed"]
            for row in csv.DictReader(f, delimiter="\t")
        }
    require(set(rules) == set(itertools.product(TASKS, BUDGETS)), "missing fixed rule")
    require(
        all(rules[k] == ("swa7" if k == ("dispatch", 336) else "ema25") for k in rules),
        "changed reference",
    )
    return rules


def jobs(panel, root):
    blind = panel in BLIND
    tasks = TASKS if blind else TASKS[:2]
    for task, i in itertools.product(tasks, range(PANELS[panel])):
        prefix = f"{root}/{task}/{i}/".encode("ascii")
        a, b = (
            int.from_bytes(hashlib.sha256(prefix + role).digest()[:8], "little")
            for role in (b"replay", b"initial")
        )
        yield Job(task, i, a, b, 66 if blind else 30)


def roots(path):
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "seed commitment",
    )
    lines = [line.split("\t") for line in path.read_text().splitlines()]
    require([p for p, _ in lines] == list(PANELS), "seed panels")
    require(all(len(bytes.fromhex(v)) == 16 for _, v in lines), "seed root length")
    earlier = records.roots(BASE / "seeds.tsv")
    past = {
        s
        for p, v in earlier.items()
        for job in records.jobs(p, v)
        for s in (job.replay, job.initial)
    }
    current = [
        s for p, v in lines for job in jobs(p, v) for s in (job.replay, job.initial)
    ]
    require(
        len(set(current)) == len(current) and past.isdisjoint(current), "reused seed"
    )
    return dict(lines)


def header(job):
    return records.HEADER.pack(
        b"BLD\x01",
        job.replay,
        job.initial,
        TASKS.index(job.task),
        job.rows,
        job.pair == 0,
    )


def text(rows):
    return "".join(
        "\t".join(f"{x:.10f}" if isinstance(x, float) else str(x) for x in row) + "\n"
        for row in rows
    )


def uncertainty(blocks, length):
    means, variances = zip(*blocks, strict=True)
    k = len(blocks)
    m = statistics.fmean(means)
    base = statistics.variance(means) / k
    lag = math.fsum((a - m) * (b - m) for a, b in itertools.pairwise(means)) / (
        k * (k - 1)
    )
    noise = math.fsum(variances) / (k * k * length)
    return m, base, base + lag, noise


def fraction(m, v):
    return m * m / (m * m + v) if m > 0 else 0.0


@dataclass
class Fit:
    job: Job
    budget: int
    rule: str
    models: tuple
    actions: bytes
    blocks: tuple
    weight: float
    naive: float
    estimates: tuple

    def predictions(self, w):
        u, f = self.models
        weights = (
            u
            if w == 0
            else f
            if w == 1
            else tuple((1 - w) * a + w * b for a, b in zip(u, f, strict=True))
        )
        return audit.project(weights, self.job.rows)


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-10)


def read_fit(raw, job, budget, rule):
    models = numbers(raw, MODEL), numbers(raw, MODEL)
    actions = raw.read(60)
    require(len(actions) == 60 and max(actions) < 3, "proxy action")
    blocks = tuple(numbers(raw, PAIR) for _ in range(6 if rule == "swa7" else 7))
    require(all(v >= 0 for _, v in blocks), "negative variance")
    weight, naive = numbers(raw, PAIR)
    estimates = uncertainty(blocks, budget // 12)
    m, base, lag, noise = estimates
    require(
        0 <= weight <= naive <= 1
        and close(weight, fraction(m, max(base, lag, noise)))
        and close(naive, fraction(m, base)),
        "shrinkage weight",
    )
    fit = Fit(job, budget, rule, models, actions, blocks, weight, naive, estimates)
    if job.pair == 0:
        snapshots = [(numbers(raw, MODEL), numbers(raw, PROBE)) for _ in range(9)]
        blended = numbers(raw, struct.Struct(f"<{job.rows * 3}f"))
        verify(fit, snapshots, blended)
    return fit


def read_panel(folder, panel, root):
    rules = fixed()
    with gzip.open(folder / f"{panel}.bin.gz", "rb") as raw:
        for job in jobs(panel, root):
            require(
                raw.read(records.HEADER.size) == header(job), "input order mismatch"
            )
            batch = [read_fit(raw, job, t, rules[job.task, t]) for t in BUDGETS]
            if job.task == "dispatch" and job.rows == 30:
                extra = read_fit(raw, job, 336, "ema25")
                require(
                    batch[0].models[0] == extra.models[0],
                    "different source training histories",
                )
                batch.append(extra)
            yield batch
        require(raw.read(1) == b"", "unexpected records")


def draw(seed, index):
    mask = (1 << 64) - 1
    x = (seed + 0x9E3779B97F4A7C15 * (index + 1)) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return ((x ^ (x >> 31)) >> 11) / (1 << 53)


def sample(job, update, row, action, q):
    p, expected = oracle.law(job.task, row, action)
    x = oracle.CONTEXTS[row // 6] / 16
    stage = row // 2 % 3
    benefit = {
        "dispatch": 1 + 0.15 * stage,
        "reserve": 0.25 + 0.25 * stage,
        "service": 0.6 + 0.4 * x,
    }[job.task]
    success = draw(job.replay, 90 * update + 3 * row + action) < p
    reward = expected + (success - p) * benefit
    if stage == 2:
        return reward
    start = 3 * (row // 2 * 2 + 2 + success)
    return reward + 0.95 * max(q[start : start + 3])


def policy(scores):
    return bytes(oracle.best(*scores[i : i + 3])[0] for i in range(0, 90, 3))


def weights(rule, n):
    if rule == "swa7":
        return [0.0] * 2 + [1.0] * (n - 2)
    return [(1 if i == 0 else 0.25) * 0.75 ** (n - 1 - i) for i in range(n)]


def verify(fit, snapshots, blended):
    models, probes = zip(*snapshots, strict=True)
    for model, probe in snapshots:
        require(audit.project(model, 30) == probe, "probe mismatch")
    for coefficients, endpoint in zip(
        ([1.0] * 9, weights(fit.rule, 9)), fit.models, strict=True
    ):
        direct = audit.mix(models, coefficients)
        require(
            all(close(a, b) for a, b in zip(direct, endpoint, strict=True)),
            "endpoint mismatch",
        )
    require(fit.predictions(fit.weight) == blended, "single-pass model mismatch")
    length = fit.budget // 12
    for n in range(9 - len(fit.blocks), 10):
        u = policy(audit.mix(probes[:n], [1.0] * n))
        f = policy(audit.mix(probes[:n], weights(fit.rule, n)))
        if n == 9:
            require(u + f == fit.actions, "proxy mismatch")
            return
        q = probes[n - 1]
        first = fit.budget // 3 + (n - 1) * length
        differences = []
        for update in range(first, first + length):
            changes = [
                sample(fit.job, update, r, b, q) - sample(fit.job, update, r, a, q)
                for r, (a, b) in enumerate(zip(u, f, strict=True))
                if a != b
            ]
            differences.append(math.fsum(changes) / 30)
        m, v = fit.blocks[n - 9]
        require(
            close(m, statistics.fmean(differences))
            and close(v, statistics.variance(differences)),
            "evidence mismatch",
        )
