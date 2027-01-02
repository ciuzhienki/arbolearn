"""Study inputs, independent replay, and training policy checks."""

import gzip
import hashlib
import itertools
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(1, str(BASE / "interpolation"))
import study
from study import FIXED, data, digest, manifest, oracle, panel, records, require, screen

TASKS = ("recovery", "throughput")
WORKERS = 2
PANELS = {"development": 64, "validation": 64, "a": 1024, "b": 1024}
TIMERS = (
    "sample",
    "train",
    "build",
    "choice",
    "plan",
    "regress",
    "local",
    "quadratic",
    "select",
    *study.TIMERS[7:],
)
FILES = (*(f"{p}.bin.gz" for p in PANELS), "selected.tsv", "environment.json")
SOURCES = (
    "learn.rs",
    "average.rs",
    "task.rs",
    "loss.rs",
    "collect.py",
    "records.py",
    "review.py",
    "oracle.py",
    "audit.py",
    "shrink/data.py",
    "shrink/stats.py",
    "transfer/panel.py",
    "interpolation/screen.py",
    "interpolation/study.py",
    "interpolation/verify.py",
    "interpolation/replay.rs",
    *(
        d + name
        for d in ("", "shrink/", "transfer/", "interpolation/")
        for name in ("seeds.tsv", "commitment.sha256")
    ),
    *(
        f"regions/{name}"
        for name in (
            "protocol.md",
            "task.rs",
            "worker.rs",
            "experiment.py",
            "train.py",
            "results.py",
            "test_regions.py",
            "commitment.sha256",
        )
    ),
)
MIDPOINTS = tuple(i / 64 for i in range(17, 48, 2))
HEADER = struct.Struct("<4s8Q")
PROBE = struct.Struct("<dB")
NEURAL = struct.Struct("<288f")
BASELINE = struct.Struct("<288d")


def fingerprint():
    file = HERE / "source.sha256"
    require(manifest(BASE, SOURCES) == file.read_text(), "changed source or protocol")
    return digest(file)


@dataclass(frozen=True)
class Job:
    task: str
    index: int
    blind: bool
    seeds: tuple

    @property
    def support(self):
        return tuple(sorted((0.0, 0.25, 0.75, 1.0, (0.125, 0.875)[self.seeds[2] & 1])))

    def args(self, controls):
        return (
            *self.seeds,
            TASKS.index(self.task),
            int(self.blind),
            int(self.index == 0),
            *controls,
        )

    def header(self, controls):
        return HEADER.pack(b"REG\x01", *self.args(controls))


def jobs(name, root):
    blind = name in study.PANELS
    for task, i in itertools.product(
        TASKS if blind else TASKS[:1], range(PANELS[name])
    ):
        prefix = f"regions/{root}/{name}/{task}/{i}/"
        seeds = tuple(
            int.from_bytes(hashlib.sha256((prefix + r).encode()).digest()[:8], "little")
            for r in ("replay", "initial", "layout")
        )
        yield Job(task, i, blind, seeds)


def roots(path):
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "wrong seeds",
    )
    pairs = [line.split("\t") for line in path.read_text().splitlines()]
    require(
        [p for p, _ in pairs] == list(PANELS)
        and len({r for _, r in pairs}) == 4
        and all(len(bytes.fromhex(v)) == 16 for _, v in pairs),
        "invalid roots",
    )
    prior = set()
    for earlier in (records, data, panel, study):
        for p, r in earlier.roots(earlier.HERE / "seeds.tsv").items():
            for j in earlier.jobs(p, r):
                prior.update(j.seeds if earlier == panel else (j.replay, j.initial))
    for p, r in pairs:
        for j in jobs(p, r):
            require(len(set(j.seeds)) == 3 and prior.isdisjoint(j.seeds), "seed reuse")
            prior.update(j.seeds)
    return dict(pairs)


@cache
def laws(task, xs):
    """Probability, intercept, and coefficient of the successful outcome."""
    require(task in TASKS, "wrong task")
    result = []
    for x, t, s, a in itertools.product(xs, range(3), range(2), range(3)):
        if task == "recovery":
            p = 1 - (1 - (0.5, 0.85)[s] / (1 + 2 * x * x)) * (1.0, 0.6, 0.36)[a]
            offset, bonus = -0.18 * a, 1.0
            bounds = 1 / 6, 0.946
        else:
            p = (0.6, 0.6 + 0.3)[s] / (1.0, 1 + x, (1 + x) * (1 + x))[a]
            bonus = (0.25, 0.5, 0.75)[t]
            offset = (0.0, 0.16, 0.26)[a] + 0.20 * s - bonus
            bounds = 0.15, 0.9
        require(bounds[0] - 1e-12 <= p <= bounds[1] + 1e-12, "probability range")
        result.append((p, offset, bonus))
    return result


def counts(batch):
    """Check every seed using the previous independent draw counter or Python."""
    raw = None
    if shutil.which("rustc"):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp).resolve() / "replay"
            subprocess.run(
                ["rustc", "--edition=2024", "-O", "replay.rs", "-o", exe],
                cwd=study.HERE,
                check=True,
            )
            payload = b"".join(
                job.seeds[0].to_bytes(8, "little")
                + study.Q.pack(*(p for p, _, _ in laws(job.task, job.support)))
                for job in batch
            )
            raw = struct.iter_unpack(
                "<90H", subprocess.check_output([exe], input=payload)
            )
    for job in batch:
        for t in records.BUDGETS:
            if raw is None or job.index == 0:
                direct = tuple(
                    sum(data.draw(job.seeds[0], j) < p for j in range(k, 90 * t, 90))
                    for k, (p, _, _) in enumerate(laws(job.task, job.support))
                )
                require(raw is None or next(raw) == direct, "draw count mismatch")
                yield direct
            else:
                yield next(raw)
    require(raw is None or next(raw, None) is None, "extra draw counts")


def training(raw, job, t, hits, fixed):
    observed = []
    exact = []
    for k, ((p, r, b), h) in enumerate(
        zip(laws(job.task, job.support), hits, strict=True)
    ):
        reward, high = records.numbers(raw, study.CELL)
        terminal = k % 18 >= 12
        require(
            high == (0 if terminal else h) and abs(reward / t - r - b * h / t) < 1e-12,
            "wrong training samples",
        )
        observed.append((reward / t, high / t))
        exact.append((r + p * b, 0.0 if terminal else p))
    chosen = raw.read(1)
    estimates = []
    truth = []
    policies = []
    ties = []
    predictions = []
    for _ in FIXED:
        policy = raw.read(30)
        require(len(policy) == 30 and max(policy) < 3, "invalid policy")
        estimate, n = records.numbers(raw, PROBE)
        measured = screen.solve(observed, policy)[0]
        require(n <= 30 and abs(estimate - measured) < 1e-12, "empirical return")
        estimates.append(measured)
        policies.append(policy)
        truth.append(screen.solve(exact, policy)[0])
        ties.append(n)
        if job.blind:
            predictions.append(records.numbers(raw, NEURAL))
    selected = screen.choose(estimates, fixed)
    require(chosen == bytes([selected]), "selection mismatch")
    if job.blind:
        _, q = screen.solve(observed)
        for weights in regressors(job.support):
            scores = records.numbers(raw, BASELINE)
            check_regression(scores, weights, q)
            predictions.append(scores)
    if job.index == 0:
        witness(raw, job, policies, ties, predictions)
    return selected, truth, estimates, ties, predictions


def determinant(a, b, c):
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        + a[1] * (b[2] * c[0] - b[0] * c[2])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


@cache
def regressors(xs):
    """Solve the normal equations with integer determinants in units of 1/64."""
    grid = [round(x * 64) for x in xs]
    matrix = [[sum(x ** (i + j) for x in grid) for i in range(3)] for j in range(3)]
    scale = determinant(*matrix)
    local = []
    quadratic = []
    for x in MIDPOINTS:
        w = 2 * (x - 0.25)
        local.append(tuple((1 - w if z == 16 else w if z == 48 else 0.0) for z in grid))
        rhs = [round(64 * x) ** i for i in range(3)]
        coefs = [determinant(*matrix[:i], rhs, *matrix[i + 1 :]) for i in range(3)]
        quadratic.append(
            tuple((coefs[0] + z * (coefs[1] + z * coefs[2])) / scale for z in grid)
        )
    return local, quadratic


def check_regression(scores, weights, q):
    a, b, c, d, e = (q[i : i + 18] for i in range(0, 90, 18))
    expected = (
        v * a[j] + w * b[j] + x * c[j] + y * d[j] + z * e[j]
        for v, w, x, y, z in weights
        for j in range(18)
    )
    require(
        all(abs(r - u) < 1e-11 for r, u in zip(scores, expected, strict=True)),
        "table predictions",
    )


def witness(raw, job, policies, ties, predictions):
    models = [records.numbers(raw, data.MODEL) for _ in range(9)]
    weights, *_ = data.audit.coefficients([(0.0,) * 90] * 9)
    xs = job.support + (MIDPOINTS if job.blind else ())
    for k, name in enumerate(FIXED):
        direct = data.audit.mix(models, weights[name])
        # Keep the streaming arithmetic order for exact rounding at a decision boundary.
        active = [(m, w) for m, w in zip(models, weights[name], strict=True) if w]
        model = list(active[0][0])
        for count, (m, _) in enumerate(active[1:], 2):
            fraction = {"ema25": 0.25, "ema50": 0.5}.get(name, 1 / count)
            model = [u + fraction * (v - u) for u, v in zip(model, m, strict=True)]
        require(
            all(abs(a - b) < 1e-12 for a, b in zip(direct, model, strict=True)),
            "direct average",
        )
        q = []
        for x, t, s in itertools.product(xs, (-1, 0, 1), (-1, 1)):
            h = [
                max(
                    0.0,
                    model[96 + i]
                    + (2 * x - 1) * model[i]
                    + t * model[i + 32]
                    + s * model[i + 64],
                )
                for i in range(32)
            ]
            for a in range(3):
                value = model[224 + a]
                for i, v in enumerate(h):
                    value += v * model[128 + a * 32 + i]
                q.append(value)
        rounded = struct.unpack(f"<{len(q)}f", struct.pack(f"<{len(q)}f", *q))
        require(
            panel.policy(rounded[:90]) == policies[k]
            and tie_count(rounded[:90]) == ties[k],
            "training actions",
        )
        if job.blind:
            require(
                panel.policy(rounded[90:]) == panel.policy(predictions[k])
                and rounded[90:] == predictions[k],
                "witness prediction",
            )


def tie_count(scores):
    return sum(
        oracle.best(*scores[j : j + 3])[1] == 0 for j in range(0, len(scores), 3)
    )


def read(folder, name, root, controls):
    batch = list(jobs(name, root))
    samples = counts(batch)
    with gzip.open(folder / f"{name}.bin.gz", "rb") as raw:
        for job in batch:
            require(raw.read(HEADER.size) == job.header(controls), "wrong job header")
            for t, fixed in zip(records.BUDGETS, controls, strict=True):
                yield job, t, training(raw, job, t, next(samples), fixed)
        require(not raw.read(1) and next(samples, None) is None, "extra data")


def calibrate(folder, name, root, controls=(0, 0)):
    groups = {t: [] for t in records.BUDGETS}
    for job, t, (_, truth, *_) in read(folder, name, root, controls):
        require(not job.blind and job.task == TASKS[0], "invalid calibration")
        groups[t].append(truth)
    table = [("budget", *FIXED)]
    indices = []
    for t, rows in groups.items():
        values = tuple(statistics.fmean(col) for col in zip(*rows, strict=True))
        table.append((t, *values))
        indices.append(panel.choose(values))
    return tuple(indices), data.text(table)


def lock(indices):
    return data.text(
        [
            ("budget", "fixed"),
            *zip(records.BUDGETS, (FIXED[i] for i in indices), strict=True),
        ]
    )
