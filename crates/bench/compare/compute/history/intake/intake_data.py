"""Bind the paired law, verify every sample count, and reconstruct checkpoint witnesses."""

import gzip
import hashlib
import itertools
import struct
import subprocess
import sys
from dataclasses import dataclass
from functools import cache

from build_intake import BASE, HERE

sys.path.insert(0, str(BASE / "twins"))
import read_twins as prior
import worlds as w
from worlds import BUDGETS, FAMILIES, MASKS, digest, e, m, manifest, require

PANEL = {"development": 64, "validation": 16, "screen": 64}
SCHEDULE = ("early", "late")
SIGNS = (-1, 1, 0)
PROBE = ("anchor", *SIGNS)
METHODS = (*w.RULES, "swa4", "swa6", "swa8", *(f"copy{i}" for i in range(1, 10)))
NEW = tuple((19 + 2 * i) / 68 for i in range(16))
CLOCK = struct.Struct("<316Q")
STAMP = struct.Struct("<HH")
SOURCES = (
    *(
        s
        for s in w.SOURCES
        if not s.startswith("twins/") and s.endswith((".py", ".rs"))
    ),
    *(
        f"twins/{s}"
        for s in (
            "build.py",
            "worlds.py",
            "read_twins.py",
            "worker.rs",
            "policies.py",
            "values.py",
            "protocol.md",
            "seeds.tsv",
            "commitment.sha256",
        )
    ),
    *(
        f"intake/{s}"
        for s in (
            "protocol.md",
            "seeds.tsv",
            "commitment.sha256",
            "worker.rs",
            "build_intake.py",
            "direct.rs",
            "intake_data.py",
            "decisions.py",
            "collect_intake.py",
            "intake_results.py",
            "intake_details.py",
            "review_intake.py",
            "test_intake.py",
        )
    ),
)
FILES = (
    "environment.json",
    "selected.tsv",
    *(f"{p}.{s}.gz" for p in PANEL for s in ("bin", "time")),
)


def source():
    path = HERE / "source.sha256"
    require(manifest(BASE, SOURCES) == path.read_text(), "source drift")
    return digest(path)


def roots():
    roots = {}
    seen = set()
    for base in (w.HERE, HERE):
        seed = base / "seeds.tsv"
        require(
            (base / "commitment.sha256").read_text() == f"{digest(seed)}  seeds.tsv\n",
            "changed seeds",
        )
        rows = [s.split("\t") for s in seed.read_text().splitlines()]
        expected = PANEL if base == HERE else w.PANELS
        require([k for k, _ in rows] == list(expected), "seed order")
        require(
            all(len(s) == 32 and len(bytes.fromhex(s)) == 16 for _, s in rows),
            "seed length",
        )
        for _, s in rows:
            require(s not in roots, "reused root")
            roots[s] = None
        if base == w.HERE:
            for name, root in rows:
                for job in w.jobs(name, root):
                    seen.update(job.seeds)
    for name, root in rows:
        for job in jobs(name, root):
            require(seen.isdisjoint(job.seeds), "cross-panel seed collision")
            seen.update(job.seeds)
    return dict(rows)


@dataclass(frozen=True)
class Job(w.Job):
    @property
    def points(self):
        return NEW if self.gap else e.MIDPOINTS

    def law(self, xs, sign=-1):
        if sign:
            return super().law(xs, sign)
        result = []
        for (p, r, b), (q, s, c) in zip(self.law(xs, -1), self.law(xs, 1), strict=True):
            require((r, b) == (s, c), "reward depends on sign")
            result.append(((p + q) / 2, r, b))
        return result

    def labels(self):
        table = self.law(self.xs)
        require(table == self.law(self.xs, 1), "anchor sign")
        return (table, self.law([self.extra]), *(self.law([0.5], s) for s in SIGNS))

    def header(self):
        return w.HEAD.pack(b"INT\x01", *self.seeds, self.gap, self.index == 0)

    def packet(self):
        values = itertools.chain.from_iterable(
            itertools.chain.from_iterable(self.labels())
        )
        return self.header() + struct.pack("<486d", *values)


def jobs(name, root, n=None):
    seen = set()
    for family in FAMILIES:
        for i in range(PANEL[name] if n is None else n):
            path = f"intake/{root}/{name}/{family}/{i}/"
            seeds = tuple(
                int.from_bytes(
                    hashlib.sha256((path + role).encode()).digest()[:8], "little"
                )
                for role in w.ROLES
            )
            require(
                len(set(seeds)) == len(seeds) and seen.isdisjoint(seeds),
                "seed collision",
            )
            seen.update(seeds)
            yield Job(family, i, seeds, name == "screen")


def counter(exe, tasks):
    """Use the earlier independent integer implementation for every trial."""
    stream = bytearray()
    for job in tasks:
        training, *probes = job.labels()
        for laws in probes:
            stream.extend(
                prior.BLOCK.pack(job.seeds[7], 2, *([p for p, _, _ in laws] * 5))
            )
        for v in MASKS:
            keep = prior.supported(m.orders(job.seeds[2]), v)
            limits = [
                x[0] if flag else 0.0 for flag, x in zip(keep, training, strict=True)
            ]
            stream.extend(prior.BLOCK.pack(job.seeds[3], v, *limits))
    hits = prior.HITS.iter_unpack(subprocess.check_output([exe], input=stream))
    for _ in tasks:
        for _ in PROBE:
            packet = next(hits)
            yield tuple(sum(packet[i::18]) for i in range(18))
        for _ in range(8):
            yield next(hits)
    require(next(hits, None) is None, "counter tail")


def weights():
    coefs = e.data.audit.coefficients([(0.0,) * 90] * 9)[0]
    for k in (4, 6, 8):
        coefs[f"swa{k}"] = [0.0] * (9 - k) + [1.0] * k
    return tuple(coefs[name] for name in METHODS[:10])


def trace(job, end, schedule, key):
    stride = {"early": 3, "late": 2, None: 0}[schedule]
    prefix = end - stride * 84
    tag = (
        6 * job.xs.index(job.extra)
        if key == "anchor"
        else (254 if key == "replay" else 126)
    )
    steps = bytearray()
    probes = 0
    for i in range(end):
        if stride and i >= prefix and (i + 1 - prefix) % stride == 0:
            steps.extend(struct.pack("<BH", tag, probes))
            probes += 1
        else:
            steps.extend(struct.pack("<BH", 255, i - probes))
    require(probes == (84 if stride else 0), "probe count")
    return steps


def fingerprint(job, orders):
    """Rebuild a rolling checksum over the sampled action, reward, and successor at every update."""
    law, *more = job.labels()
    probes = dict(zip(PROBE, more, strict=True))
    mask = (1 << 64) - 1

    @cache
    def checksum(v, index, key):
        token = 0
        for i in range(30):
            if v:
                a = orders[i][index % v]
                k = 3 * i + a
                uniform = e.data.draw(job.seeds[3], 90 * (index // v) + k)
                p, r, b = law[k]
            else:
                group = 5 * index + i // 6
                a = group % 3
                k = 3 * (i % 6) + a
                uniform = e.data.draw(job.seeds[7], 18 * (group // 3) + k)
                p, r, b = probes[key][k]
            hit = int(uniform < p)
            bits = int.from_bytes(struct.pack("<d", r + b * hit), "little")
            nxt = 2 * (i // 2) + 3 + hit if i % 6 < 4 else 0
            token = (token * 1_000_003 + (bits ^ (a << 8) ^ nxt)) & mask
        return token

    def path(order, v, key):
        total = 0
        for tag, i in struct.iter_unpack("<BH", order):
            value = checksum(v, i, None) if tag >= 254 else checksum(0, i, key)
            total = (total * 1_000_033 + value) & mask
        return total.to_bytes(8, "little")

    return path


def decode(raw, job, endpoint, v, content, schedule=None, key=None):
    step, ties = e.records.numbers(raw, STAMP)
    require(step == endpoint and ties <= 19 * 132, "endpoint")
    order = raw.read(step * 3)
    require(order == trace(job, step, schedule, key), "training order")
    require(raw.read(8) == content(order, v, key), "batch content")
    require(len(set(METHODS)) == 19, "candidate count")
    policies = tuple(m.d.listed(raw, 132, 3) for _ in METHODS)
    snapshots = []
    if job.index == 0:
        snapshots = [e.records.numbers(raw, e.data.MODEL) for _ in range(9)]
        xs = job.xs + tuple(job.points) + (0.5,)
        models = [e.data.audit.mix(snapshots, u) for u in weights()] + snapshots
        for model, policy in zip(models, policies, strict=True):
            require(prior.prediction(model, xs) == policy, "checkpoint action mismatch")
    return policies, snapshots


def read_job(raw, job, counts):
    require(raw.read(w.HEAD.size) == job.header(), "different seed packet")
    orders = m.orders(job.seeds[2])
    require(
        raw.read(90) == bytes(itertools.chain.from_iterable(orders)), "action order"
    )
    labels, *tests = job.labels()
    content = fingerprint(job, orders)
    verify = job.index == 0
    probes = {
        key: prior.cells(
            raw, test, job.seeds[7], [True] * 18, 140, next(counts), verify
        )
        for key, test in zip(PROBE, tests, strict=True)
    }
    for v in MASKS:
        mask = prior.supported(orders, v)
        for t in BUDGETS:
            rows = {}
            copies = {}
            for step in (t - 84, t):
                samples = prior.cells(
                    raw, labels, job.seeds[3], mask, step // v, next(counts), verify
                )
                require(sum(n for _, _, n in samples) == step * 30, "anchor coverage")
                if step < t:
                    rows["observed"] = samples
                policies, witness = decode(raw, job, step, v, content)
                rows["short" if step < t else "full"] = policies
                for j, model in enumerate(witness):
                    age = t - step + 224 - j * 28
                    require(
                        copies.setdefault(age, model) == model,
                        "inconsistent anchor copies",
                    )
            for schedule in SCHEDULE:
                for key in (*PROBE, "replay"):
                    policies, witness = decode(raw, job, t, v, content, schedule, key)
                    rows[schedule, key] = policies
                    if witness and schedule == "late":
                        require(
                            witness[:3] == [copies[i] for i in (224, 196, 168)],
                            "prefix drift",
                        )
            yield job, v, t, rows, probes


def read(folder, name, root, exe, n=None):
    tasks = list(jobs(name, root, n))
    samples = counter(exe, tasks)
    with gzip.open(folder / f"{name}.bin.gz") as raw:
        for job in tasks:
            yield from read_job(raw, job, samples)
        require(not raw.read(1) and next(samples, None) is None, "record tail")
