"""Decode all site policies. Lock one menu per budget using development tasks alone."""

import gzip
import math
import struct
import subprocess
import sys
from array import array
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

from pilot import (
    BUDGETS,
    FLAGS,
    GROUPS,
    PILOT,
    Summary,
    choice,
    guards,
    require,
    streams,
    text,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sites"))
import site_data as reference
import verify_sites

independent = verify_sites

digest = reference.digest
manifest = reference.manifest
draw = reference.draw
PANELS = {"development": 2048, "validation": 256, "a": 8192, "b": 8192}
BLIND = ("a", "b")
METHODS = tuple("BFEMQCRP")
VIEWS = ("all", "outside", "smooth")
SEVERE = 0.10
FILES = tuple(f"{p}.bin.gz" for p in PANELS) + ("selected.tsv", "environment.json")
SOURCES = (
    "task.rs",
    "sites/dynamics.rs",
    "sites/planner.rs",
    "sites/site_data.py",
    "sites/verify_sites.py",
    *(
        f"scale/{p}"
        for p in (
            "protocol.md",
            "screen.md",
            "screen.tsv",
            "seeds.tsv",
            "commitment.sha256",
            "local.rs",
            "judge.rs",
            "pilot.rs",
            "pilot.py",
            "worker.rs",
            "checks.rs",
            "scale_data.py",
            "collect_scale.py",
            "verify_scale.py",
            "scale_effects.py",
            "audit_scale.py",
            "test_scale.py",
        )
    ),
)
HEAD = struct.Struct("<4s3Q")
ROW = struct.Struct("<B4dBBdB63s")
UNPACK = tuple(bytes((v >> shift) & 3 for shift in (0, 2, 4, 6)) for v in range(256))
BAD = bytes(3 in row for row in UNPACK)


def fingerprint():
    source = HERE / "source.sha256"
    require(source.read_text() == manifest(HERE.parent, SOURCES), "source changed")
    return digest(source)


def build(path, *, test=False, lint=False):
    subprocess.run(
        [
            "clippy-driver" if lint else "rustc",
            *FLAGS,
            *(["--test"] if test else []),
            "worker.rs",
            "-o",
            path.resolve(),
        ],
        cwd=HERE,
        check=True,
    )


def roots():
    seed = HERE / "seeds.tsv"
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(seed)}  seeds.tsv\n",
        "seed drift",
    )
    items = [row.split("\t") for row in seed.read_text().splitlines()]
    require(
        [p for p, _ in items] == list(PANELS)
        and len({value for _, value in items}) == 4
        and all(
            len(v) == 32 and len(bytes.fromhex(v)) == 16 and v not in PILOT.values()
            for _, v in items
        ),
        "seed layout",
    )
    used = set()
    for name, root in (*PILOT.items(), *items):
        for _, _, seeds in streams(name, root, PANELS.get(name, 256)):
            require(
                len(set(seeds)) == 3 and used.isdisjoint(seeds), "reused random stream"
            )
            used.update(seeds)
    return dict(items)


class Outcome(NamedTuple):
    candidate: int
    mean: float
    peak: float
    outside: float
    outer_peak: float
    pos: int
    outer_pos: int
    state_gap: float
    state: int
    encoded: bytes

    def actions(self):
        return b"".join(UNPACK[v] for v in self.encoded)


class Pair(NamedTuple):
    original: Outcome
    smooth: Outcome

    def metrics(self):
        x, y = self
        return (x.mean, x.outside, y.mean, x.peak, x.outer_peak, y.peak)


@dataclass(slots=True)
class Row:
    panel: str
    family: str
    index: int
    seeds: tuple
    budget: int
    counts: bytes
    arms: dict

    @property
    def center(self):
        return draw(self.seeds[0], 4)

    @property
    def radius(self):
        return 0.045 if draw(self.seeds[0], 5) < 0.5 else 0.18


def decode(body, candidates, smooth):
    require(len(body) == ROW.size * len(candidates), "short record")
    cache = {}
    results = []
    for values, idx in zip(ROW.iter_unpack(body), candidates, strict=True):
        o = Outcome(*values)
        require(
            o.candidate == idx
            and math.isfinite(o.mean + o.peak + o.outside + o.outer_peak + o.state_gap)
            and -1e-10 <= o.outer_peak <= o.peak + 1e-10
            and o.peak <= o.state_gap + 1e-10
            and o.state < 252
            and max(o.pos, o.outer_pos) < 42
            and b"\x01" not in o.encoded.translate(BAD),
            "invalid policy",
        )
        if smooth:
            require(
                (o.mean, o.peak, o.pos) == (o.outside, o.outer_peak, o.outer_pos),
                "incomplete null law",
            )
        require(
            cache.setdefault(idx, o) == o, "different predictions from the same fit"
        )
        results.append(o)
    return results


def read(folder, name, root, locked=None, *, n=None):
    dev = name == "development"
    require(dev == (locked is None), "unlocked data")
    with gzip.open(folder / f"{name}.bin.gz", "rb") as stream:
        for family, i, seeds in streams(name, root, PANELS[name] if n is None else n):
            require(stream.read(HEAD.size) == HEAD.pack(b"SCL1", *seeds), "wrong job")
            first = {}
            for smooth in (False, True):
                for b in BUDGETS:
                    counts = stream.read(21)
                    require(
                        len(counts) == 21
                        and sum(counts) == b
                        and min(counts) >= b // 28
                        and max(counts) <= 80
                        and all(n % (b // 28) == 0 for n in counts),
                        "wrong allocation",
                    )
                    ids = range(63) if dev else locked[b]
                    records = decode(stream.read(len(ids) * ROW.size), ids, smooth)
                    if not smooth:
                        first[b] = counts, records
                        continue
                    earlier, base = first[b]
                    require(earlier == counts, "different null allocation")
                    arms = {
                        k: Pair(x, y)
                        for k, x, y in zip(
                            ids if dev else METHODS, base, records, strict=True
                        )
                    }
                    yield Row(name, family, i, seeds, b, counts, arms)
        require(not stream.read(1), "trailing records")


def control(means, budget):
    selected = {g: choice(means, g) for g in GROUPS}
    m = selected["M"][0]

    def rank(i):
        return means[i].rate, -means[i].value, i

    widths = range(9 + m % 9, 45, 9)
    eligible = [i for i in widths if guards(means[i], means[0])]
    methods = (
        0,
        selected["F"][0],
        selected["E"][0],
        m,
        m - 9,
        min(eligible or widths, key=rank),
        min(range(45), key=rank),
        55 if budget == 140 else 59,
    )
    return tuple(methods)


def tune(rows):
    samples = defaultdict(lambda: [array("d") for _ in range(6)])
    for row in rows:
        for idx, pair in row.arms.items():
            for column, value in zip(
                samples[row.budget, idx], pair.metrics(), strict=True
            ):
                column.append(value)
    development = [("sweeps", "candidate", *Summary._fields, "eligible")]
    choices = [("sweeps", "method", "candidate", "eligible")]
    locked = {}
    flags = {}
    for b in BUDGETS:
        means = []
        for i in range(63):
            columns = samples[b, i]
            summary = Summary(
                *(fmean(v) for v in columns[:3]),
                *(fmean(x >= SEVERE for x in v) for v in columns[3:]),
            )
            means.append(summary)
            development.append((b, i, *summary, int(guards(summary, means[0]))))
        locked[b] = control(means, b)
        for m, idx in zip(METHODS, locked[b], strict=True):
            flags[b, m] = guards(means[idx], means[0])
            choices.append((b, m, idx, int(flags[b, m])))
    return locked, flags, text(development), text(choices)
