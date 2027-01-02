"""Committed site designs, typed observations, and development-only tuning."""

import gzip
import hashlib
import itertools
import math
import struct
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
SOURCES = (
    "task.rs",
    *(
        f"sites/{name}"
        for name in (
            "protocol.md",
            "seeds.tsv",
            "commitment.sha256",
            "worker.rs",
            "dynamics.rs",
            "planner.rs",
            "checks.rs",
            "site_data.py",
            "collect_sites.py",
            "verify_sites.py",
            "site_effects.py",
            "audit_sites.py",
            "test_sites.py",
        )
    ),
)
PANELS = {"development": 512, "validation": 128, "a": 4096, "b": 4096}
BLIND = ("a", "b")
FAMILIES = ("ramp", "load")
BUDGETS = (140, 280)
ROLES = ("law", "replay", "other", "donor", "order")
METHODS = tuple("BADXRTKGHUMVSPL")
PAIRS = ("AB", "AD", "AX", "XD")
FILES = tuple(f"{name}.bin.gz" for name in PANELS) + (
    "environment.json",
    "selected.tsv",
)
FLAGS = [
    "--edition",
    "2024",
    "-Dwarnings",
    "-C",
    "opt-level=3",
    "-C",
    "codegen-units=1",
]
HEAD = struct.Struct("<4s5Qd")
ROW = struct.Struct("<BB21s7s252sdBd")
EXTREME = struct.Struct("<BdBd")
MASK = (1 << 64) - 1
TIE = 1e-10
FULL = tuple(itertools.product(range(25), range(6)))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text(rows):
    def fmt(x):
        if isinstance(x, float):
            require(math.isfinite(x), "nonfinite statistic")
            return f"{x:.12f}"
        return str(x)

    return "".join("\t".join(map(fmt, row)) + "\n" for row in rows)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(directory, files):
    return "".join(f"{digest(directory / name)}  {name}\n" for name in files)


def fingerprint():
    path = HERE / "source.sha256"
    require(
        path.read_text() == manifest(HERE.parent, SOURCES), "changed source inventory"
    )
    return digest(path)


def build(output, *, test=False, lint=False):
    subprocess.run(
        [
            "clippy-driver" if lint else "rustc",
            *FLAGS,
            *(["--test"] if test else []),
            "worker.rs",
            "-o",
            output.resolve(),
        ],
        check=True,
        cwd=HERE,
    )


def draw(seed, i):
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return ((z ^ (z >> 31)) >> 11) / 2**53


@dataclass(frozen=True, slots=True)
class Job:
    panel: str
    family: str
    index: int
    seeds: tuple

    @property
    def center(self):
        return draw(self.seeds[0], 4)

    @property
    def radius(self):
        return 0.045 if draw(self.seeds[0], 5) < 0.5 else 0.18

    @property
    def order(self):
        return sorted(range(21), key=lambda i: draw(self.seeds[-1], i))


def jobs(panel, root, n=None):
    for i, family in itertools.product(
        range(PANELS[panel] if n is None else n), FAMILIES
    ):
        prefix = f"sites/{root}/{panel}/{family}/{i}/"
        seeds = tuple(
            int.from_bytes(hashlib.sha256((prefix + r).encode()).digest()[:8], "little")
            for r in ROLES
        )
        yield Job(panel, family, i, seeds)


def roots():
    source = HERE / "seeds.tsv"
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(source)}  seeds.tsv\n",
        "changed seed commitment",
    )
    items = [line.split("\t") for line in source.read_text().splitlines()]
    require(
        [k for k, _ in items] == list(PANELS)
        and len({v for _, v in items}) == 4
        and all(len(r) == 32 and len(bytes.fromhex(r)) == 16 for _, r in items),
        "invalid roots",
    )
    used = set()
    for panel, root in items:
        for job in jobs(panel, root):
            require(
                len(set(job.seeds)) == len(ROLES) and used.isdisjoint(job.seeds),
                "duplicate stream",
            )
            used.update(job.seeds)
    return dict(items)


class Arm(NamedTuple):
    design: int
    smooth: int
    counts: bytes
    picks: bytes
    actions: bytes
    value: float
    worst: int
    gap: float


class Extreme(NamedTuple):
    high_index: int
    high: float
    low_index: int
    decline: float


class Choice(NamedTuple):
    fixed: int
    planner: int
    adaptive: int
    refit: int
    joint: int
    adjusted: int
    peak: int

    def methods(self):
        b, s, a, r, t, w, k = self
        family = (a - 8) // 4
        require(
            0 <= b < 8
            and 8 <= a < 24
            and 8 <= t < 24
            and all(0 <= v < 6 for v in (s, r, w, k)),
            "invalid choices",
        )
        return tuple(
            zip(
                (
                    b,
                    a,
                    a,
                    a,
                    a,
                    t,
                    24,
                    0,
                    1,
                    2,
                    3,
                    4 + family,
                    8 + 4 * family,
                    b,
                    b,
                ),
                (s, s, s, s, r, w, k, s, s, s, s, s, s, 0, 1),
                strict=True,
            )
        )


@dataclass(slots=True)
class Results:
    job: Job
    best: float
    budget: int
    arms: dict
    local: dict


def reconstruct(order, center, design, budget, picks):
    grid = [1, 4, 7, 10, 13, 16, 19]
    other = [j for j in range(21) if j not in grid]
    counts = [0] * 21

    def spread(sites, total):
        base, extra = divmod(total, len(sites))
        for i, j in enumerate(sites):
            counts[j] += base + (i < extra)

    if design < 4 or design == 24:
        require(picks == bytes([255] * 7), "fixed picks")
        if design == 3:
            spread(grid, budget // 2)
            spread(order[:7], budget // 2)
        elif design == 24:
            spread(order, budget // 2)
            counts[int(center * 21)] += budget // 2
        else:
            spread((grid, other, order)[design], budget)
    else:
        family = design - 4 if design < 8 else (design - 8) // 4
        base = budget // 4 * (2 + family % 2)
        spread(grid if family < 2 else order, base)
        require(len(picks) == 7 and max(picks) < 21, "invalid sequence")
        for j in picks:
            counts[j] += (budget - base) // 7
    require(sum(counts) == budget and max(counts) <= 160, "invalid sweep count")
    return bytes(counts)


def read(folder, panel, root, locked=None, *, n=None):
    dev = panel == "development"
    require(dev == (locked is None), "wrong stage")
    with gzip.open(folder / f"{panel}.bin.gz", "rb") as f:
        for job in jobs(panel, root, n):
            marker, *seeds, best = HEAD.unpack(f.read(HEAD.size))
            require(
                marker == b"SIT1" and tuple(seeds) == job.seeds and math.isfinite(best),
                "invalid job",
            )
            order = job.order
            center = job.center
            for b in BUDGETS:
                shape = FULL if dev else locked[b].methods()
                keys = FULL if dev else METHODS
                arms = {}
                cache = {}
                for key, spec in zip(keys, shape, strict=True):
                    arm = Arm(*ROW.unpack(f.read(ROW.size)))
                    require(
                        arm[:2] == spec
                        and max(arm.actions) < 3
                        and arm.worst < 42
                        and math.isfinite(arm.value + arm.gap)
                        and -TIE <= best - arm.value <= arm.gap + TIE,
                        "invalid policy or score",
                    )
                    slot = arm.design, key if key in ("D", "X") else None
                    if slot not in cache:
                        expected = reconstruct(order, center, arm.design, b, arm.picks)
                        require(arm.counts == expected, "different schedule")
                        cache[slot] = arm.counts, arm.picks
                    require(
                        cache[slot] == (arm.counts, arm.picks),
                        "inconsistent allocation",
                    )
                    arms[key] = arm
                local = {}
                if not dev:
                    for pair in PAIRS:
                        item = Extreme(*EXTREME.unpack(f.read(EXTREME.size)))
                        delta = arms[pair[0]].value - arms[pair[1]].value
                        require(
                            max(item.high_index, item.low_index) < 42
                            and math.isfinite(item.high + item.decline)
                            and -item.decline - TIE <= delta <= item.high + TIE,
                            "invalid local gap",
                        )
                        local[pair] = item
                yield Results(job, best, b, arms, local)
        require(not f.read(1), "trailing data")


def choose(means):
    def best(indices):
        ranked = list(indices)
        maximum = max(means[i] for i in ranked)
        return next(i for i in ranked if maximum - means[i] <= TIE)

    b, s = best(k for k in FULL if k[0] < 8)
    a, _ = best(k for k in FULL if 8 <= k[0] < 24 and k[1] == s)
    _, r = best(k for k in FULL if k[0] == a)
    t, w = best(k for k in FULL if 8 <= k[0] < 24)
    _, h = best(k for k in FULL if k[0] == 24)
    return Choice(b, s, a, r, t, w, h)


def tune(rows):
    values = defaultdict(list)
    for row in rows:
        for k, arm in row.arms.items():
            values[row.budget, k, row.job.family].append(arm.value)
    summary = [("sweeps", "design", "planner", "ramp", "load", "combined")]
    lock = [("sweeps", *Choice._fields)]
    fixed = {}
    for b in BUDGETS:
        means = {}
        for k in FULL:
            pairs = [fmean(values[b, k, family]) for family in FAMILIES]
            means[k] = fmean(pairs)
            summary.append((b, *k, *pairs, means[k]))
        fixed[b] = choose(means)
        lock.append((b, *fixed[b]))
    return fixed, text(summary), text(lock)
