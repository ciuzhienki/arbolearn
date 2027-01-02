"""Sample a law once, then pair its two possible continuations."""

import hashlib
import itertools
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "coverage"))
import coverage_data as prior
import effects as paired

sys.path.insert(0, str(HERE))
mcnemar = paired.mcnemar
e = prior.e
m = prior.m
text = prior.text
manifest = prior.manifest
digest = prior.digest
require = prior.require
RULES = prior.FIXED
TABLES = (*prior.TABLES, "smooth")
OLD = prior.TASKS
FAMILIES = ("ramp", "load")
PANELS = {"development": 64, "validation": 64, "a": 1024, "b": 1024}
BLIND = ("a", "b")
ROLES = (
    "law",
    "layout",
    "mask",
    "replay",
    "initial",
    "donor",
    "other",
    "probe",
    "side",
)
SIGNS = (-1, 1)
MASKS = (1, 3)
BUDGETS = (336, 672)
CUTS = (252, 336, 588, 672)
HEAD = struct.Struct("<4s9Q2B")
CLOCK = struct.Struct("<341Q")
FILES = prior.FILES
SOURCES = (
    *(
        s
        for s in prior.SOURCES
        if not s.startswith("coverage/")
        and s.endswith((".py", ".rs"))
        and s not in ("missing/planning.rs", "interpolation/replay.rs")
    ),
    *(
        f"coverage/{s}"
        for s in ("seeds.tsv", "commitment.sha256", "coverage_data.py", "effects.py")
    ),
    *(
        f"twins/{s}"
        for s in (
            "protocol.md",
            "seeds.tsv",
            "commitment.sha256",
            "worlds.py",
            "worker.rs",
            "build.py",
            "collect_twins.py",
            "read_twins.py",
            "policies.py",
            "values.py",
            "outcomes.py",
            "accounting.py",
            "audit_twins.py",
            "test_twins.py",
        )
    ),
)


def fingerprint():
    inventory = HERE / "source.sha256"
    require(
        manifest(BASE, SOURCES) == inventory.read_text(), "changed source inventory"
    )
    return digest(inventory)


def laws(family, params, xs, sign):
    require(sign in SIGNS, "invalid sign")
    if family in OLD:
        return e.laws(family, tuple(xs))
    require(family in FAMILIES, "unrecognized family")
    u, v, w, z = params
    result = []
    for x in xs:
        shift = sign * 0.12 * max(0.0, 1 - 16 * (x - 0.5) ** 2) ** 2
        if family == "ramp":
            h = max(0.0, min(1.0, 0.5 + (x - 0.25 - 0.5 * u) / (0.35 + 0.3 * v)))
        else:
            h = x / (x + 0.20 + 0.45 * u)
        for t, s, a in itertools.product(range(3), range(2), range(3)):
            if family == "ramp":
                prob = (
                    0.36
                    + 0.15 * s
                    - 0.12 * h
                    + (0.12 + 0.10 * h + 0.04 * w) * (1 - 0.18 * s) * (0, 1, 1.55)[a]
                )
                offset = 0.12 * s - (0, 0.105, 0.205)[a] * (0.8 + 0.4 * z)
                bonus = 0.7 + 0.1 * t
            else:
                prob = (
                    0.72
                    + 0.10 * s
                    + 0.04 * v
                    - 0.11 * h
                    - (0.07 + 0.10 * h + 0.045 * (1 - s) + 0.03 * w) * a
                )
                bonus = 0.24 + 0.24 * t + 0.10 * (1 - s)
                offset = (
                    (0.11 + 0.09 * z) * a
                    - (0.04 + 0.02 * v) * (a == 2)
                    + 0.18 * s
                    - bonus
                )
            prob += shift * (a - 1)
            require(
                0 < prob < 1 and math.isfinite(offset + bonus), "invalid outcome law"
            )
            result.append((prob, offset, bonus))
    return result


@dataclass(frozen=True)
class Job:
    family: str
    index: int
    seeds: tuple
    gap: bool = True

    @property
    def xs(self):
        side = 0.875 if self.seeds[1] & 1 else 0.125
        return tuple(sorted((0.0, 0.25, 0.75, 1.0, side)))

    @property
    def extra(self):
        return 0.75 if self.seeds[8] & 1 else 0.25

    @property
    def alternate(self):
        return 0.625 if self.seeds[8] & 2 else 0.375

    def law(self, xs, sign=-1):
        return laws(
            self.family, [e.data.draw(self.seeds[0], j) for j in range(4)], xs, sign
        )

    def labels(self):
        tr = self.law(self.xs)
        require(tr == self.law(self.xs, 1), "different anchor data")
        return (
            tr,
            self.law([self.extra]),
            *(self.law([x], s) for x in (0.5, self.alternate) for s in SIGNS),
        )

    def header(self):
        return HEAD.pack(b"TWN\x01", *self.seeds, self.gap, self.index == 0)

    def packet(self):
        vals = itertools.chain.from_iterable(
            itertools.chain.from_iterable(self.labels())
        )
        return self.header() + struct.pack("<540d", *vals)


def jobs(panel, root, n=None):
    for family, i in itertools.product(
        FAMILIES if panel in BLIND else OLD, range(PANELS[panel] if n is None else n)
    ):
        prefix = f"twins/{root}/{panel}/{family}/{i}/"
        seeds = tuple(
            int.from_bytes(hashlib.sha256((prefix + r).encode()).digest()[:8], "little")
            for r in ROLES
        )
        yield Job(family, i, seeds, panel != "debug")


def roots():
    seeds = HERE / "seeds.tsv"
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(seeds)}  seeds.tsv\n",
        "seed checksum",
    )
    pairs = [line.split("\t") for line in seeds.read_text().splitlines()]
    require(
        [k for k, _ in pairs] == list(PANELS)
        and len({r for _, r in pairs}) == 4
        and all(len(r) == 32 and len(bytes.fromhex(r)) == 16 for _, r in pairs),
        "seed layout",
    )
    blocked = set()
    before = prior.HERE / "seeds.tsv"
    require(
        (prior.HERE / "commitment.sha256").read_text()
        == f"{digest(before)}  seeds.tsv\n",
        "changed previous seed list",
    )
    for line in before.read_text().splitlines():
        panel, root = line.split("\t")
        require(all(root != v for _, v in pairs), "reused root")
        for j in prior.jobs(panel, root):
            blocked.update(j.seeds)
    for panel, root in pairs:
        for item in jobs(panel, root):
            require(
                len(set(item.seeds)) == len(ROLES) and blocked.isdisjoint(item.seeds),
                "duplicate stream",
            )
            blocked.update(item.seeds)
    return dict(pairs)
