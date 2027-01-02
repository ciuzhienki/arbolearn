"""Commit inputs and describe the predictions needed for each fit."""

import hashlib
import itertools
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(1, str(BASE))
import oracle
import records
from records import BUDGETS, TASKS, digest, manifest, require

FIXED = records.FIXED
PANELS = {"development": 64, "validation": 64, "a": 1024, "b": 1024}
BLIND = ("a", "b")
MASKS = (3, 2)
NAMES = (
    "huber",
    "centered",
    "pairwise",
    "rank0.125",
    "rank0.25",
    "rank0.5",
    "rank1",
    "rank2",
    "reliable",
    "margin",
    "empirical",
    "both",
)
ROLES = ("replay", "initial", "mask")
KEY = ("task", "visible", "updates")
FILES = tuple(f"{p}.{mode}.gz" for p in PANELS for mode in ("bin", "time")) + (
    "selected.tsv",
    "environment.json",
)
SOURCES = (
    "learn.rs",
    "task.rs",
    "average.rs",
    "loss.rs",
    "missing/sampling.rs",
    "records.py",
    "oracle.py",
    "seeds.tsv",
    "commitment.sha256",
    *(
        "retarget/" + x
        for x in (
            "protocol.md",
            "seeds.tsv",
            "commitment.sha256",
            "worker.rs",
            "counter.rs",
            "tests.rs",
            "margin.rs",
            "build.py",
            "targets.py",
            "readout.py",
            "scores.py",
            "run.py",
            "analyze.py",
            "review.py",
            "test_retarget.py",
        )
    ),
)
HEAD = struct.Struct("<4s3Q3B48s")
CELL = struct.Struct("<dH")
EPS = oracle.EPS


def text(rows):
    def item(x):
        return f"{x:.9f}" if isinstance(x, float) else str(x)

    return "".join("\t".join(map(item, row)) + "\n" for row in rows)


def source():
    path = HERE / "source.sha256"
    require(path.read_text() == manifest(BASE, SOURCES), "changed source inventory")
    return digest(path)


def requests(arms):
    """Bit 7 requests uniform actions only. Bits 0 through 6 request full scores."""
    masks = bytearray(12)
    for loss, rule in arms.values():
        require(0 <= loss < 12 and 0 <= rule < 8, "bad requested method")
        masks[loss] |= 1 << rule
    return bytes(m & 127 if m & 1 else m for m in masks)


def methods(controls, key):
    task, v, t = key

    def winner(name):
        return controls[task, v, t, name]

    r, e = winner("R"), winner("E")
    return {
        "K": winner("K"),
        "W": (6, r[1]),
        "R": r,
        "E": e,
        "Y": (11, e[1]),
        "H": winner("H"),
        **{
            s + "U": (i, 7)
            for s, i in (("H", 0), ("W", 6), ("R", 9), ("E", 10), ("Y", 11))
        },
    }


@dataclass(frozen=True)
class Job:
    panel: str
    task: str
    index: int
    seeds: tuple
    blocks: tuple

    def packet(self):
        return HEAD.pack(
            b"RTG1",
            *self.seeds,
            TASKS.index(self.task),
            self.panel in BLIND,
            self.index == 0,
            bytes(m for pair in self.blocks for m in pair),
        )

    @property
    def rows(self):
        return 54 if self.panel in BLIND else 30

    def reads(self):
        for v, i in itertools.product(MASKS, range(12)):
            for t, m in zip(BUDGETS, self.blocks[(3 - v) * 12 + i], strict=True):
                if m:
                    yield v, i, t, tuple(j for j in range(8) if m >> j & 1)


def streams(root, panel, task, i):
    prefix = f"retarget/{root}/{panel}/{task}/{i}/"
    return tuple(
        int.from_bytes(
            hashlib.sha256((prefix + s).encode("ascii")).digest()[:8], "little"
        )
        for s in ROLES
    )


def jobs(panel, root, controls):
    for task in TASKS if panel in BLIND else TASKS[:2]:
        blocks = []
        for v in MASKS:
            per_budget = [
                bytes([127] * 11 + [0])
                if panel == "development"
                else requests(methods(controls, (task, v, t)))
                for t in BUDGETS
            ]
            blocks.extend(zip(*per_budget, strict=True))
        for i in range(PANELS[panel]):
            yield Job(panel, task, i, streams(root, panel, task, i), tuple(blocks))


def roots():
    path = HERE / "seeds.tsv"
    require(
        (HERE / "commitment.sha256").read_text() == f"{digest(path)}  seeds.tsv\n",
        "seed commitment",
    )
    pairs = [line.split("\t") for line in path.read_text().splitlines()]
    require(
        [name for name, _ in pairs] == list(PANELS) and len({s for _, s in pairs}) == 4,
        "seed roles",
    )
    original = records.roots(BASE / "seeds.tsv")
    used = {
        seed
        for p, r in original.items()
        for j in records.jobs(p, r)
        for seed in (j.replay, j.initial)
    }
    for panel, root in pairs:
        require(
            len(root) == 32
            and len(bytes.fromhex(root)) == 16
            and root not in original.values(),
            "seed length or collision",
        )
        for task in TASKS if panel in BLIND else TASKS[:2]:
            for i in range(PANELS[panel]):
                for seed in streams(root, panel, task, i):
                    require(seed not in used, "duplicate stream")
                    used.add(seed)
    return dict(pairs)
