"""Shared, versioned input format for the history study."""

import gzip
import hashlib
import itertools
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = ("dispatch", "reserve", "service")
PANELS = {"development": 32, "validation": 32, "a": 64, "b": 64}
BUDGETS = (336, 672)
LOSSES = ("huber", "centered", "rank25", "rank50", "rank100", "reliable", "warm")
RANKS = ("huber", "rank25", "rank50", "rank100")
SINGLES = tuple(f"c{i}" for i in range(1, 9)) + ("final",)
FIXED = ("uniform", "ema25", "ema50", "swa2", "swa3", "swa5", "swa7")
AVERAGES = FIXED + ("stable", "confidence", "neutral", "surprise")
SOURCES = (
    "average.rs",
    "history.rs",
    "learn.rs",
    "loss.rs",
    "task.rs",
    "tests.rs",
    "audit.py",
    "collect.py",
    "oracle.py",
    "records.py",
    "review.py",
    "test_review.py",
    "protocol.md",
    "commitment.sha256",
)
FILES = tuple(f"{p}.bin.gz" for p in PANELS) + ("selected.tsv", "environment.json")
HEADER = struct.Struct("<4sQQBBB")
PARAMS = 227


def require(condition, description):
    if not condition:
        raise ValueError(description)


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def manifest(folder, names):
    return "".join(f"{digest(folder / name)}  {name}\n" for name in names)


def source():
    file = HERE / "source.sha256"
    require(manifest(HERE, SOURCES) == file.read_text(), "changed source or protocol")
    return digest(file)


def roots(path):
    commitment = (HERE / "commitment.sha256").read_text()
    require(f"{digest(path)}  seeds.tsv\n" == commitment, "seed commitment")
    pairs = [line.split("\t") for line in path.read_text().splitlines()]
    require([name for name, _ in pairs] == list(PANELS), "panel order")
    require(len({root for _, root in pairs}) == len(PANELS), "reused seed root")
    require(all(len(bytes.fromhex(v)) == 16 for _, v in pairs), "root length")
    result = dict(pairs)
    values = [
        seed
        for p, root in pairs
        for job in jobs(p, root)
        for seed in (job.replay, job.initial)
    ]
    require(len(values) == len(set(values)), "duplicate stream")
    return result


@dataclass(frozen=True)
class Job:
    task: str
    pair: int
    replay: int
    initial: int
    rows: int

    def header(self):
        return HEADER.pack(
            b"HST\x01",
            self.replay,
            self.initial,
            TASKS.index(self.task),
            self.rows,
            self.pair == 0,
        )

    def arguments(self):
        return [
            self.task,
            str(self.replay),
            str(self.initial),
            "train" if self.rows == 30 else "all",
            "audit" if self.pair == 0 else "run",
        ]


def jobs(panel, root) -> Iterator[Job]:
    blind = panel in ("a", "b")
    for task, pair in itertools.product(
        TASKS if blind else TASKS[:2], range(PANELS[panel])
    ):

        def number(role, task=task, pair=pair):
            text = f"{root}/{task}/{pair}/{role}".encode("ascii")
            return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")

        yield Job(task, pair, number("replay"), number("initial"), 66 if blind else 30)


def numbers(file, layout):
    data = file.read(layout.size)
    require(len(data) == layout.size, "incomplete history record")
    values = layout.unpack(data)
    require(all(map(isfinite, values)), "nonfinite training record")
    return values


@dataclass
class Fit:
    job: Job
    loss: str
    budget: int
    metrics: tuple
    probes: tuple
    scores: dict
    models: tuple


def read_fit(file, job, loss, budget):
    metrics = numbers(file, struct.Struct("<4d"))
    require(
        all(v >= 0 for v in metrics) and metrics[2] <= 1 + 1e-10, "invalid loss summary"
    )
    probes = numbers(file, struct.Struct("<27d"))
    layout = struct.Struct(f"<{3 * job.rows}f")
    scores = {name: numbers(file, layout) for name in SINGLES + AVERAGES}
    weights = struct.Struct(f"<{PARAMS}d")
    models = (
        tuple(numbers(file, weights) for _ in SINGLES)
        if job.pair == 0 or loss == "huber"
        else ()
    )
    return Fit(job, loss, budget, metrics, probes, scores, models)


def read_panel(folder, panel, root):
    with gzip.open(folder / f"{panel}.bin.gz", "rb") as file:
        for job in jobs(panel, root):
            require(
                file.read(HEADER.size) == job.header(), f"input mismatch in {panel}"
            )
            for loss in LOSSES:
                short, long = (read_fit(file, job, loss, t) for t in BUDGETS)
                for left, right in (("c5", "c1"), ("c7", "c2"), ("final", "c3")):
                    require(
                        short.scores[left] == long.scores[right],
                        "unpaired budget predictions",
                    )
                yield short
                yield long
        require(file.read(1) == b"", "unexpected trailing record")
