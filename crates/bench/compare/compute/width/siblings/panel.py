"""Schedules, prior checks, and the immutable input definitions."""

import json
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE.parent / "backups"))
try:
    import read
    import report
    import study
finally:
    sys.path.pop(0)

Play = read.Play
peak = read.peak
table = report.table
t_limit = report.t_limit
require = study.require
decode = study.decode
sha = study.sha
CASES = study.CASES
TASKS = "GDJ"
STAGES = {"dev": 48, "validation": 48, "a": 128, "b": 128}
LEGACY = dict(zip(TASKS, ("P16", "U4", "R16"), strict=True))
FACTORS = ("IM16", "SM16", "BIM16", "BSM16")
CONTRASTS = (("SM16", "IM16"), ("BIM16", "IM16"), ("BSM16", "BIM16"))
SHORT = tuple("c" + x for x in FACTORS)
TAPES = tuple(
    prefix + kind + "16" for prefix, kind in product(("I", "S", "BI", "BS"), "TWM")
)
FIXED = study.METHODS[:-2]
METHODS = (*study.METHODS, *TAPES)


def names(task, budget):
    if budget in (24, 120):
        return FACTORS
    return METHODS + (SHORT if budget == 128 else ()) + (("F",) if task == "J" else ())


def profile(m):
    """Return tape mode or the empty string for the original evaluator."""
    return m.lstrip("cB")[0] if m in TAPES + SHORT else ""


def signature(data):
    return "".join(
        f"{digest}  {path}\n" for path, digest in sorted(data.items())
    ).encode("ascii")


@dataclass(frozen=True, slots=True)
class Unit:
    task: str
    index: int
    seed: int
    play: int
    tape: int
    salt: bytes
    retries: int

    def jobs(self):
        budgets = (24, 32, 120, 128) if self.task == "J" else (32, 128)
        for p, v, b in product((0, 1), (0, 1), budgets):
            prefix = f"{self.task}/{self.index}/{p}/{v}/{b}/"
            for m in sorted(
                names(self.task, b),
                key=lambda x: (study.number(self.salt, prefix + x), x),
            ):
                yield p, v, b, m


def plans(path):
    commitments = json.loads((HERE / "commitments.json").read_bytes())
    values = json.loads(path.read_bytes())
    require(
        list(commitments) == list(STAGES) and len(set(commitments.values())) == 4,
        "commitments",
    )
    require(list(values) == list(STAGES)[: len(values)] and values, "stage prefix")
    occupied, seeds = set(), set()
    for stage, raw in values.items():
        salt = bytes.fromhex(raw)
        require(len(salt) == 16 and sha(salt) == commitments[stage], "wrong release")
        batch = []
        for i, task in product(range(STAGES[stage]), TASKS):
            base = f"{task}/{i}"
            seed, play, tape = (
                study.number(salt, base + suffix) for suffix in ("", "/play", "/tape")
            )
            retries = 0
            if task == "D":
                while decode.boxes.key(seed) in occupied:
                    retries += 1
                    seed = study.number(salt, base + f"/{retries}")
                occupied.add(decode.boxes.key(seed))
            keys = {seed, play, tape}
            require(len(keys) == 3 and not keys & seeds, "seed collision")
            seeds.update(keys)
            batch.append(Unit(task, i, seed, play, tape, salt, retries))
        yield stage, batch


def script(batch):
    lines = []
    for u in batch:
        lines.append(f"unit {u.task} {u.index} {u.seed} {u.play} {u.tape}")
        lines.extend(" ".join(map(str, x)) for x in u.jobs())
        lines.append("end")
    return ("\n".join(lines) + "\n").encode("ascii")
