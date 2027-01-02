"""A16 workspace arms, memory cases, and independent timing families."""

import csv
import hashlib
import re
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[4] / "docs/performance/burn/profiling/a16-workspace"
DRIVER = Path("crates/bench/compare/training/control.py")
ROOT = next(root for root in HERE.parents if (root / DRIVER).is_file())

ARMS = {
    "baseline": "baseline",
    "dedicated": "dedicated",
    "lt": "lt-v1",
    "lt-v2": "lt-v2",
}
MEMORY_ARMS = ("baseline", "dedicated", "lt")
TASKS = ("lake", "inventory", "cliff")
STANDARD = {
    "task": "lake",
    "method": "double",
    "seed": 41,
    "steps": 35,
    "batch": 17,
    "hidden": 31,
    "sync": 8,
    "engine": "graph",
    "inference": "graph",
    "boundary": "fit",
    "gamma": 0.95,
    "rate": 0.004,
}
MEMORY = {
    **{task: {"task": task} for task in TASKS},
    "resident": {"inference": "resident"},
    "rolling": {"engine": "rolling", "group_steps": 7, "defer_losses": True},
    "single": {"steps": 11, "batch": 1, "hidden": 33},
    "large": {"batch": 128, "hidden": 128},
    "eager": {"engine": "burn", "inference": "resident"},
}


class Trial(NamedTuple):
    arm: str
    panel: str
    blocks: int
    order_seed: int | None
    options: str
    jax: str = ""
    reference: str = "baseline"

    @property
    def peer(self):
        return "jax" if self.jax else self.reference

    @property
    def version(self):
        return ARMS.get(self.arm, self.arm)


class Experiment(NamedTuple):
    directory: str
    prefix: str
    trials: dict[str, Trial]


FIXED = "--method double --seed 41 --steps 35 --batch 17 --hidden 31 --sync 8"
SMALL = "--method=dqn --seed 9107 --steps 1 --batch 1 --hidden 33 --sync 7"
IRREGULAR = "--method double --seed 9109 --steps 32 --batch 128 --hidden 127 --sync 7"
ROLLING = "--method double --group-steps 7 --defer-losses --steps 35 --batch 17 --hidden 31 --sync 8 --seed 9111"
STATIC = "--jax-static --jax-powi"
TRIALS = {
    "lt-base": Trial("lt", "fixed", 12, None, FIXED),
    "lt-jax": Trial("lt", "fixed", 8, 84039, FIXED, STATIC),
    "lt-small-base": Trial("lt-v2", "small", 10, 71841, SMALL),
    "lt-irregular-base": Trial("lt-v2", "irregular", 10, 75013, IRREGULAR),
    "lt-small-jax": Trial("lt-v2", "small", 10, 71841, SMALL, STATIC),
    "lt-irregular-jax": Trial("lt-v2", "irregular", 10, 75013, IRREGULAR, STATIC),
    "lt-rolling-base": Trial("lt-v2", "rolling", 10, 81973, ROLLING),
    "lt-rolling-jax": Trial(
        "lt-v2", "rolling", 10, 81973, ROLLING, "--jax-powi --jax-controls"
    ),
}


QMEM = Experiment("qmem", "lt", TRIALS)


def arguments(name, folder=Path("."), *, experiment=QMEM):
    t = experiment.trials[name]
    engine = "rolling" if t.panel == "rolling" else "graph"
    peer = (
        t.jax.split() if t.jax else ["--reference", str(folder / ("q-" + t.reference))]
    )
    order = [] if t.order_seed is None else ["--order-seed", str(t.order_seed)]
    return [
        str(folder / ("q-" + t.arm)),
        *peer,
        "--cuda",
        "--engine",
        engine,
        "--inference",
        "graph",
        "--first-operation",
        "train",
        "--boundary",
        "fit",
        "--task",
        *TASKS,
        *t.options.split(),
        "--workers",
        "2",
        "--fresh-pairs",
        "--isolate-workers",
        "--blocks",
        str(t.blocks),
        *order,
        "--warmup",
        "3",
        "--warmup-ms",
        "500",
        "--repeat",
        "51",
        "--infer-repeat",
        "301",
        "--gate",
        "--diagnostics",
        "--max-clock-spread",
        "0",
        "--json",
        str(folder / (name + ".json")),
    ]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def arm_sources(arm):
    with (HERE / "sources.csv").open() as source:
        return {row["path"]: row[arm] for row in csv.DictReader(source)}


def records(path, *, base=False):
    rows = {}
    for line in path.read_text().splitlines():
        sha, name = line.split()
        if base:
            name = Path(name).name
        if name in rows or not re.fullmatch("[a-f0-9]{64}", sha):
            raise ValueError(f"invalid digest record in {path}")
        rows[name] = sha
    return rows


def certificates(folder, arms):
    hashes = records(folder / "hashes.txt", base=True)
    source = records(folder / "files.txt")
    if any(source[path] != sha for path, sha in arm_sources("baseline").items()):
        raise ValueError("baseline package and source hashes disagree")
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("identical binary hashes across arms")
    for arm in arms:
        if records(folder / (arm + ".sources.txt")) != arm_sources(arm):
            raise ValueError(f"source hashes differ for {arm}")
        key = "q-" + arm
        binary = folder / key
        if key not in hashes or binary.is_file() and hashes[key] != digest(binary):
            raise ValueError(f"missing or stale executable hash for {key}")
    return hashes
