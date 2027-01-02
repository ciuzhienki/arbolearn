"""Allocation schedule. All random keys derive from the registered stage salts."""

import hashlib
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import boxes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
TASKS = "GDJ"
SIZES = {"selection": 32, "screen": 128, "validation": 192}
SHARDS = 4
BUDGETS = (64, 256)
CASES = tuple(product((0, 1), (0, 1), BUDGETS))
FIXED = ("T16", "T4", "G16", "R16", "U16", "V16", "P16", "Q16")
METHODS = (*FIXED, "W16", "W4", "M16", "M4", "Z")
SCALE = {"G": 2, "D": 9, "J": 32768}
SEVERE = {"G": 2, "D": 3, "J": 1639}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(content):
    return hashlib.sha256(content).hexdigest()


def number(salt, key):
    return int.from_bytes(hashlib.sha256(salt + key.encode()).digest()[:8], "little")


def checked(stage, text):
    require(stage in SIZES, "unknown stage")
    commitments = json.loads((HERE / "commitments.json").read_bytes())
    salt = bytes.fromhex(text)
    require(
        len(salt) == 16
        and len(set(commitments.values())) == 5
        and sha(salt) == commitments[stage],
        "seed commitment",
    )
    return salt


@dataclass(frozen=True, slots=True)
class Unit:
    task: str
    index: int
    seed: int
    play: int
    salt: bytes
    repeats: int

    def jobs(self):
        for prior, rich, budget in CASES:
            prefix = f"{self.task}/{self.index}/{prior}/{rich}/{budget}/"
            for method in sorted(
                METHODS, key=lambda name: (number(self.salt, prefix + name), name)
            ):
                yield prior, rich, budget, method


def schedule(salt, n, occupied):
    """Build the entire stage before sharding. Redraw only D geometry collisions."""
    shards = [[] for _ in range(SHARDS)]
    for index, task in product(range(n), TASKS):
        base = f"{task}/{index}"
        play = number(salt, base + "/play")
        repeats = 0
        seed = number(salt, base)
        if task == "D":
            while boxes.key(seed) in occupied:
                repeats += 1
                seed = number(salt, base + f"/{repeats}")
            occupied.add(boxes.key(seed))
        shards[index % SHARDS].append(Unit(task, index, seed, play, salt, repeats))
    return shards


def script(batch):
    lines = []
    for u in batch:
        lines.append(f"unit {u.task} {u.index} {u.seed} {u.play}")
        lines.extend(" ".join(map(str, job)) for job in u.jobs())
        lines.append("end")
    return ("\n".join(lines) + "\n").encode("ascii")
