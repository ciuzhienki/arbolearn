"""Reconstruct the complete, ordered workload for one stage."""

import json
from dataclasses import dataclass
from hashlib import sha256
from itertools import count, product

from build import HERE, digest
from oracle import START, legal, move

STAGES = {"select": 8, "a": 16, "b": 16}
FIXED = ("T16", "T4", "G16", "R16", "U16", "V16", "P16", "Q16", "Range")
MODES = ("N", "P+", "P-", "C+", "C-")
BUDGETS = (32, 128)
PRIORS = (0, 1)


def screen(chosen):
    return tuple(dict.fromkeys(("T16", "Axis", "G16", "Range", chosen)))


def integer_stream(salt, key):
    stream = count()

    def draw(n):
        while True:
            packet = f"{key}/{next(stream)}".encode("ascii")
            x = int.from_bytes(sha256(salt + packet).digest()[:8], "big")
            if x < 2**64 - 2**64 % n:
                return x % n

    return draw


def position(salt, family, i, seen):
    for attempt in count():
        draw = integer_stream(salt, f"{family}/{i}/{attempt}")
        if family == "B":
            key = data = f"{7 + draw(8)},{3 + draw(3)},{36 + draw(26)}"
        else:
            key = START
            opening = []
            for j in range(24):
                actions = legal(key, j % 3)
                a = list(actions)[draw(len(actions))]
                opening.append(a)
                key = move(key, j % 3, a, actions[a])
            if len(legal(key, 0)) < 2:
                continue
            data = bytes(opening).hex()
        if key not in seen:
            seen.add(key)
            return data


@dataclass(frozen=True)
class Job:
    name: str
    data: str
    tasks: tuple

    @property
    def family(self):
        return self.name.split(".")[1]

    @property
    def index(self):
        return int(self.name.split(".")[2])


def jobs(stage, chosen, path=HERE / "reveals.json"):
    """Each stage reads only its salt and previously used salts."""
    raw = json.loads(path.read_bytes())
    checks = json.loads((HERE / "commitments.json").read_bytes())
    seen = set()
    warm = [
        Job(
            f"warm.{family}.0",
            position(bytes(32), family, 0, seen),
            tuple(f"{m}:N:32:1" for m in (*FIXED, "Axis")),
        )
        for family in "RB"
    ]
    # Exclude the earlier bargaining fixture and the remaining dry runs.
    seen.add("9,4,56")
    for i, family in product(range(1, 4), "RB"):
        position(bytes(32), family, i, seen)
    for name, size in STAGES.items():
        salt = bytes.fromhex(raw[name])
        if len(salt) != 32 or digest(salt) != checks[name]:
            raise ValueError(f"broken commitment for {name}")
        group = []
        for i, family in product(range(size), "RB"):
            data = position(salt, family, i, seen)
            if name == stage:
                uid = f"{stage}.{family}.{i}"
                rules = FIXED if stage == "select" else screen(chosen[family])
                tasks = [
                    f"{m}:{v}:{b}:{p}"
                    for m, v, b, p in product(rules, MODES, BUDGETS, PRIORS)
                ]
                tasks.extend(f"Z:N:0:{p}" for p in PRIORS)
                tasks.sort(key=lambda x: digest(salt + f"order/{uid}/{x}".encode()))
                group.append(Job(uid, data, tuple(tasks)))
        if name == stage:
            return warm + group
    raise ValueError("unknown stage")


def encode(group):
    return "".join(
        " ".join([job.name, job.data, *job.tasks]) + "\n" for job in group
    ).encode("ascii")
