"""Derive duplicate-free inputs and indexed simulation seeds from two public salts."""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
PANELS = ("a", "b")
TASKS = ("Maintenance", "Boxes")
RULES = ("Plain", "Separate", "Clock", "Map", "Join")
BUDGETS = (128, 256)
TRIALS = 32
SQUARES = tuple(
    sum(1 << e for e in (3 * i + j, 3 * i + j + 3, 12 + 4 * i + j, 13 + 4 * i + j))
    for i in range(3)
    for j in range(3)
)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def seed(*parts):
    key = "coupling/" + "/".join(map(str, parts))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def box_step(state, a):
    edges, x, y, mover = state
    check(0 <= a < 24 and not (edges >> a) & 1, "unavailable edge")
    bit = 1 << a
    edges += bit
    gained = sum(1 for box in SQUARES if box & bit and box & edges == box)
    scores = [x, y]
    scores[mover] += gained
    return edges, *scores, mover if gained else 1 - mover


def sample(task, salt, j):
    def pick(n, slot):
        attempt = 0
        while True:
            x = seed(salt, task, j, slot, attempt)
            if x < (1 << 64) // n * n:
                return x % n
            attempt += 1

    if task == "Maintenance":
        return (
            pick(8, 0),
            4 + pick(6, 1),
            12 + pick(13, 2),
            1 + pick(3, 3),
            1 + pick(3, 4),
        )
    state = 0, 0, 0, 0
    available = list(range(24))
    for i in range(16):
        state = box_step(state, available.pop(pick(24 - i, i)))
    return state


class Job(NamedTuple):
    task: str
    index: int
    attempt: int
    state: tuple
    budget: int
    search: int
    draws: int
    order: int

    def line(self):
        parts = self.task, self.budget, self.search, self.draws, self.order, *self.state
        return " ".join(map(str, parts)) + "\n"


def inputs():
    salts = json.loads((HERE / "seeds.json").read_bytes())
    result = {}
    seen = {t: set() for t in TASKS}
    used = set()
    for panel in PANELS:
        salt = salts[panel]
        jobs = []
        for task in TASKS:
            j = index = 0
            while index < TRIALS:
                s = sample(task, salt, j)
                j += 1
                if s in seen[task]:
                    continue
                seen[task].add(s)
                for b in BUDGETS:
                    draws = [
                        seed(salt, task, index, b, r)
                        for r in ("search", "draw", "order")
                    ]
                    for x in draws:
                        check(x not in used, "duplicate seed")
                        used.add(x)
                    jobs.append(Job(task, index, j - 1, s, b, *draws))
                index += 1
        result[panel] = sorted(
            jobs, key=lambda r: seed(salt, r.task, r.index, r.budget, "run")
        )
    return result


def payload():
    jobs = inputs()
    data = {p: "".join(j.line() for j in rows).encode() for p, rows in jobs.items()}
    data["test"] = (
        "Maintenance 128 11 29 38 6 8 19 1 2\n"
        + "Boxes 256 92 6 9 "
        + " ".join(map(str, sample("Boxes", "fixture", 0)))
        + "\n"
    ).encode()
    return data
